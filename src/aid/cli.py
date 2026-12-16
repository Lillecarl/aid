from __future__ import annotations

import argparse
import getpass
import json
import os
import re
import shlex
import signal
import sys
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Final

import anyio
import anyio.to_thread
import structlog
from pydantic import TypeAdapter, ValidationError

from aid import daemon, guard, plugin_host, speech, tenancy
from aid.client import LoopExit, connect, register_plugin
from aid.discovery import discover
from aid.launcher import PRELOAD, CommandLauncher, ForkserverLauncher, WorkerArgs, process_main
from aid.log import configure_logging
from aid.mcp import from_claude_config
from aid.paths import default_paths
from aid.plugins import ENV_PLUGINS_PATH, Grant, plugins_path
from aid.protocol import (
    FIND_LIMIT,
    AidError,
    Delivery,
    JsonValue,
    Lifecycle,
    ListModelSlots,
    MessageEntry,
    Note,
    Output,
    PermissionDecider,
    PermissionDecision,
    PermissionRequest,
    PromptEntry,
    QueryResult,
    QuestionAnswer,
    RemoteControl,
    SessionInfo,
    SlotUse,
    Started,
    TextDelta,
    ThoughtDelta,
    ToolCall,
    TurnError,
    Usage,
    Withdrawn,
)
from aid.spec import AcpSpec, ClaudeSdkSpec, NativeSpec, PermissionMode, Private, Sandbox
from aid.web import OidcConfig, create_app
from aid.web import serve as serve_web
from aid.web.app import ENV_ASSETS
from aid.web.highlight import ENV_GRAMMARS, Grammars
from aid.web.theme import Theme

if TYPE_CHECKING:
    from collections.abc import Sequence

    from aid.client import Client
    from aid.launcher import Launcher
    from aid.protocol import HistoryEntry
    from aid.spec import AgentSpec, McpServer

ENV_CLIENT_SECRET = "AID_OIDC_CLIENT_SECRET"
ENV_SESSION_SECRET = "AID_WEB_SESSION_SECRET"
_JSON: TypeAdapter[JsonValue] = TypeAdapter(JsonValue)
_LIST: TypeAdapter[list[JsonValue]] = TypeAdapter(list[JsonValue])

log = structlog.get_logger(__name__)


def _env(values: Sequence[str]) -> dict[str, str]:
    env: dict[str, str] = {}
    for item in values:
        key, sep, value = item.partition("=")
        if not sep:
            raise SystemExit(f"--env expects KEY=VALUE, got {item!r}")
        env[key] = value
    return env


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="aid", description="AI daemon: persistent ACP and native agents.")
    sub = parser.add_subparsers(dest="command", required=True)

    daemon_cmd = sub.add_parser("daemon", help="run the daemon in the foreground")
    daemon_cmd.add_argument(
        "--workers-listen",
        action="append",
        default=[],
        metavar="ENDPOINT",
        help="also take worker connections here, such as ws://0.0.0.0:7070/aid behind a reverse proxy (repeatable)",
    )
    daemon_cmd.add_argument(
        "--worker-command",
        metavar="COMMAND",
        help="start workers by running COMMAND (split like a shell), which must run `aid worker`; "
        "by default the daemon forks them",
    )
    daemon_cmd.add_argument(
        "--worker-endpoint",
        metavar="ENDPOINT",
        help="with --worker-command: the workers socket as the worker reaches it, such as wss://aid.example/aid",
    )
    daemon_cmd.add_argument(
        "--worker-ca",
        metavar="FILE",
        help="with a wss:// --worker-endpoint: PEM CAs its certificate must chain to (default: the system's)",
    )
    daemon_cmd.add_argument(
        "--no-preload",
        action="store_true",
        help="fork workers from a bare interpreter: every worker imports everything fresh",
    )
    daemon_cmd.add_argument(
        "--preload-module",
        action="append",
        default=None,
        metavar="MODULE",
        help="also import MODULE in the forkserver, so workers share its pages copy-on-write (repeatable)",
    )
    daemon_cmd.add_argument(
        "--allow-worker-command",
        action="store_true",
        help="let sessions name their own worker command (runs as the daemon, with the session's worker "
        "credentials: only where session creators are trusted)",
    )
    daemon_cmd.add_argument(
        "--model-slots",
        action="append",
        metavar="HOST=N",
        default=[],
        help="at most N requests to model host HOST at once, across all sessions (a self-hosted server); repeatable",
    )
    daemon_cmd.add_argument(
        "--policy",
        type=Path,
        metavar="FILE",
        help="roles and bindings (TOML) for the people aid web relays for (docs/multitenancy.md); without one, "
        "each is the operator",
    )
    sub.add_parser("worker", help="run one worker; `aid daemon --worker-command` starts it and sends its arguments")
    sessions = sub.add_parser("list", help="list sessions, the most recently active first, without hidden ones")
    sessions.add_argument(
        "terms",
        nargs="*",
        metavar="TERM",
        help="a part of the name or a tag key, KEY=VALUE, or is:hidden|running|working|stopped; all must hold",
    )
    sessions.add_argument("--json", action="store_true", help="one session JSON object per line")
    sessions.add_argument(
        "--tag",
        action="append",
        default=[],
        metavar="KEY[=VALUE]",
        help="a TERM: this tag, or this key (or part of a name); repeat to need several",
    )

    web = sub.add_parser(
        "web",
        help="serve the web UI, with OIDC login",
        description=f"Secrets come from the environment: {ENV_CLIENT_SECRET} and {ENV_SESSION_SECRET}.",
    )
    web.add_argument("--bind", default="127.0.0.1:8080", help="host:port to listen on")
    web.add_argument("--base-url", help="where browsers reach aid (default: http://BIND)")
    web.add_argument("--issuer", required=True, help="the OIDC issuer URL")
    web.add_argument("--client-id", required=True)
    web.add_argument("--assets", default=os.environ.get(ENV_ASSETS), help=f"the built UI (default: ${ENV_ASSETS})")
    web.add_argument(
        "--allow-email", action="append", required=True, help="a verified email that may log in; repeat for more"
    )
    web.add_argument(
        "--oidc-groups-claim",
        default="groups",
        help="the ID token claim listing a person's groups, for the daemon's --policy bindings (default: groups)",
    )
    web.add_argument(
        "--oidc-scope",
        action="append",
        default=[],
        help="another scope to ask the provider for, such as groups; repeatable",
    )
    web.add_argument(
        "--speech-model",
        help="a sherpa-onnx streaming transducer directory, for speech to text (default: none, no microphone)",
    )
    web.add_argument(
        "--grammars",
        default=os.environ.get(ENV_GRAMMARS),
        help=f"tree-sitter grammars for the file viewer (default: ${ENV_GRAMMARS})",
    )
    web.add_argument(
        "--cwd-prefix",
        help="what a new session's working directory starts as in the page (default: the home directory)",
    )
    web.add_argument(
        "--theme",
        type=_theme,
        help="colours, as pymux names a theme: pygments:<name> or base16:<name> (default: the browser's)",
    )

    def new(name: str, help_text: str) -> argparse.ArgumentParser:
        p = sub.add_parser(name, help=help_text)
        p.add_argument("name")
        p.add_argument("--cwd", default=".")
        p.add_argument("--env", action="append", default=[], metavar="KEY=VALUE")
        p.add_argument("--tag", action="append", default=[], metavar="KEY=VALUE", help="a label; repeatable")
        p.add_argument(
            "--worker-command",
            metavar="COMMAND",
            help="start this session's worker by running COMMAND (split like a shell), which must run `aid worker`; "
            "by default the daemon forks it",
        )
        p.add_argument(
            "--worker-endpoint",
            metavar="ENDPOINT",
            help="with --worker-command: the workers socket as the worker reaches it (default: the daemon's own)",
        )
        p.add_argument(
            "--worker-ca",
            metavar="FILE",
            help="with a wss:// --worker-endpoint: PEM CAs its certificate must chain to (default: the system's)",
        )
        p.add_argument(
            "--supervisor",
            metavar="SESSION",
            help="the session watching this one: it reviews every turn end, and answers requests of tools in "
            "supervisor or ask_supervisor mode (`aid permissions`)",
        )
        p.add_argument(
            "--supervisor-permission-timeout",
            type=float,
            default=300,
            metavar="SECONDS",
            help="seconds a person holds a request in a supervisor mode before it moves on (default: 300)",
        )
        p.add_argument(
            "--supervisor-permission-absent-timeout",
            type=float,
            default=60,
            metavar="SECONDS",
            help="that wait, shortened when no person-authored entry is recent (default: 60)",
        )
        p.add_argument(
            "--supervisor-nudge-budget",
            type=int,
            default=3,
            metavar="COUNT",
            help="nudges the supervisor may send per stuck episode before the daemon refuses and escalates (default: 3)",
        )
        return p

    def with_mcp(p: argparse.ArgumentParser) -> argparse.ArgumentParser:
        p.add_argument(
            "--mcp-config",
            action="append",
            default=[],
            metavar="FILE",
            help='MCP servers for the agent, in Claude Code\'s {"mcpServers": {...}} format; repeat for more',
        )
        p.add_argument(
            "--channel",
            action="append",
            default=[],
            metavar="SERVER",
            help="let this MCP server push messages that wake the session (Claude Code's channels; native sessions "
            "only); repeatable",
        )
        return p

    def with_permission(p: argparse.ArgumentParser) -> argparse.ArgumentParser:
        p.add_argument(
            "--permission",
            type=PermissionMode,
            choices=list(PermissionMode),
            default=PermissionMode.DENY,
            help="answer what the agent asks permission for: allow, deny, or ask a person (`aid answer`, the web UI)",
        )
        p.add_argument(
            "--allow", dest="permission", action="store_const", const=PermissionMode.ALLOW, help="--permission allow"
        )
        return p

    acp = with_permission(with_mcp(new("new-acp", "create a session running an ACP agent command, given after --")))
    acp.add_argument("--no-inherit-env", action="store_true", help="start the agent with only --env")

    py = with_permission(with_mcp(new("new-py", "create a session running a native agent")))
    py.add_argument("agent", nargs="?", help="an agent `aid agents` lists, or module:attribute of an aid.Agent")
    instructions = py.add_mutually_exclusive_group()
    instructions.add_argument(
        "--instructions", help="no agent: the session's own instructions; needs --model and --tool (nothing by default)"
    )
    instructions.add_argument("--instructions-file", type=Path, help="--instructions, read from a file")
    py.add_argument("--model", help="provider/model to run on instead of the agent's own (`aid models` lists them)")
    py.add_argument("--python-path", action="append", default=[], help="prepend to the worker's sys.path")
    py.add_argument(
        "--tool",
        action="append",
        metavar="REGEX",
        help="offer only tools whose whole name a pattern matches, aid's own included; repeatable (default: all)",
    )
    py.add_argument(
        "--spawn-model",
        action="append",
        metavar="REGEX",
        help="a provider/model spawned children may run on besides this session's own; repeatable",
    )
    py.add_argument(
        "--private",
        action="append",
        metavar="HOST",
        help="make the session private, its model allowed to send only to this host; repeatable",
    )
    py.add_argument(
        "--max-context",
        type=int,
        help="tokens the context gauge calls full, as a rule of thumb half the model's window",
    )
    py.add_argument(
        "--max-requests",
        type=int,
        help="model requests one turn may spend before it ends capped",
    )

    sdk = with_permission(
        with_mcp(new("new-sdk", "create a session driving Claude Code over NDJSON, with Remote Control"))
    )
    sdk.add_argument("--model", required=True, help="the model the session runs on")
    sdk.add_argument("--claude", default="claude", help="the claude executable")

    sub.add_parser(
        "agents", help="list the aid.AgentDefinition classes and @aid.mcptool functions on the daemon's plugins path"
    )
    sub.add_parser("models", help="model providers as JSON; with a provider, the models it serves").add_argument(
        "provider", nargs="?"
    )

    sub.add_parser(
        "summary", help="a session's totals as JSON: tokens, models, agent sessions, cost, files touched"
    ).add_argument("name")

    hist = sub.add_parser("history", help="print a session's history, newest last")
    hist.add_argument("name")
    hist.add_argument("--limit", type=int, default=50)
    hist.add_argument("--before", type=int, help="only entries older than this seq")
    hist.add_argument("--json", action="store_true", help="one JSON entry per line")

    prompt = sub.add_parser("prompt", help="send a prompt and stream the answer")
    prompt.add_argument("name")
    prompt.add_argument("text", help="prompt text, or - to read stdin")
    prompt.add_argument(
        "--attach",
        "--image",
        dest="attach",
        action="append",
        default=[],
        type=Path,
        help="a PNG, JPEG, GIF, WebP or PDF file the prompt carries; repeatable (native and claude-sdk sessions)",
    )
    prompt.add_argument("-v", "--verbose", action="store_true", help="tool calls on stderr as they start and end")

    message = sub.add_parser("message", help="leave a message for a session, which wakes it")
    message.add_argument("name")
    message.add_argument("text", help="message text, or - to read stdin")
    message.add_argument("--from", dest="sender", help="the session it is from (default: a person)")
    message.add_argument(
        "--wait-for-turn",
        dest="delivery",
        action="store_const",
        const=Delivery.WAIT_FOR_TURN,
        default=Delivery.INTERRUPT,
        help="hold it until the session's running turn ends (default: between the turn's steps, where it can)",
    )

    withdraw = sub.add_parser("withdraw", help="take back your message a session has not read yet")
    withdraw.add_argument("name")
    withdraw.add_argument("seq", type=int, help="the message's number in `aid history`")

    fork = sub.add_parser("fork", help="fork a session into a new one that starts from its conversation")
    fork.add_argument("name")
    fork.add_argument("--btw", action="store_true", help="a side question: the fork only reads, never changes")

    answer = sub.add_parser("answer", help="answer a permission request the session waits on")
    answer.add_argument("name")
    answer.add_argument("request", help="the request id, as `aid prompt` and `aid history` print it")
    answer.add_argument("option", nargs="?", help="the option id to choose; none cancels the request")
    answer.add_argument("--text", help="your own words: with an option, alongside the pick; alone, the whole answer")
    answer.add_argument(
        "--answer",
        action="append",
        default=[],
        metavar="N=VALUE",
        help="answer question N (its number or text) of a form: an option's label picks it, other words answer in "
        "your own; repeat for more",
    )

    cd = sub.add_parser("cd", help="move a session to another working directory, or answer its agent's request to")
    cd.add_argument("name")
    cd.add_argument("path", nargs="?", help="the new directory, relative to the current one")
    answer_cd = cd.add_mutually_exclusive_group()
    answer_cd.add_argument("--approve", action="store_true", help="approve the move the agent asked for")
    answer_cd.add_argument("--decline", action="store_true", help="decline the move the agent asked for")

    permissions = sub.add_parser("permissions", help="list a native session's tools and modes, or set them")
    permissions.add_argument("name")
    permissions.add_argument(
        "set",
        nargs="*",
        metavar="TOOL=MODE",
        help=f"{', '.join(PermissionMode)}; empty returns a tool to its default",
    )
    permissions.add_argument(
        "--default", choices=list(PermissionMode), help="the mode of tools that ask for themselves"
    )

    box = sub.add_parser("sandbox", help="run a native session's tools under bwrap, or stop that")
    box.add_argument("name")
    box.add_argument("--off", action="store_true", help="run the tools unconfined")
    box.add_argument("--no-network", action="store_true", help="cut the sandbox off the network")
    box.add_argument("--writable", action="append", default=[], metavar="PATH", help="absolute; repeatable")

    set_model = sub.add_parser(
        "model", help="change a session's model: claude-sdk at its next turn, native by a restart"
    )
    set_model.add_argument("name")
    set_model.add_argument("model", help="claude-sdk: Claude Code's name for it; native: provider/model")

    plan = sub.add_parser("plan", help="turn a claude-sdk session's plan mode on or off: Claude plans before it acts")
    plan.add_argument("name")
    plan.add_argument("state", choices=["on", "off"])

    rewind = sub.add_parser(
        "rewind", help="take a claude-sdk session back to the end of an earlier turn; the history keeps the rest"
    )
    rewind.add_argument("name")
    rewind.add_argument("turn", help="the turn id, as `aid history --json` shows it")

    mcp = sub.add_parser(
        "mcp", help="a claude-sdk session's MCP servers as its running Claude reports them (JSON), or reconnect one"
    )
    mcp.add_argument("name")
    mcp.add_argument("--reconnect", metavar="SERVER", help="have Claude connect this server again")

    tag = sub.add_parser("tag", help="show a session's tags, or set and remove some")
    tag.add_argument("name")
    tag.add_argument("tags", nargs="*", metavar="KEY=VALUE", help="KEY= removes the tag; tags not named stay")

    owner = sub.add_parser("owner", help="give a session and its descendants to a person (their login email)")
    owner.add_argument("name")
    owner.add_argument("user", nargs="?", help="leave out to give it back to the operator")

    hide = sub.add_parser("hide", help="hide a session from lists, saying why; a prompt, message or start shows it")
    hide.add_argument("name")
    hide.add_argument("reason", nargs="?", default="hidden by the operator")
    unhide = sub.add_parser("unhide", help="show a hidden session in lists again")
    unhide.add_argument("name")

    supervise = sub.add_parser("supervise", help="set or end the session supervising another")
    supervise.add_argument("name")
    supervise.add_argument("supervisor", nargs="?", help="the supervising session; omitted ends supervision")
    supervision = sub.add_parser("supervision", help="the supervision plugin's records")
    supervision_sub = supervision.add_subparsers(dest="supervision_command", required=True)
    query = supervision_sub.add_parser(
        "query", help="one read-only SQL statement over supervisor rulings and a session's removal plans, as JSON"
    )
    query.add_argument("sql", help="tables: rulings, ruling_steps; with --session also removal_plans, _entries, _kept")
    query.add_argument("--session", help="attach this session's removal plans")
    query.add_argument("--table", action="store_true", help="tab-separated columns and rows instead of JSON")
    findings = sub.add_parser("findings", help="the findings plugin's records: what sessions reported")
    findings_sub = findings.add_subparsers(dest="findings_command", required=True)
    findings_query = findings_sub.add_parser("query", help="one read-only SQL statement over findings, as JSON")
    findings_query.add_argument("sql", help="tables: findings, verdicts")
    findings_query.add_argument("--table", action="store_true", help="tab-separated columns and rows instead of JSON")
    verdict = findings_sub.add_parser("verdict", help="record your verdict on a finding (the human pass)")
    verdict.add_argument("finding", type=int)
    verdict.add_argument("status", choices=["confirmed", "rejected", "duplicate", "unsure"])
    verdict.add_argument("note")
    verdict.add_argument("--severity", choices=["critical", "high", "medium", "low", "info"])
    verdict.add_argument("--duplicate-of", type=int)
    shortlist = findings_sub.add_parser(
        "shortlist", help="findings worth a person's look, most severe first: neither pass rejected or merged them"
    )
    shortlist.add_argument("--all", action="store_true", help="every finding, with both passes' verdicts")
    shortlist.add_argument("--campaign", help="only findings this campaign's sessions reported")
    sub.add_parser("slots", help="model hosts the daemon limits: capacity, who holds a slot, who waits")
    campaign = sub.add_parser("campaign", help="audit campaigns: a model reads every tracked file of many repositories")
    campaign_sub = campaign.add_subparsers(dest="campaign_command", required=True)
    campaign_sub.add_parser("start", help="start one from a JSON config; prints its status").add_argument(
        "config", type=Path, help="a CampaignConfig (plugins/campaign): name, root, model, hosts, ..."
    )
    campaign_sub.add_parser("status", help="campaigns, their repositories and units, as JSON").add_argument(
        "name", nargs="?"
    )
    campaign_sub.add_parser(
        "pause", help="stop after each repository's running turn; `aid cancel` ends one now"
    ).add_argument("name")
    resume = campaign_sub.add_parser("resume", help="run a paused campaign again")
    resume.add_argument("name")
    resume.add_argument("--config", type=Path, help="a revised CampaignConfig: same name and root")

    investigation = sub.add_parser(
        "investigation", help="reverse-engineering investigations: a lead session answers a question from evidence"
    )
    investigation_sub = investigation.add_subparsers(dest="investigation_command", required=True)
    investigation_sub.add_parser("start", help="start one from a JSON config; prints its status").add_argument(
        "config", type=Path, help="an InvestigationConfig (plugins/reverse): name, workspace, goal, model, ..."
    )
    investigation_sub.add_parser("status", help="investigations, their lead and evidence counts, as JSON").add_argument(
        "name", nargs="?"
    )
    investigation_query = investigation_sub.add_parser("query", help="one read-only SQL statement over the evidence")
    investigation_query.add_argument("sql", help="tables: investigations, evidence, settlements")
    investigation_query.add_argument(
        "--table", action="store_true", help="tab-separated columns and rows instead of JSON"
    )
    prreview = sub.add_parser("prreview", help="nixpkgs PR reviews: angle reviewers and a judge, recorded, not posted")
    prreview_sub = prreview.add_subparsers(dest="prreview_command", required=True)
    prreview_sub.add_parser("start", help="start a run from a JSON config; prints its status").add_argument(
        "config", type=Path, help="a PrReviewConfig (plugins/prreview): name, model, ..."
    )
    prreview_sub.add_parser("status", help="runs and their PR counts, as JSON").add_argument("name", nargs="?")
    prreview_sub.add_parser("pause", help="stop a run now; its PR is reviewed again on resume").add_argument("name")
    prreview_sub.add_parser("resume", help="run a paused run again").add_argument("name")
    for verb, said in (("approve", "fit to post"), ("reject", "not fit to post")):
        decide = prreview_sub.add_parser(verb, help=f"mark a recorded review {said}; nothing is posted")
        decide.add_argument("run")
        decide.add_argument("number", type=int, help="the PR")
        decide.add_argument("--head", help="the reviewed head; default the PR's latest reviewed one")
        decide.add_argument("--note", help="why, kept with the decision")
    prreview_query = prreview_sub.add_parser("query", help="one read-only SQL statement over the reviews")
    prreview_query.add_argument("sql", help="tables: runs, prs, build_reports, angle_reviews, reviews")
    prreview_query.add_argument("--table", action="store_true", help="tab-separated columns and rows instead of JSON")

    for command in ("start", "cancel", "stop", "delete"):
        sub.add_parser(command, help=f"{command} a session").add_argument("name")

    compact = sub.add_parser("compact", help="summarize a session's history into a digest, outside a turn")
    compact.add_argument("name")
    compact.add_argument("focus", nargs="?", help="what the digest keeps for the upcoming work")

    plugin = sub.add_parser("plugin", help="register the processes that reach the daemon as plugins, with grants")
    plugin_sub = plugin.add_subparsers(dest="plugin_command", required=True)
    add = plugin_sub.add_parser("add", help="register a plugin, or replace its key and grants; prints its public key")
    add.add_argument("name")
    add.add_argument(
        "--grant",
        action="append",
        default=[],
        choices=[g.value for g in Grant],
        help="what it may do; repeat for more",
    )
    add.add_argument(
        "--public-key",
        help="a key made elsewhere, for a plugin on another host; by default aid makes a keypair and keeps the "
        "secret where `aid.connect(plugin=NAME)` reads it",
    )
    plugin_sub.add_parser("list", help="list plugins and their grants")
    run = plugin_sub.add_parser("run", help="run a plugin from the plugins path as its registered name")
    run.add_argument("name")
    guard_cmd = sub.add_parser(
        "guard", help="run aid.guard: answer permission requests that only read, leave the rest for a person"
    )
    guard_cmd.add_argument("--plugin", default="guard", help="the plugin it registered as, with read and permissions")
    plugin_sub.add_parser("remove", help="remove a plugin; it is refused from its next request").add_argument("name")
    return parser


def _split_agent_command(argv: Sequence[str]) -> tuple[list[str], list[str]]:
    """Split `new-acp ... -- cmd args` by hand: argparse.REMAINDER after a positional swallows options too."""
    argv = list(argv)
    if argv[:1] != ["new-acp"] or "--" not in argv:
        return argv, []
    split = argv.index("--")
    return argv[:split], argv[split + 1 :]


def _mcp_servers(files: Sequence[str], channels: Sequence[str]) -> list[McpServer]:
    servers: list[McpServer] = []
    for file in files:
        try:
            servers += from_claude_config(json.loads(Path(file).read_text()))
        except (OSError, ValueError) as error:
            raise SystemExit(f"--mcp-config {file}: {error}") from None
    if unknown := set(channels) - {server.name for server in servers}:
        raise SystemExit(f"--channel: no MCP server named {', '.join(sorted(unknown))}")
    return [server.model_copy(update={"channel": True}) if server.name in channels else server for server in servers]


def _spec(args: argparse.Namespace) -> AgentSpec:
    cwd = str(Path(args.cwd).resolve())
    env = _env(args.env)
    tags = {key: value for key, value in _tags(args.tag).items() if value is not None}
    if args.worker_command:
        worker_command: list[str] | None = [part for part in shlex.split(args.worker_command) if part]
        if not worker_command:
            raise SystemExit("new: --worker-command names no program")
    else:
        worker_command = None
    worker_endpoint: str | None = args.worker_endpoint
    worker_ca: str | None = args.worker_ca
    if worker_command is None and (worker_endpoint is not None or worker_ca is not None):
        raise SystemExit("new: --worker-endpoint and --worker-ca need --worker-command")
    if args.command == "new-acp":
        command: list[str] = args.agent_command
        if not command:
            raise SystemExit("new-acp needs an agent command after --")
        return AcpSpec(
            cwd=cwd,
            env=env,
            command=command,
            inherit_env=not args.no_inherit_env,
            permission=args.permission,
            mcp_servers=_mcp_servers(args.mcp_config, args.channel),
            worker_command=worker_command,
            worker_endpoint=worker_endpoint,
            worker_ca=worker_ca,
            supervisor=args.supervisor,
            supervisor_permission_timeout=args.supervisor_permission_timeout,
            supervisor_permission_absent_timeout=args.supervisor_permission_absent_timeout,
            supervisor_nudge_budget=args.supervisor_nudge_budget,
            tags=tags,
        )
    if args.command == "new-sdk":
        return ClaudeSdkSpec(
            cwd=cwd,
            env=env,
            command=[args.claude],
            model=args.model,
            permission=args.permission,
            mcp_servers=_mcp_servers(args.mcp_config, args.channel),
            worker_command=worker_command,
            worker_endpoint=worker_endpoint,
            worker_ca=worker_ca,
            supervisor=args.supervisor,
            supervisor_permission_timeout=args.supervisor_permission_timeout,
            supervisor_permission_absent_timeout=args.supervisor_permission_absent_timeout,
            supervisor_nudge_budget=args.supervisor_nudge_budget,
            tags=tags,
        )
    python_path = [str(Path(p).resolve()) for p in args.python_path]
    instructions = args.instructions_file.read_text() if args.instructions_file is not None else args.instructions
    if args.agent is None:
        source = {"instructions": instructions}
    elif instructions is not None:
        raise SystemExit("aid new-py: give an agent or instructions, not both")
    else:
        source = {"target": args.agent} if ":" in args.agent else {"agent": args.agent}
    return NativeSpec(
        cwd=cwd,
        env=env,
        python_path=python_path,
        permission=args.permission,
        mcp_servers=_mcp_servers(args.mcp_config, args.channel),
        worker_command=worker_command,
        worker_endpoint=worker_endpoint,
        worker_ca=worker_ca,
        max_context=args.max_context,
        max_requests=args.max_requests,
        model=args.model,
        supervisor=args.supervisor,
        supervisor_permission_timeout=args.supervisor_permission_timeout,
        supervisor_permission_absent_timeout=args.supervisor_permission_absent_timeout,
        supervisor_nudge_budget=args.supervisor_nudge_budget,
        tags=tags,
        tools=args.tool,
        spawn_models=args.spawn_model,
        private=Private(hosts=args.private) if args.private else None,
        **source,
    )


BRIEF = 120


def _tool_line(call: ToolCall, titles: dict[str, str]) -> str:
    """Updates carry only the call id, so `titles` keeps each call's name from its first event."""
    if call.title:
        titles[call.tool_call_id] = call.title
    parts = ["[tool]", titles.get(call.tool_call_id, call.tool_call_id)]
    if call.status:
        parts.append(call.status)
    detail = call.output if call.status == "failed" else call.input
    if detail is not None:
        text = " ".join((detail if isinstance(detail, str) else json.dumps(detail)).split())
        parts.append(text if len(text) <= BRIEF else text[: BRIEF - 1] + "…")
    return " ".join(parts)


_SHORTLIST: Final = """
WITH latest AS (
    SELECT * FROM verdicts AS v
    WHERE decided = (SELECT max(decided) FROM verdicts AS w WHERE w.finding = v.finding AND w.pass = v.pass)
)
SELECT f.id, replace(f.repo, rtrim(f.repo, replace(f.repo, '/', '')), '') AS repo,
    f.path || coalesce(':' || f.line_start, '') AS place, coalesce(h.severity, ai.severity, f.severity) AS severity,
    coalesce(ai.status, '-') AS ai, coalesce(h.status, '-') AS human, f.title
FROM findings AS f
LEFT JOIN latest AS ai ON ai.finding = f.id AND ai.pass = 'ai'
LEFT JOIN latest AS h ON h.finding = f.id AND h.pass = 'human'
{where}
ORDER BY CASE coalesce(h.severity, ai.severity, f.severity)
    WHEN 'critical' THEN 0 WHEN 'high' THEN 1 WHEN 'medium' THEN 2 WHEN 'low' THEN 3 ELSE 4 END, f.id
"""
"""Each finding with its latest verdict of each pass; a person's severity over the AI's over the reporter's."""


def _shortlist_sql(*, everything: bool, campaign: str | None = None) -> str:
    """`campaign`: only findings its sessions reported, `<campaign>.…`; the name is checked, so it goes in as text."""
    clauses = [] if everything else ["coalesce(h.status, ai.status, 'confirmed') NOT IN ('rejected', 'duplicate')"]
    if campaign is not None:
        if not re.fullmatch(r"[a-z0-9][a-z0-9-]*", campaign):
            raise SystemExit(f"aid findings shortlist: {campaign!r} is no campaign name")
        clauses.append(f"f.session LIKE '{campaign}.%'")
    return _SHORTLIST.format(where=f"WHERE {' AND '.join(clauses)}" if clauses else "")


def _query_table(result: QueryResult) -> str:
    """Column names first, then one line per row, cells tab-separated; a cell's tabs and newlines show as `\\t`
    and `\\n` so a row stays one line, and None is an empty cell."""
    lines = ["\t".join(result.columns)]
    lines += ["\t".join(_cell(value) for value in row) for row in result.rows]
    return "\n".join(lines)


def _cell(value: JsonValue) -> str:
    """One table cell; `aid.sql` answers with text, numbers, None and a blob's placeholder only."""
    if value is None:
        return ""
    return str(value).replace("\t", "\\t").replace("\n", "\\n")


def _history_line(entry: HistoryEntry, titles: dict[str, str]) -> str:
    item = entry.item
    match item:
        case PromptEntry():
            body = f"> {item.text}"
        case TextDelta():
            body = item.text
        case ThoughtDelta():
            body = f"(thinking) {item.text}"
        case ToolCall():
            body = _tool_line(item, titles)
        case Output():
            body = (
                f"[{item.stop_reason}]"
                if isinstance(item.output, str)
                else f"{json.dumps(item.output)} [{item.stop_reason}]"
            )
        case MessageEntry():
            body = f"[message from {item.sender or 'a person'}] {item.text}"
        case TurnError():
            body = f"[error {item.code}] {item.message}"
        case Started():
            how = "[resumed]" if item.resumed else "[started]"
            body = " ".join(p for p in (how, f"pid {item.pid}", item.agent, item.model, item.agent_session) if p)
        case Usage():
            # Cents, or two significant digits below a cent, as the web UI shows it.
            amount = item.cost.amount if item.cost is not None else 0.0
            shown = f"{amount:.2f}" if amount >= 0.01 or amount == 0 else f"{amount:.2g}"
            cost = [f"{shown} {item.cost.currency}"] if item.cost is not None else []
            body = " ".join([f"[usage] {item.input_tokens} in, {item.output_tokens} out", *item.models, *cost])
        case PermissionRequest() | PermissionDecision():
            body = _permission_line(item)
        case Lifecycle():
            body = " ".join(p for p in (f"[{item.event}]", item.detail) if p)
        case Note():
            body = f"[note {item.by or 'operator'}] {item.text}"
        case Withdrawn():
            body = f"[withdrawn] message {item.seq}"
        case RemoteControl():
            body = f"[remote] {item.session_url}"
    return f"{entry.seq:>6}  {body}"


def _session_line(info: SessionInfo) -> str:
    """Attention goes last: it is free text, and may hold tabs."""
    parts = [info.name, info.kind, "working" if info.working else "running" if info.running else "stopped"]
    if info.permissions:
        parts.append(f"{info.permissions} permission{'s' if info.permissions != 1 else ''}")
    if info.tags:
        parts.append(" ".join(f"{key}={value}" for key, value in sorted(info.tags.items())))
    if info.hidden:
        parts.append(f"hidden: {info.hidden}")
    if info.attention:
        parts.append(info.attention)
    return "\t".join(parts)


def _permission_line(item: PermissionRequest | PermissionDecision) -> str:
    match item:
        case PermissionRequest(questions=list(questions)):
            lines = [f"[permission {item.request_id}] {item.tool_name or ''} asks (answer with --answer N=VALUE):"]
            for number, question in enumerate(questions, 1):
                many = " (any number)" if question.multi_select else ""
                labels = ", ".join(o.label for o in question.options)
                lines.append(f"        {number}. {question.question}{many}" + (f" [{labels}]" if labels else ""))
            return "\n".join(lines)
        case PermissionRequest():
            options = ", ".join(f"{o.option_id} ({o.name})" for o in item.options)
            return f"[permission {item.request_id}] {item.tool_name or ''} {item.title or ''}: {options}"
        case PermissionDecision(by=PermissionDecider.TERMINAL):
            return f"[permission {item.request_id}] answered in the terminal"
        case PermissionDecision():
            by = f"plugin {item.plugin}" if item.plugin else item.by
            if item.answers:
                picked = "; ".join(f"{key} = {answer.joined()}" for key, answer in item.answers.items())
            else:
                picked = item.option_id or "cancelled"
            text = f": {item.text}" if item.text else ""
            return f"[permission {item.request_id}] {picked} by {by}{text}"


def form_answers(request: PermissionRequest, given: list[str]) -> dict[str, QuestionAnswer]:
    """`aid answer --answer N=VALUE` as a form's answers. N is the question's number or its text; a VALUE naming
    one of its options is a pick, anything else your own words. Repeat N for more picks."""
    questions = request.questions or []
    picks: dict[str, list[str]] = {}
    words: dict[str, list[str]] = {}
    for each in given:
        key, sep, value = each.partition("=")
        if not sep or not value:
            raise SystemExit(f"aid answer: {each!r} is not N=VALUE")
        question = next((q for q in questions if q.question == key), None)
        if question is None and key.isdigit() and 0 < int(key) <= len(questions):
            question = questions[int(key) - 1]
        if question is None:
            raise SystemExit(f"aid answer: the request asks no question {key!r}")
        picks.setdefault(question.question, [])
        words.setdefault(question.question, [])
        (picks if value in {o.label for o in question.options} else words)[question.question].append(value)
    return {key: QuestionAnswer(picks=picks[key], text=", ".join(words[key]) or None) for key in picks}


async def _client_command(args: argparse.Namespace) -> None:
    async with connect() as client:
        match args.command:
            case "new-acp" | "new-py" | "new-sdk":
                await client.create(args.name, _spec(args))
                print(args.name)
            case "list":
                query = " ".join([*args.terms, *args.tag])
                after: str | None = None
                while True:
                    page = await client.find_sessions(query, limit=FIND_LIMIT, after=after)
                    for info in page.sessions:
                        print(info.model_dump_json() if args.json else _session_line(info))
                    if (after := page.next) is None:
                        break
                if page.hidden:
                    print(f"{page.hidden} hidden sessions match too: add is:hidden", file=sys.stderr)
            case "summary":
                print((await client.session(args.name).summary()).model_dump_json(indent=2))
            case "history":
                page = await client.session(args.name).history(before=args.before, limit=args.limit)
                if page.has_older and not args.json:
                    print(f"… {page.entries[0].seq if page.entries else page.total} older entries", file=sys.stderr)
                titles: dict[str, str] = {}
                for entry in page.entries:
                    print(entry.model_dump_json() if args.json else _history_line(entry, titles))
            case "agents":
                catalog = await client.agents()
                for agent in catalog.agents:
                    print(f"{agent.name}\t{agent.module}\t{agent.description}")
                for tool in catalog.tools:
                    print(f"tool {tool.name}\t{tool.module}\t{tool.description}")
                for problem in catalog.problems:
                    print(f"problem: {problem}", file=sys.stderr)
            case "models":
                listing = await client.models(args.provider)
                if args.provider and not listing.providers:
                    raise AidError("unknown_provider", f"no model provider {args.provider!r}")
                print(listing.model_dump_json(exclude_none=True))
                for row in listing.providers:
                    if row.problem:
                        print(f"problem: {row.name}: {row.problem}", file=sys.stderr)
            case "prompt":
                text = sys.stdin.read() if args.text == "-" else args.text
                titles: dict[str, str] = {}
                written = after_tool = False
                try:
                    attachments = [await anyio.Path(path).read_bytes() for path in args.attach]
                except OSError as error:
                    raise AidError("bad_attachment", f"cannot read {error.filename}: {error.strerror}") from None
                async for event in client.session(args.name).stream(text, attachments):
                    if isinstance(event, TextDelta):
                        # Each model response streams its own text: without a break they run together.
                        if written and after_tool:
                            print("\n", flush=True)
                        print(event.text, end="", flush=True)
                        written, after_tool = True, False
                    elif isinstance(event, ToolCall):
                        if args.verbose:
                            lead = "\n" if written and not after_tool else ""
                            print(lead + _tool_line(event, titles), file=sys.stderr, flush=True)
                        after_tool = True
                    elif isinstance(event, PermissionRequest | PermissionDecision):
                        print(f"\n{_permission_line(event)}", file=sys.stderr, flush=True)
                    elif isinstance(event, Output):
                        if not isinstance(event.output, str) and event.output is not None:
                            print(json.dumps(event.output, indent=2))
                        print(f"\n[{event.stop_reason}]", file=sys.stderr)
            case "message":
                text = sys.stdin.read() if args.text == "-" else args.text
                await client.send_message(args.name, text, sender=args.sender, delivery=args.delivery)
            case "withdraw":
                await client.withdraw_message(args.name, args.seq)
            case "fork":
                mode = "btw" if args.btw else "fork"
                print(await client.call_plugin("forks", "person_fork", session=args.name, mode=mode))
            case "start":
                await client.session(args.name).start()
            case "compact":
                print(await client.session(args.name).compact(args.focus))
            case "cancel":
                await client.session(args.name).cancel()
            case "answer":
                session = client.session(args.name)
                if not args.answer:
                    await session.answer(args.request, args.option, args.text)
                elif pending := next(
                    (p for p in (await session.status()).permissions if p.request_id == args.request), None
                ):
                    await session.answer(args.request, None, answers=form_answers(pending, args.answer))
                else:
                    raise SystemExit(f"aid answer: {args.name} waits on no permission request {args.request}")
            case "cd":
                session = client.session(args.name)
                if args.approve or args.decline:
                    await session.answer_directory(args.approve)
                elif args.path:
                    print(await session.change_directory(args.path))
                else:
                    raise SystemExit("aid cd: give a path, --approve or --decline")
            case "permissions":
                session = client.session(args.name)
                if args.set or args.default:
                    await session.set_permissions(_tool_modes(args.set), args.default)
                else:
                    for tool in (await session.status()).tools:
                        print(f"{tool.group}\t{tool.name}\t{tool.mode}\t{'set' if tool.set else 'default'}")
            case "sandbox":
                chosen = None if args.off else Sandbox(network=not args.no_network, writable=args.writable)
                await client.session(args.name).set_sandbox(chosen)
            case "model":
                await client.session(args.name).set_model(args.model)
            case "rewind":
                await client.session(args.name).rewind(args.turn)
            case "plan":
                await client.session(args.name).set_plan(args.state == "on")
            case "mcp":
                session = client.session(args.name)
                if args.reconnect:
                    await session.reconnect_mcp(args.reconnect)
                else:
                    print((await session.mcp_status()).model_dump_json())
            case "tag":
                session = client.session(args.name)
                if args.tags:
                    await session.set_tags(_tags(args.tags))
                else:
                    found = next((info for info in await client.sessions() if info.name == args.name), None)
                    if found is None:
                        raise SystemExit(f"aid tag: no session {args.name!r}")
                    for key, value in sorted(found.tags.items()):
                        print(f"{key}={value}")
            case "hide":
                await client.session(args.name).hide(args.reason)
            case "owner":
                await client.session(args.name).set_owner(args.user)
            case "unhide":
                await client.session(args.name).hide(None)
            case "supervise":
                await client.session(args.name).set_supervisor(args.supervisor)
            case "findings" if args.findings_command == "verdict":
                await client.call_plugin(
                    "findings",
                    "verdict",
                    finding=args.finding,
                    status=args.status,
                    note=args.note,
                    severity=args.severity,
                    duplicate_of=args.duplicate_of,
                )
            case "findings" if args.findings_command == "shortlist":
                answer = await client.call_plugin(
                    "findings", "query", sql=_shortlist_sql(everything=args.all, campaign=args.campaign)
                )
                result = QueryResult.model_validate(answer)
                print(_query_table(result))
                if result.truncated:
                    print(f"… more rows past {len(result.rows)}; use `aid findings query`", file=sys.stderr)
            case "investigation" if args.investigation_command == "start":
                config = _JSON.validate_json(args.config.read_bytes())
                print(json.dumps(await client.call_plugin("reverse", "start", config=config)))
            case "investigation" if args.investigation_command == "status":
                print(json.dumps(await client.call_plugin("reverse", "status", name=args.name)))
            case "prreview" if args.prreview_command == "start":
                config = _JSON.validate_json(args.config.read_bytes())
                print(json.dumps(await client.call_plugin("prreview", "start", config=config)))
            case "prreview" if args.prreview_command in {"status", "pause", "resume"}:
                print(json.dumps(await client.call_plugin("prreview", args.prreview_command, name=args.name)))
            case "prreview" if args.prreview_command in {"approve", "reject"}:
                decided = await client.call_plugin(
                    "prreview",
                    args.prreview_command,
                    run=args.run,
                    number=args.number,
                    head=args.head,
                    by=getpass.getuser(),
                    note=args.note,
                )
                print(json.dumps(decided))
            case "supervision" | "findings" | "investigation" | "prreview":
                if args.command == "supervision":
                    answer = await client.call_plugin("supervision", "query", sql=args.sql, session=args.session)
                elif args.command == "investigation":
                    answer = await client.call_plugin("reverse", "query", sql=args.sql)
                elif args.command == "prreview":
                    answer = await client.call_plugin("prreview", "query", sql=args.sql)
                else:
                    answer = await client.call_plugin("findings", "query", sql=args.sql)
                result = QueryResult.model_validate(answer)
                if args.table:
                    print(_query_table(result))
                    if result.truncated:
                        print(f"… more rows past {len(result.rows)}; narrow the query or aggregate", file=sys.stderr)
                else:
                    print(result.model_dump_json())
            case "slots":
                for given in _LIST.validate_python(await client.call(ListModelSlots())):
                    use = SlotUse.model_validate(given)
                    held = f"{len(use.holders)}/{use.capacity}"
                    print(f"{use.host}\t{held}\t{','.join(use.holders)}\t{len(use.waiting)} waiting")
            case "campaign":
                match args.campaign_command:
                    case "start":
                        config = _JSON.validate_json(args.config.read_bytes())
                        answer = await client.call_plugin("campaign", "start", config=config)
                    case "status":
                        answer = await client.call_plugin("campaign", "status", name=args.name)
                    case "resume" if args.config is not None:
                        config = _JSON.validate_json(args.config.read_bytes())
                        answer = await client.call_plugin("campaign", "resume", name=args.name, config=config)
                    case _:
                        answer = await client.call_plugin("campaign", args.campaign_command, name=args.name)
                print(json.dumps(answer))
            case "stop":
                await client.session(args.name).stop()
            case "delete":
                await client.session(args.name).delete()
            case "plugin":
                await _plugin_command(client, args)
            case other:
                raise SystemExit(f"unknown command {other!r}")


def _tags(settings: Sequence[str]) -> dict[str, str | None]:
    """KEY=VALUE pairs; an empty VALUE is None, which `SetTags` reads as removal."""
    tags: dict[str, str | None] = {}
    for setting in settings:
        key, sep, value = setting.partition("=")
        if not sep or not key:
            raise SystemExit(f"aid: {setting!r} is not KEY=VALUE")
        tags[key] = value or None
    return tags


def _tool_modes(settings: list[str]) -> dict[str, PermissionMode | None]:
    modes: dict[str, PermissionMode | None] = {}
    for setting in settings:
        name, sep, mode = setting.partition("=")
        if not sep or not name:
            raise SystemExit(f"aid permissions: {setting!r} is not TOOL=MODE")
        try:
            modes[name] = PermissionMode(mode) if mode else None
        except ValueError:
            raise SystemExit(f"aid permissions: {mode!r} is not allow, ask or deny") from None
    return modes


async def _plugin_command(client: Client, args: argparse.Namespace) -> None:
    match args.plugin_command:
        case "add":
            grants = frozenset(Grant(g) for g in args.grant) if args.grant else _declared_grants(args.name)
            print(await register_plugin(client, default_paths(), args.name, grants, public_key=args.public_key))
        case "list":
            for spec in await client.plugins():
                print(f"{spec.name}\t{','.join(sorted(spec.grants)) or '-'}\t{spec.public_key}")
        case "remove":
            await client.remove_plugin(args.name)
        case "run":
            raise SystemExit("aid plugin run connects as the plugin itself: it runs outside this command")
        case other:
            raise SystemExit(f"unknown plugin command {other!r}")


def _declared_grants(name: str) -> frozenset[Grant]:
    """The grants the plugins path's `name` declares. Explicit --grant stays for plugins registered from
    elsewhere, whose code lives on another host."""
    found = discover(plugins_path(), only=[name]).plugins.get(name)
    if found is None:
        raise SystemExit(
            f"aid plugin add: no plugin {name!r} on the plugins path: pass --grant, or set {ENV_PLUGINS_PATH}"
        )
    return found.grants


def _grant_flags(grants: frozenset[Grant]) -> str:
    return " ".join(f"--grant {grant.value}" for grant in sorted(grants, key=lambda grant: grant.value))


async def _run_plugin(name: str) -> None:
    """Run the plugin the plugins path names, connected as its registered name."""
    found = discover(plugins_path(), only=[name]).plugins.get(name)
    if found is None:
        raise SystemExit(f"aid plugin run: no plugin {name!r} on the plugins path")
    plugin = found()
    async with connect() as control:
        registered = {spec.name: spec.grants for spec in await control.plugins()}
    if name not in registered:
        raise SystemExit(
            f"aid plugin run: no plugin {name!r} registered: `aid plugin add {name} {_grant_flags(plugin.grants)}` first"
        )
    if missing := set(plugin.grants) - set(registered[name]):
        raise SystemExit(
            f"aid plugin run: {name!r} is registered without {_grant_flags(frozenset(missing))}: "
            f"`aid plugin add {name} {_grant_flags(plugin.grants)}` again to replace it"
        )
    try:
        async with connect(plugin=name) as client:
            await plugin_host.run(plugin, client)
    except AidError as error:
        if error.code != "forbidden":
            raise
        raise SystemExit(f"aid plugin run: the daemon refused {name!r}: it was removed mid-run") from error


def _preload(args: argparse.Namespace) -> list[str]:
    """The forkserver's preload: the default plus `--preload-module`, or only `--preload-module` after `--no-preload`."""
    modules: list[str] = args.preload_module or []
    return list(modules) if args.no_preload else [*PRELOAD, *modules]


def _launcher(args: argparse.Namespace) -> Launcher:
    if args.worker_command is None:
        if args.worker_endpoint is not None:
            raise SystemExit("aid daemon: --worker-endpoint needs --worker-command")
        return ForkserverLauncher(_preload(args))
    if args.worker_endpoint is None:
        raise SystemExit("aid daemon: --worker-command needs --worker-endpoint")
    trust_pem = Path(args.worker_ca).read_text() if args.worker_ca else ""
    return CommandLauncher(shlex.split(args.worker_command), args.worker_endpoint, trust_pem=trust_pem)


def _model_slots(given: list[str]) -> dict[str, int]:
    slots: dict[str, int] = {}
    for item in given:
        host, _, count = item.partition("=")
        if not host or not count.isdigit() or int(count) < 1:
            raise SystemExit(f"aid daemon: --model-slots takes HOST=N with N at least 1, not {item!r}")
        slots[host] = int(count)
    return slots


async def _serve(args: argparse.Namespace) -> None:
    launcher = _launcher(args)
    try:
        policy = tenancy.load_policy(args.policy) if args.policy is not None else None
    except (OSError, ValueError) as error:
        raise SystemExit(f"aid daemon: --policy {args.policy}: {error}") from None
    async with anyio.create_task_group() as tg:
        tg.start_soon(
            partial(
                daemon.run,
                default_paths(),
                launcher,
                workers_listen=args.workers_listen,
                allow_worker_command=args.allow_worker_command,
                model_slots=_model_slots(args.model_slots),
                policy=policy,
            )
        )
        with anyio.open_signal_receiver(signal.SIGTERM, signal.SIGINT) as signals:
            async for signum in signals:
                log.info("stopping_workers", signal=signal.Signals(signum).name)
                tg.cancel_scope.cancel()
                return


def _theme(spec: str) -> Theme:
    try:
        return Theme.parse(spec)
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e)) from None


def _secret(name: str) -> str:
    if not (value := os.environ.get(name)):
        raise SystemExit(f"aid web: set {name}")
    return value


async def _web(args: argparse.Namespace) -> None:
    oidc = OidcConfig(
        issuer=args.issuer,
        client_id=args.client_id,
        client_secret=_secret(ENV_CLIENT_SECRET),
        base_url=args.base_url or f"http://{args.bind}",
        allowed_emails=frozenset(email.lower() for email in args.allow_email),
        groups_claim=args.oidc_groups_claim,
        scopes=tuple(args.oidc_scope),
    )
    assets = Path(args.assets) if args.assets else None
    # About a second, once, before aid web listens.
    recognizer = await anyio.to_thread.run_sync(speech.load, Path(args.speech_model)) if args.speech_model else None
    grammars = Grammars(Path(args.grammars)) if args.grammars else None
    app = create_app(
        oidc,
        _secret(ENV_SESSION_SECRET),
        assets=assets,
        recognizer=recognizer,
        colors=args.theme,
        grammars=grammars,
        cwd_prefix=args.cwd_prefix,
    )
    shutdown = anyio.Event()
    async with anyio.create_task_group() as tg:
        tg.start_soon(lambda: serve_web(app, args.bind, shutdown=shutdown))
        with anyio.open_signal_receiver(signal.SIGTERM, signal.SIGINT) as signals:
            async for _signum in signals:
                shutdown.set()
                return


def main(argv: Sequence[str] | None = None) -> None:
    head, agent_command = _split_agent_command(sys.argv[1:] if argv is None else argv)
    args = _parser().parse_args(head)
    args.agent_command = agent_command
    if args.command == "plugin" and args.plugin_command == "run":
        configure_logging()
        try:
            anyio.run(_run_plugin, args.name)
        except AidError as error:
            raise SystemExit(f"aid plugin run: {error}") from None
        except LoopExit as error:
            raise SystemExit(str(error)) from None
        return
    if args.command == "guard":
        configure_logging()
        try:
            anyio.run(guard.main, args.plugin)
        except AidError as error:
            raise SystemExit(f"aid guard: {error}") from None
        except LoopExit as error:
            raise SystemExit(str(error)) from None
        return
    if args.command in ("daemon", "web", "worker"):
        configure_logging()
        if args.command == "worker":
            process_main(WorkerArgs.from_json(sys.stdin.read()))
        else:
            anyio.run(lambda: _serve(args) if args.command == "daemon" else _web(args))
        return
    try:
        anyio.run(_client_command, args)
    except AidError as error:
        raise SystemExit(f"aid: {error}") from None
    except ValidationError as error:
        # A value the request refuses, such as `--limit` past its cap: say which, not a traceback.
        problems = "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in error.errors())
        raise SystemExit(f"aid: {error.title}: {problems}") from None
