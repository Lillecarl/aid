"""Messages on the daemon's zmq sockets.

Clients talk to the daemon, and the daemon talks to workers, with the same
request models. A worker answers with the same reply models the daemon
forwards to the client, matched by request `id`. Every zmq message carries
one JSON-encoded model as its last frame.
"""

from __future__ import annotations

import json
import uuid
from enum import StrEnum
from typing import Annotated, Final, Literal

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, JsonValue, TypeAdapter

from aid.plugins import Grant, PluginSpec
from aid.spec import AgentKind, AgentSpec, PermissionMode, Sandbox, TagKey, TagValue
from aid_agent.events import AttachmentRef as AttachmentRef
from aid_agent.events import Cost as Cost
from aid_agent.events import Output as Output
from aid_agent.events import TextDelta as TextDelta
from aid_agent.events import ThoughtDelta as ThoughtDelta
from aid_agent.events import ToolCall as ToolCall
from aid_agent.events import ToolDiff as ToolDiff
from aid_agent.events import Usage as Usage
from aid_agent.events import clip as clip
from aid_agent.events import to_json as to_json

# Re-exported: aid's protocol carries them, and every `except AidError` in aid catches the library's.
from aid_models.errors import AidError as AidError
from aid_models.models_dev import ModelCost as ModelCost
from aid_models.models_dev import ModelEntry

PROTOCOL_VERSION = 1
NOTE_LIMIT: Final = 20_000
"""Characters in one `Note`: a progress line, not a transcript."""
HIDE_REASON_LIMIT: Final = 200
FIND_LIMIT: Final = 1000
WORK_TTL: Final = 120.0
"""Seconds an open work turn lasts without a `WorkOutput` for it."""
WORK_OUTPUT_LIMIT: Final = 65536


def _request_id() -> str:
    return uuid.uuid4().hex


class _Message(BaseModel):
    # The last: a field with a default is always sent, so the page's generated types (aid.schema) require it.
    model_config = ConfigDict(extra="forbid", frozen=True, json_schema_serialization_defaults_required=True)


class _Request(_Message):
    id: str = Field(default_factory=_request_id)


class CreateSession(_Request):
    op: Literal["create"] = "create"
    name: Annotated[str, Field(pattern=r"^[A-Za-z0-9_.-]{1,64}$")]
    spec: AgentSpec


class ListSessions(_Request):
    """Every session the caller may see, the most recently active first, hidden ones too (`SessionInfo.hidden`)."""

    op: Literal["list"] = "list"


class FindSessions(_Request):
    """The sessions `query` matches, without hidden ones, a page at a time (`aid.session_query.find`). Terms:
    a word (a tag key or a part of the name), `key=value`, `is:hidden|running|working|stopped`. A working session is
    on every first page."""

    op: Literal["find_sessions"] = "find_sessions"
    query: str = ""
    limit: int = Field(default=100, ge=1, le=FIND_LIMIT)
    after: str | None = None
    """The `next` of the page before."""


class Prompt(_Request):
    op: Literal["prompt"] = "prompt"
    session: str
    text: str
    attachments: list[str] = Field(default=[], validation_alias=AliasChoices("attachments", "images"))
    """Each attachment's bytes in base64 (#66, #72): PNG, JPEG, GIF, WebP or PDF. Native sessions take them, others refuse.
    `images` is the older name, still read."""


class Cancel(_Request):
    op: Literal["cancel"] = "cancel"
    session: str
    turn: str | None = None
    """When set, cancel only this turn. The worker rejects a stale review instead of cancelling newer work."""


class Steer(_Request):
    """Daemon to worker only: messages for the running `turn`, rendered as `text`. Done means the engine took them;
    a Failure leaves them to the turn's end. Any client that sends it is refused."""

    op: Literal["steer"] = "steer"
    session: str
    turn: str
    text: str


class CompactSession(_Request):
    """Summarize the session's history into a digest, outside a turn; the worker records a `compacted` lifecycle."""

    op: Literal["compact"] = "compact"
    session: str
    instructions: str = "Summarize this conversation so later turns can continue the work."
    """What the digest keeps: the caller names what the upcoming work needs."""


class StartSession(_Request):
    """Start a stopped session's worker without a turn. A running one is left be."""

    op: Literal["start"] = "start"
    session: str


class StopSession(_Request):
    """Stop the worker and keep the session's state, so the next prompt starts it again."""

    op: Literal["stop"] = "stop"
    session: str


class ChangeDirectory(_Request):
    """Move a session to another working directory: saved in its spec, and its worker restarted there if it runs.
    Refused while a turn runs. A relative `cwd` is taken from the session's current one."""

    op: Literal["cd"] = "cd"
    session: str
    cwd: str


class SetSandbox(_Request):
    """Change a native session's sandbox (`NativeSpec.sandbox`; None turns it off): saved in its spec, and a
    running worker restarts under it, at once when idle, else when its turn ends. Refused when bwrap cannot run
    the new sandbox here."""

    op: Literal["sandbox"] = "sandbox"
    session: str
    sandbox: Sandbox | None


class SetSupervisor(_Request):
    """Change the session that supervises this one (`spec.supervisor`; None ends supervision): saved in its spec,
    under the link's rules at creation (the supervisor exists, is not this session, closes no cycle). The worker
    keeps running: the supervision plugin picks the change up from the session list."""

    op: Literal["supervisor"] = "supervisor"
    session: str
    supervisor: str | None


class AppendNote(_Request):
    """Write a `Note` into a session's history: no turn, no model, the worker untouched. Plugins (`manage`) and the
    operator; never agents. The daemon stamps `by` with the plugin's name."""

    op: Literal["note"] = "note"
    session: str
    text: str = Field(min_length=1, max_length=NOTE_LIMIT)


class OpenWork(_Request):
    """Hold a session as working while a driver works for it outside any model turn (a plugin cloning, building):
    a turn of the daemon's, answered with its id. Lists show the session working, its live output streams what
    `WorkOutput` sends, and prompts are refused as busy until `CloseWork`, or until `WORK_TTL` passes without a
    call for it (a driver that died)."""

    op: Literal["work_open"] = "work_open"
    session: str
    title: str = Field(min_length=1, max_length=HIDE_REASON_LIMIT)


class WorkOutput(_Request):
    """Text for an open work turn's live output (never recorded), and a renewal of its `WORK_TTL`."""

    op: Literal["work_output"] = "work_output"
    session: str
    turn: str
    text: str = Field(default="", max_length=WORK_OUTPUT_LIMIT)


class CloseWork(_Request):
    op: Literal["work_close"] = "work_close"
    session: str
    turn: str


class SetHidden(_Request):
    """Hide a session from lists, saying why, or show it again (None). A prompt, a message or a start shows it
    again by itself."""

    op: Literal["hide"] = "hide"
    session: str
    reason: str | None = Field(default=None, min_length=1, max_length=HIDE_REASON_LIMIT)


class SetTags(_Request):
    """Change a session's tags (`spec.tags`): each key set to its value, or removed when the value is None; tags not
    named stay. Saved in its spec; the worker keeps running."""

    op: Literal["tags"] = "tags"
    session: str
    tags: dict[TagKey, TagValue | None]


class SetOwner(_Request):
    """Give a session and its descendants to a person (aid#90): `spec.owner`, None for the operator. Only the
    operator sends it: a session made before a policy, or one a person left, gets an owner this way."""

    op: Literal["owner"] = "owner"
    session: str
    owner: str | None


class RequestDirectory(_Request):
    """An agent asks to move its own session (`ChangeDirectory`). A person answers with `AnswerDirectory`, under
    every permission mode; an approved move waits for the running turn to end. A newer request replaces one still
    waiting."""

    op: Literal["cd_request"] = "cd_request"
    session: str
    cwd: str
    reason: str


class AnswerDirectory(_Request):
    """A person's answer to a session's `RequestDirectory`."""

    op: Literal["cd_answer"] = "cd_answer"
    session: str
    approve: bool


class DeleteSession(_Request):
    op: Literal["delete"] = "delete"
    session: str


class ListAgents(_Request):
    """The `aid.AgentDefinition`s on the daemon's plugins path."""

    op: Literal["agents"] = "agents"


class ListModels(_Request):
    """Model providers (`aid.ModelProvider` plugins, aid's built-in ones, and models.dev's) and, for `provider`,
    the models it serves. Answered from a subprocess (`python -m aid.model_lists`): the daemon imports no plugin."""

    op: Literal["models"] = "models"
    provider: str | None = None


class Principal(_Message):
    """The person a request comes from (aid#90): aid web's logged-in user, as a frame before the request on the
    control socket. No such frame: the operator."""

    user: Annotated[str, Field(min_length=1, max_length=320)]
    """The verified email aid web logged them in with."""
    groups: list[str] = Field(default_factory=list[str])


class Access(_Message):
    """What a principal may do (`aid.tenancy.access`): grants over their own sessions and over everyone else's."""

    user: str | None
    """None: the operator."""
    unrestricted: bool
    """The operator, or any principal while the daemon runs without a policy."""
    roles: list[str] = Field(default_factory=list[str])
    own: list[Grant] = Field(default_factory=list[Grant])
    others: list[Grant] = Field(default_factory=list[Grant])
    """Over sessions they do not own, the operator's included."""
    roots: list[str] = Field(default_factory=list[str])
    """Where a confined role's sessions may work; empty when no role is confined."""
    budget: float | None = None
    """USD the person's sessions may spend each calendar month (UTC); None: no limit."""
    spent: float = 0.0
    """USD their sessions' turns cost this month, as priced (`Usage.cost`); a turn without a price adds nothing."""


class GetAccess(_Request):
    """The sender's `Access`."""

    op: Literal["access"] = "access"


class GetHistory(_Request):
    """A page of a session's history: the newest entries before `before`, the oldest after `after`, or the
    newest of all when neither is given."""

    op: Literal["history"] = "history"
    session: str
    before: Annotated[int, Field(ge=0)] | None = None
    after: Annotated[int, Field(ge=-1)] | None = None
    limit: Annotated[int, Field(ge=1, le=1000)] = 100
    wait: Annotated[float, Field(ge=0, le=60)] = 0
    """With `after`: when nothing is newer yet, wait up to this many seconds for an entry. An empty page means
    none came."""


class Delivery(StrEnum):
    """When a message reaches a session that is in a turn."""

    INTERRUPT = "interrupt"
    """Into the running turn where the engine takes messages there (native between its steps, claude-sdk at its
    next model request); after the turn elsewhere."""
    WAIT_FOR_TURN = "wait_for_turn"
    """After the running turn ends, as a turn of its own."""


class SendMessage(_Request):
    """A message to another session. The daemon wakes it: a turn of its own when idle, the running turn where the
    engine takes it (`Delivery.INTERRUPT`). `sender` is a session name, or None for a person."""

    op: Literal["send"] = "send"
    to: str
    text: str
    sender: str | None = None
    delivery: Delivery = Delivery.INTERRUPT
    usage: Usage | None = None
    """Tokens the sender's work for this message used, such as a fork's turn. The daemon records it in the
    recipient's history after the message, so its summary counts it. Kept from the control socket and from a
    `supervise` plugin; dropped from an agent or any other plugin."""


class WithdrawMessage(_Request):
    """Take back a person's message (sender None) the session has not read yet, by its history `seq`. Control
    and the page only: an agent or plugin could otherwise drop another sender's relay."""

    op: Literal["withdraw"] = "withdraw"
    session: str
    seq: int


class QueuedMessage(_Message):
    """A message in history the session has not read yet."""

    seq: int
    sender: str | None
    text: str
    delivery: Delivery


class PersonMessage(_Request):
    """A person's message to a session, from the page. aid web sends it on as a `SendMessage` with no sender: the
    page cannot name one. Never on the daemon's sockets."""

    op: Literal["message"] = "message"
    to: str
    text: str
    delivery: Delivery = Delivery.INTERRUPT

    def as_send(self) -> SendMessage:
        return SendMessage(id=self.id, to=self.to, text=self.text, delivery=self.delivery)


class PersonFork(_Request):
    """A person's fork of a session, from the page: aid web sends it on as a `CallPlugin` of the forks plugin's
    `person_fork`, as the operator. `fork` keeps every tool; `btw` only reads. Done's data is the new name. Never on
    the daemon's sockets."""

    op: Literal["fork"] = "fork"
    session: str
    mode: Literal["fork", "btw"] = "fork"

    def as_call(self) -> CallPlugin:
        return CallPlugin(
            id=self.id, plugin="forks", method="person_fork", args={"session": self.session, "mode": self.mode}
        )


class ReceiveMessages(_Request):
    """The messages waiting for a session, taken out of its mailbox. Waits up to `wait` seconds for one to arrive;
    an empty list means none did. Only during a turn, between its steps (a native turn, with `wait` 0)."""

    op: Literal["receive"] = "receive"
    session: str
    wait: Annotated[float, Field(ge=0, le=60)] = 25


class ListModelSlots(_Request):
    """Each limited model host: its capacity, the sessions holding a slot and those waiting, in order."""

    op: Literal["model_slots"] = "model_slots"


class SlotUse(_Message):
    host: str
    capacity: int
    holders: list[str]
    waiting: list[str]


class AcquireModelSlot(_Request):
    """Answer once `token` holds one of the daemon's slots for model `host` (`aid.slots`). An agent connection asks
    for its own session."""

    op: Literal["model_slot"] = "model_slot"
    host: str
    token: Annotated[str, Field(min_length=1, max_length=64)]
    session: str | None = None
    """Stamped from the agent connection: whose worker's exit frees the slot."""


class ReleaseModelSlot(_Request):
    """Give back the slot `token` holds, or stop waiting for one."""

    op: Literal["model_slot_release"] = "model_slot_release"
    token: str


class GetStatus(_Request):
    op: Literal["status"] = "status"
    session: str


class QuestionAnswer(_Message):
    """One question's answer: option labels picked, the answerer's own words, or both."""

    picks: list[str] = []
    text: str | None = None

    def joined(self) -> str:
        """The picks, then the words, as one line: ", " between them."""
        return ", ".join([*self.picks, *([self.text] if self.text else [])])


class AnswerPermission(_Request):
    """A person's answer to a pending PermissionRequest: one of its options, or None to cancel it. `text`
    is the person's own words: with an option, alongside the pick; alone, the whole answer, which only a
    session whose agent reads answer text (the `ask_user` tool) takes. A form (`PermissionRequest.questions`)
    takes `answers` with no option instead."""

    op: Literal["answer_permission"] = "answer_permission"
    session: str
    request_id: str
    option_id: str | None
    text: str | None = None
    answers: dict[str, QuestionAnswer] | None = None
    plugin: str | None = None
    """The plugin answering. The daemon sets it from the connection's key, whatever the sender put here."""
    supervisor: str | None = None
    """The supervisor answering, which only a plugin granted `supervise` names: the daemon clears it for anyone
    else."""


class SetPermissions(_Request):
    """Change a session's permission modes: `default`, the spec's `permission`, and `tools` by name (None returns a
    tool to its default). Saved in the spec; a running worker applies them to its next
    request (claude-sdk: its next prompt), while a request already waiting keeps its own."""

    op: Literal["set_permissions"] = "set_permissions"
    session: str
    default: PermissionMode | None = None
    tools: dict[str, PermissionMode | None] = Field(default_factory=dict[str, PermissionMode | None])


class SetModel(_Request):
    """Change a session's model (`spec.model`): saved in its spec. A running worker whose backend changes it live
    (`Hello.sets_model`: claude-sdk) takes it at its next turn; any other restarts, at once when idle, else when its
    turn ends. Refused for ACP sessions, whose agent picks its own model."""

    op: Literal["set_model"] = "set_model"
    session: str
    model: Annotated[str, Field(pattern=r"^\S+$")]


class SetPlan(_Request):
    """Turn a claude-sdk session's plan mode on or off (`ClaudeSdkSpec.plan`): saved in its spec; a running worker
    applies it at its next turn, with no restart."""

    op: Literal["plan"] = "plan"
    session: str
    plan: bool


class Rewind(_Request):
    """Take a session back to the end of an earlier turn: the agent goes on from there, as if the turns after it never
    ran. aid's history keeps them, and a `Lifecycle(rewound)` entry, detail that turn, marks the point. Needs the
    turn's `Output.anchor` (claude-sdk); refused while a turn runs."""

    op: Literal["rewind"] = "rewind"
    session: str
    turn: str
    anchor: str | None = None
    """The turn's `Output.anchor`, which the daemon sets for the worker, whatever the sender put here."""


class GetMcpStatus(_Request):
    """A claude-sdk session's MCP servers as its running Claude process reports them (`McpServers` in `Done.data`).
    Starts nothing: with no process running the answer says so."""

    op: Literal["mcp_status"] = "mcp_status"
    session: str


class ReconnectMcp(_Request):
    """Have a claude-sdk session's running Claude process connect one MCP server again; refused `mcp_failed` with
    Claude's reason ("Connection closed")."""

    op: Literal["mcp_reconnect"] = "mcp_reconnect"
    session: str
    server: str = Field(min_length=1)


class McpServerState(_Message):
    """One MCP server as the engine reports it (claude-sdk: `mcp_status`, 2.1.346). Its configuration stays out:
    it holds commands and can hold headers."""

    name: str
    status: str
    """Claude's word: `connected`, `failed`, `needs-auth`, `pending`, `disabled`."""
    error: str | None = None
    tools: list[str] = Field(default_factory=list[str])


class McpServers(_Message):
    """`GetMcpStatus`'s answer. Lists every server the process has, those aid never configured included (a
    `claude` wrapper's own)."""

    running: bool
    """False: no Claude process runs now, so nothing is known; one starts with the next turn."""
    servers: list[McpServerState] = Field(default_factory=list[McpServerState])


class GetLive(_Request):
    """The `usertee` output the daemon still holds for a session, as a `LiveChunk`: the newest characters of the
    turn it last came in. Never recorded, so gone with the daemon."""

    op: Literal["live"] = "live"
    session: str


class AddPlugin(_Request):
    """Register a plugin, or replace its key and grants (`aid.plugins`)."""

    op: Literal["add_plugin"] = "add_plugin"
    spec: PluginSpec


class ListPlugins(_Request):
    """Done's data: every registered `PluginSpec`."""

    op: Literal["plugins"] = "plugins"


class RemovePlugin(_Request):
    op: Literal["remove_plugin"] = "remove_plugin"
    name: str


class CallPlugin(_Request):
    """Call a method a plugin serves (`Plugin.call`). The daemon names the caller: an agent's own session; on the
    control socket, the session the request names, or None for the operator. Done's data is the plugin's answer;
    a plugin's failure arrives as its own code."""

    op: Literal["call_plugin"] = "call_plugin"
    plugin: str
    method: str
    args: dict[str, JsonValue] = Field(default_factory=dict[str, JsonValue])
    caller: str | None = None


class ServeCalls(_Request):
    """From a plugin: deliver its calls to this connection, as `Invocation`s, until another of its connections asks.
    A restarted daemon knows no connection, so a serving plugin sends this again periodically."""

    op: Literal["serve_calls"] = "serve_calls"
    hooks: list[Literal["message"]] = Field(default_factory=list[Literal["message"]])
    """What the daemon asks this plugin before doing it (needs `supervise`). `message`: each `SendMessage`, before
    it is accepted; failing the invocation refuses the message with the plugin's code. A plugin that times out or
    is gone lets the message through."""


class MessageHook(_Message):
    """A `message` hook invocation's args: the message the daemon is about to accept."""

    to: str
    sender: str | None
    text: str


class CallResult(_Request):
    """From a plugin: its answer to an `Invocation`. A `code` means the call failed with `message`."""

    op: Literal["call_result"] = "call_result"
    call: str
    """The `Invocation`'s id."""
    data: JsonValue = None
    code: str | None = None
    message: str = ""


class GoalState(StrEnum):
    OPEN = "open"
    DONE = "done"
    DROPPED = "dropped"


class Goal(_Message):
    """One thing a supervised session works toward. The supervisor names them; a DONE-style token in the
    supervised session's output is a hint the supervisor verifies, never an event."""

    id: str
    text: str
    state: GoalState = GoalState.OPEN
    updated_at: float


GoalsAdapter: TypeAdapter[list[Goal]] = TypeAdapter(list[Goal])


class SearchResults(_Message):
    entries: list[HistoryEntry]
    """The newest matches first, capped at the request's limit."""
    total: int
    """Matches in the whole history."""


class QueryResult(_Message):
    """A read-only SQL question's answer (`aid.sql.ask`)."""

    columns: list[str]
    rows: list[list[JsonValue]]
    truncated: bool
    """More rows were left past the limit."""


class SupervisionFiring(_Message):
    """The daemon woke a supervisor at turn end or for a live suspicion. A suspicion is advisory: the
    supervisor judges it and may interrupt exactly the named turn."""

    type: Literal["supervision_firing"] = "supervision_firing"
    turn: str
    """The supervised turn being reviewed; it may still be running."""
    reason: str
    score: float | None
    """The loop score, or None with fewer than two recent outputs."""
    stuck_turns: int
    """Consecutive supervised turn ends scoring stuck, including this one."""


class SupervisionNudge(_Message):
    """The supervisor nudged its supervised session: what it said, and how many nudges this stuck episode
    holds including this one."""

    type: Literal["supervision_nudge"] = "supervision_nudge"
    text: str
    nudges: int


class SupervisionGoals(_Message):
    """A supervised session's goals changed under its supervisor's hand."""

    type: Literal["supervision_goals"] = "supervision_goals"
    action: Literal["added", "done", "dropped"]
    goal: Goal


class SupervisionEvent(_Message):
    """Something the supervision link did, on the supervised session's supervision topic. Observability
    only — control stays on the reliable paths, so a dropped event costs insight, never action. Exactly
    one side is set."""

    session: str
    """The supervised session."""
    supervisor: str
    firing: SupervisionFiring | None = None
    nudge: SupervisionNudge | None = None
    goals: SupervisionGoals | None = None


class GetSpec(_Request):
    """A session's spec. Specs hold env values and headers, often credentials: only `supervise` reads them. Done's
    data is the spec."""

    op: Literal["spec"] = "spec"
    session: str


class SetAttention(_Request):
    """Set what a session asks a person to look at, or clear it with None."""

    op: Literal["attention"] = "attention"
    session: str
    text: str | None


class PublishSupervision(_Request):
    """Publish `event` on its session's supervision topic (`aid.events.supervision_topic`)."""

    op: Literal["publish_supervision"] = "publish_supervision"
    event: SupervisionEvent


type Request = Annotated[
    GetStatus
    | CreateSession
    | ListSessions
    | Prompt
    | Cancel
    | Steer
    | CompactSession
    | StartSession
    | StopSession
    | DeleteSession
    | ChangeDirectory
    | SetSandbox
    | SetSupervisor
    | SetTags
    | SetOwner
    | SetHidden
    | FindSessions
    | OpenWork
    | WorkOutput
    | CloseWork
    | AppendNote
    | RequestDirectory
    | AnswerDirectory
    | ListAgents
    | ListModels
    | GetHistory
    | GetSummary
    | GetLive
    | SendMessage
    | WithdrawMessage
    | ReceiveMessages
    | AnswerPermission
    | SetPermissions
    | SetModel
    | SetPlan
    | Rewind
    | GetMcpStatus
    | ReconnectMcp
    | AddPlugin
    | ListPlugins
    | RemovePlugin
    | CallPlugin
    | ServeCalls
    | CallResult
    | GetSpec
    | SetAttention
    | PublishSupervision
    | ListModelSlots
    | AcquireModelSlot
    | ReleaseModelSlot
    | GetAccess,
    Field(discriminator="op"),
]


class AgentInfo(_Message):
    name: str
    description: str
    module: str


class ToolInfo(_Message):
    name: str
    description: str
    module: str


class ProviderInfo(_Message):
    name: str
    description: str
    module: str


class ProviderModels(_Message):
    name: str
    """The `provider/` prefix."""
    source: Literal["plugin", "builtin", "catalog"]
    """Who serves it: an `aid.ModelProvider` plugin, aid itself (anthropic and `aid_models.transport.OPENAI_COMPATIBLE`), or a
    models.dev entry that speaks Chat Completions."""
    description: str = ""
    key_env: str | None = None
    """The variable its key comes from, where it has one."""
    has_key: bool = False
    """`key_env` is set where the listing ran: the daemon's environment, before a spec's `env`."""
    models: list[ModelEntry] | None = None
    """For the provider asked about; None in the full listing."""
    problem: str | None = None
    """Why its own list could not be had: the models shown are models.dev's or a cached copy."""


class ModelListing(_Message):
    providers: list[ProviderModels]


class PluginInfo(_Message):
    name: str
    version: str
    description: str
    path: str
    requires: list[str]
    grants: list[Grant] | None
    """What its daemon task asks for; None when it has no task."""
    declined: str | None
    """Why its task declined to load (`aid.Plugin.available`)."""
    autostart: bool = False
    """The daemon hosts its task without `aid plugin add`, with the grants it declares."""


class AgentCatalog(_Message):
    agents: list[AgentInfo]
    tools: list[ToolInfo] = Field(default_factory=list[ToolInfo])
    providers: list[ProviderInfo] = Field(default_factory=list[ProviderInfo])
    model_providers: list[ProviderInfo] = Field(default_factory=list[ProviderInfo])
    """`aid.ModelProvider`s, by the prefix each serves; `providers` are instruction providers."""
    plugins: list[PluginInfo] = Field(default_factory=list[PluginInfo])
    problems: list[str]


class RemoteControl(_Message):
    """Claude Code's Remote Control bridge for the turn: join it in a browser or over the connect URL."""

    type: Literal["remote_control"] = "remote_control"
    session_url: str
    connect_url: str


def tool_text(value: object) -> str | None:
    """A tool's result as text: a string as it is, anything else as indented JSON."""
    if value is None or isinstance(value, str):
        return value
    return json.dumps(to_json(value), indent=2)


def history_line(item: HistoryItem) -> str | None:
    """One full line of a session's history, for supervision tails and search matches. Bookkeeping (starts,
    usage, lifecycle) is skipped: a supervisor judges the work, not the plumbing. Callers clip."""
    match item:
        case PromptEntry():
            return f"> {item.text}" + (f" [attachments: {len(item.attachments)}]" if item.attachments else "")
        case MessageEntry():
            return f"[message from {item.sender or 'a person'}] {item.text}"
        case TextDelta():
            return item.text
        case ThoughtDelta():
            return f"(thinking) {item.text}"
        case ToolCall():
            return " ".join(
                part for part in (f"[tool] {item.title or item.tool_call_id}", item.status, item.output) if part
            )
        case Output():
            output = item.output if isinstance(item.output, str) else json.dumps(item.output)
            return f"[{item.stop_reason}] {output}"
        case PermissionRequest():
            return f"[permission] {item.tool_name or 'question'}: {item.title or item.request_id}"
        case PermissionDecision():
            return f"[permission {item.request_id}] decided by {item.by}"
        case TurnError():
            return f"[error {item.code}] {item.message}"
        case _:
            return None


class StreamChunk(_Message):
    """A text or thinking delta of a running turn, published on its session's stream topic for every watcher, not
    only the client that prompted: a page with the chat open shows it until history records the joined block.
    Advisory: a dropped chunk shows late, when the block lands in history."""

    turn: str
    event: Annotated[TextDelta | ThoughtDelta, Field(discriminator="type")]


class LiveChunk(_Message):
    """Output an agent piped through `usertee` (`aid/usertee.py`), for a person to watch: published on its
    session's live topic, and the answer to `GetLive`. `turn` is the turn it came in, None outside one. Advisory
    and never recorded: a dropped chunk is gone."""

    turn: str | None
    text: str


class ToolEvent(_Message):
    """One tool-call event as the worker sent it, with its turn: published on its session's tool topic for
    subscribers tracking tool lifecycles by tool_call_id. Incremental like the worker's own events — empty
    fields keep what an earlier event of the call said — and advisory: join by tool_call_id, repair drops
    through history paging."""

    turn: str
    call: ToolCall


class TurnEvent(_Message):
    """A turn's boundary, published on its session's turn topic: started once the worker holds the prompt,
    ended once the daemon closes the turn. Advisory — every started has an ended, and drops repair through
    history and status — so subscribers track lifecycles without polling."""

    turn: str
    phase: Literal["started", "ended"]
    reason: str | None = None
    """started: `prompt` (a client asked) or `wake` (the daemon did); ended: `done`, a failure code, or
    `worker_exited`."""


class PermissionChoice(_Message):
    option_id: str
    name: str
    kind: str
    """ACP's option kind (allow_once, allow_always, reject_once, reject_always), or `ask_once` for an
    `ask_user` alternative, which is neither an approval nor a refusal."""
    recommended: bool = False
    """The `ask_user` alternative picked automatically when nobody answers in time."""


class QuestionOption(_Message):
    label: str
    description: str | None = None


class Question(_Message):
    """One question of a form an agent asks (Claude's AskUserQuestion)."""

    question: str
    header: str | None = None
    """A short tag for the question."""
    options: list[QuestionOption] = []
    multi_select: bool = False


class PermissionRequest(_Message):
    """The agent asks before a tool call, and waits for a PermissionDecision. A session whose permission mode is
    `ask` waits for a person to answer it (`AnswerPermission`). A question from the `ask_user` tool is the
    same shape: `tool_name` is the tool, `title` the question, `options` its alternatives (possibly none).
    A form (`questions`) offers no options: it is answered by `answers`, or cancelled."""

    type: Literal["permission_request"] = "permission_request"
    request_id: str
    tool_call_id: str
    tool_name: str | None = None
    title: str | None = None
    kind: str | None = None
    input: JsonValue = None
    options: list[PermissionChoice]
    mode: PermissionMode | None = None
    """The tool's mode when the agent asked: who answers first. None where aid does not know it (Claude's own
    asking, for a tool `tool_permissions` names no mode for)."""
    questions: list[Question] | None = None
    plan: str | None = None
    """A plan the agent asks to carry out (Claude's `ExitPlanMode`), as Markdown: allowing it approves the plan,
    refusing keeps the agent planning, with the answer's `text` as feedback."""


def answers_problem(request: PermissionRequest, answers: dict[str, QuestionAnswer]) -> str | None:
    """Why `answers` cannot answer `request`, or None. Keys are question texts; questions left out go
    unanswered."""
    if request.questions is None:
        return "this request takes an option, not answers"
    if not answers:
        return "no question answered; cancel instead"
    asked = {q.question: q for q in request.questions}
    for key, answer in answers.items():
        if (question := asked.get(key)) is None:
            return f"no question {key!r}"
        if not answer.picks and not answer.text:
            return f"{key!r}: an answer needs a pick or your own words"
        labels = {o.label for o in question.options}
        if unknown := [pick for pick in answer.picks if pick not in labels]:
            return f"{key!r}: {unknown[0]!r} is not one of its options"
        if not question.multi_select and len(answer.picks) > 1:
            return f"{key!r} takes one pick"
    return None


class PermissionDecider(StrEnum):
    PERSON = "person"
    POLICY = "policy"
    """The session's permission mode answered, with no one asked."""
    TIMEOUT = "timeout"
    """Nobody answered in time; the request was refused."""
    AUTO = "auto"
    """Nobody answered in time; the `ask_user` tool picked the recommended option."""
    CANCEL = "cancel"
    """The turn ended first."""
    TERMINAL = "terminal"
    """Someone answered in the agent's own terminal; aid does not see which answer."""
    PLUGIN = "plugin"
    """A plugin answered (`aid.plugins`); the decision names it."""
    SUPERVISOR = "supervisor"
    """The supervised session's supervisor answered, after the person did not; the decision names it."""


class PermissionDecision(_Message):
    type: Literal["permission_decision"] = "permission_decision"
    request_id: str
    option_id: str | None
    """The chosen option; None when the request was cancelled, or a form answered (`answers`)."""
    text: str | None = None
    """The person's own words, with the pick or alone."""
    answers: dict[str, QuestionAnswer] | None = None
    """A form's answers, by question text."""
    by: PermissionDecider
    plugin: str | None = None
    """The plugin that answered, when `by` is plugin."""
    supervisor: str | None = None
    """The supervisor that answered, when `by` is supervisor."""


class PermissionEvent(_Message):
    """A permission request or its decision as the worker sent it, with its turn: published on its session's
    permission topic. Observability only — answering stays on the permission paths, so a dropped event costs
    insight, never a hung agent. Exactly one side is set."""

    turn: str
    request: PermissionRequest | None = None
    decision: PermissionDecision | None = None


type SessionEvent = Annotated[
    TextDelta | ThoughtDelta | ToolCall | PermissionRequest | PermissionDecision | Usage | Output | RemoteControl,
    Field(discriminator="type"),
]


class Started(_Message):
    """A worker started, and what its backend said about itself. The daemon records one per start."""

    type: Literal["started"] = "started"
    pid: int
    agent_session: str | None = None
    """The agent's own session id: ACP's, or Claude Code's (its transcript's name). None for native."""
    resumed: bool = False
    """It carried on an earlier agent session rather than starting one."""
    agent: str | None = None
    """The agent's name and version where it reports them, such as `claude-agent-acp 0.75.1`."""
    model: str | None = None
    """The model when the session started, where the agent reports one. A turn's Usage names what it used."""


class Lifecycle(_Message):
    """Something happened to the agent's session outside a prompt: it compacted its context, the session moved
    directory, it changed its sandbox or model, or the engine started a turn by itself (`woke`, that turn's first
    entry)."""

    type: Literal["lifecycle"] = "lifecycle"
    event: Literal[
        "compacted", "cleared", "ended", "model", "moved", "planning", "rewound", "sandboxed", "supervised", "woke"
    ]
    detail: str | None = None
    """Why: `manual` or `auto` for a compaction; Claude's exit reason for an end; the new working directory for a
    move (`ChangeDirectory`); the new sandbox, or `off`, for `SetSandbox`; the new model for `SetModel`; `on` or
    `off` for `SetPlan`; the turn
    gone back to for `Rewind` (the turns after it, up to here, no longer count); the new supervisor, or `off`, for
    `SetSupervisor`; what the engine said woke it, if anything, for `woke`."""
    summary: str | None = None
    """A compaction's summary: what the agent keeps of the conversation before it."""


class Note(_Message):
    """A line a plugin or the operator wrote into the session's history, outside any turn: what a driver did for
    the session (a review run's progress). The agent never sees it; no model runs for it."""

    type: Literal["note"] = "note"
    text: str
    by: str | None = None
    """The plugin that wrote it, stamped by the daemon; None for the operator."""


class Withdrawn(_Message):
    """A person took back their message at `seq` before the session read it."""

    type: Literal["withdrawn"] = "withdrawn"
    seq: int


class PromptEntry(_Message):
    type: Literal["prompt"] = "prompt"
    text: str
    attachments: list[AttachmentRef] = Field(default=[], validation_alias=AliasChoices("attachments", "images"))
    """Transcripts before #72 name it `images`."""


class TurnError(_Message):
    """A prompt that ended in a Failure rather than an Output."""

    type: Literal["error"] = "error"
    code: str
    message: str


class MessageEntry(_Message):
    """A message another session, or a person, sent to this one."""

    type: Literal["message"] = "message"
    sender: str | None
    text: str
    delivery: Delivery = Delivery.INTERRUPT


type HistoryItem = Annotated[
    PromptEntry
    | MessageEntry
    | Started
    | Lifecycle
    | Note
    | Withdrawn
    | TextDelta
    | ThoughtDelta
    | ToolCall
    | PermissionRequest
    | PermissionDecision
    | Usage
    | Output
    | RemoteControl
    | TurnError,
    Field(discriminator="type"),
]


class HistoryEntry(_Message):
    seq: int
    """Position in the session's history, from 0. Pages are asked for by it."""
    at: float
    """Unix time the entry was written."""
    turn: str
    """The id of the prompt request this entry belongs to."""
    item: HistoryItem


class HistoryPage(_Message):
    entries: list[HistoryEntry]
    has_older: bool
    has_newer: bool
    total: int


class FileActivity(_Message):
    path: str
    """As the agent named it: absolute, or relative to the session's directory."""
    reads: int = 0
    writes: int = 0
    last_seq: int
    """The history entry of its latest tool call."""


class SessionSummary(_Message):
    """A session's whole history, totalled. Token counts sum each turn's Usage, so they cover what the agents
    reported and nothing more (see Usage)."""

    turns: int = 0
    starts: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    thought_tokens: int = 0
    requests: int = 0
    models: dict[str, int] = Field(default_factory=dict[str, int])
    """Turns per model."""
    cost: dict[str, float] = Field(default_factory=dict[str, float])
    """Per currency: the last cost each agent session reported, summed over the agent sessions."""
    agent_sessions: list[str] = Field(default_factory=list[str])
    """Oldest first."""
    files: list[FileActivity] = Field(default_factory=list[FileActivity])
    """Most recently touched first."""


class GetSummary(_Request):
    op: Literal["summary"] = "summary"
    session: str


class SessionInfo(_Message):
    name: str
    kind: AgentKind
    running: bool
    permissions: int = 0
    """Permission requests the agent waits on an answer to."""
    working: bool = False
    """A turn is running."""
    attention: str | None = None
    """What the agent asks a person to look at, in its own words."""
    parent: str | None = None
    """The spec's `parent`: the session this one works for."""
    supervisor: str | None = None
    """The spec's `supervisor`: the session watching this one."""
    owner: str | None = None
    """The spec's `owner`: the person whose session it is; None, the operator's."""
    private: bool = False
    """The spec sets `private`: only the operator, `private` plugins and private sessions see this one."""
    tags: dict[str, str] = Field(default_factory=dict[str, str])
    """The spec's `tags`."""
    hidden: str | None = None
    """Why lists leave it out: its own reason (`SetHidden`), else `linked`, `tab of <parent>` or `stale: …`."""
    active_at: float = 0.0
    """The newest history entry's time, notes included, to the minute; at a daemon start the history file's."""


class SessionPage(_Message):
    sessions: list[SessionInfo]
    hidden: int
    """Hidden sessions the query matched and left out."""
    next: str | None = None
    """The cursor of the next page, if there is one."""


class SessionTool(_Message):
    """A tool the worker's agent has, as its permissions see it."""

    name: str
    group: str
    """Where the tool comes from: `coding`, `aid`, a plugin's name, or `agent` for the agent's own."""
    asks: bool
    """It asks for itself, and its mode defaults to the session's (`Tool.asks`)."""


class ToolMode(SessionTool):
    mode: PermissionMode | None
    """What the session answers now. None: the agent's own rules decide (claude-sdk), and aid answers what they ask
    with the session's `permission`."""
    set: bool
    """`mode` is the tool's own setting, not its default."""


class DirectoryRequest(_Message):
    cwd: str
    """Absolute, as the daemon resolved it."""
    reason: str
    approved: bool = False


class SessionStatus(_Message):
    """What a session is doing now, and what it runs. Never env values or MCP headers: those hold credentials."""

    name: str
    kind: AgentKind
    running: bool
    busy: bool
    """A turn is running, a client's or a wake."""
    pending: int
    """Messages waiting for the running turn to end, or to be handed to it."""
    queued: list[QueuedMessage] = Field(default_factory=list[QueuedMessage])
    """Those messages, oldest first."""
    pid: int | None
    cwd: str
    runs: str
    """The agent command, or the native agent's name or target."""
    mcp_servers: list[str]
    aid_tools: bool
    agent_session: str | None = None
    """From the last start (`Started`); None before the first."""
    agent: str | None = None
    model: str | None = None
    """What the latest turn used, since this daemon started; else the model at the last start."""
    permissions: list[PermissionRequest] = Field(default_factory=list[PermissionRequest])
    """Requests the agent waits on an answer to."""
    tools: list[ToolMode] = Field(default_factory=list[ToolMode])
    """The tools the worker reported (native, claude-sdk) or the agent asked about (ACP), with the modes the spec
    gives them now."""
    sandbox: Sandbox | None = None
    """A native session's sandbox (`NativeSpec.sandbox`)."""
    plan: bool | None = None
    """A claude-sdk session's plan mode (`ClaudeSdkSpec.plan`); None for other kinds."""
    permission: PermissionMode | None = None
    """The spec's mode for tools without their own: native tools that ask for themselves, other kinds' requests."""
    working: bool = False
    """A turn is running."""
    attention: str | None = None
    """What the agent asks a person to look at, in its own words."""
    parent: str | None = None
    """The spec's `parent`: the session this one works for."""
    supervisor: str | None = None
    """The spec's `supervisor`: the session watching this one, and answering its supervisor-mode requests."""
    owner: str | None = None
    """The spec's `owner`."""
    private: bool = False
    """The spec sets `private`."""
    directory_request: DirectoryRequest | None = None
    """The agent's request to move (`RequestDirectory`), waiting for a person, or approved and waiting for the
    turn to end."""
    cost: dict[str, float] = Field(default_factory=dict[str, float])
    """Per currency, accumulated as SessionSummary.cost: the last cost each agent session reported, summed
    over the agent sessions. Safe here: amounts, never credentials."""
    context_used: int | None = None
    """The latest turn's context, as its Usage measured it; None until a turn measured one."""
    context_size: int | None = None
    """What `context_used` is measured against (Usage.context_size)."""


class Event(_Message):
    reply: Literal["event"] = "event"
    id: str
    event: SessionEvent


class Done(_Message):
    reply: Literal["done"] = "done"
    id: str
    data: JsonValue = None


class Failure(_Message):
    reply: Literal["failure"] = "failure"
    id: str
    code: str
    message: str


class Hello(_Message):
    """First message from a worker, once its backend is ready for prompts."""

    reply: Literal["hello"] = "hello"
    started: Started
    tools: list[SessionTool] = Field(default_factory=list[SessionTool])
    """The agent's tools, for backends that know them at start (native). Empty keeps what the daemon holds."""
    steers: bool = False
    """The backend takes interrupting messages into a running turn when the daemon sends them (`Steer`)."""
    sets_model: bool = False
    """The backend changes its model live on `SetModel`, with no restart."""


class ToolsReported(_Message):
    """From a worker, unasked: its agent's tools, for a backend that learns them later than Hello (claude-sdk, at
    each prompt's `system init`). Sent when they change."""

    reply: Literal["tools"] = "tools"
    tools: list[SessionTool]


class StartFailed(_Message):
    """Instead of Hello, from a worker whose backend did not start. It exits right after."""

    reply: Literal["start_failed"] = "start_failed"
    message: str


class Observed(_Message):
    """From a worker, unasked: an entry outside any prompt's turn, such as a compaction the backend chose. The worker
    names the turn; the daemon records the entry under it."""

    reply: Literal["observed"] = "observed"
    turn: str
    item: HistoryItem


class Notify(_Message):
    """From a worker, unasked: a watch on one of its background tasks fired, and the session should hear
    about it. The daemon records it and wakes the session: a turn of its own when idle, the next turn when
    one runs."""

    reply: Literal["notify"] = "notify"
    task_id: str
    text: str


class Woke(_Message):
    """From a worker, unasked: its engine started a turn by itself (Claude Code, when a background task ended).
    The turn's events and its Done or Failure follow under `turn`, the worker's id; the daemon routes it as a wake
    turn."""

    reply: Literal["woke"] = "woke"
    turn: str
    detail: str | None = None
    """What the engine said woke it, such as a background task's summary."""


class Live(_Message):
    """From a worker, unasked: output its agent piped through `usertee`, for the daemon to show live. Never
    recorded."""

    reply: Literal["live"] = "live"
    text: str


class Invocation(_Message):
    """From the daemon to a plugin serving calls (`ServeCalls`), unasked: a `CallPlugin` to answer with a
    `CallResult`. The id is the daemon's, never the caller's request id."""

    reply: Literal["invocation"] = "invocation"
    id: str
    caller: str | None
    method: str
    args: dict[str, JsonValue]
    owner: str | None = None
    """The person the call acts for (aid#90): the caller session's owner, else the person aid web relays for; None
    for the operator and ownerless sessions. A plugin scoping by tenant authorizes by this."""
    hook: Literal["message"] | None = None
    """Set for a hook (`ServeCalls.hooks`): args are its model, such as `MessageHook`, and there is no caller."""


class ChannelMessage(_Message):
    """From a worker, unasked: one of the session's channel MCP servers pushed a message (#91). The daemon records it
    from `channel:<server>` and wakes the session as for any message; `text` is already the `<channel>` block."""

    reply: Literal["channel"] = "channel"
    server: str
    text: str


type Reply = Annotated[
    Event
    | Done
    | Failure
    | Hello
    | ToolsReported
    | StartFailed
    | Observed
    | Notify
    | Woke
    | Live
    | Invocation
    | ChannelMessage,
    Field(discriminator="reply"),
]

RequestAdapter: TypeAdapter[Request] = TypeAdapter(Request)
ReplyAdapter: TypeAdapter[Reply] = TypeAdapter(Reply)
SessionInfosAdapter: TypeAdapter[list[SessionInfo]] = TypeAdapter(list[SessionInfo])


def encode(message: _Message) -> bytes:
    return message.model_dump_json().encode()


def decode_request(data: bytes) -> Request:
    return RequestAdapter.validate_json(data)


def request_id(data: bytes) -> str:
    """The id a request that fails to decode was sent under, for the Failure that answers it: a client waits for
    its own id, and a reply under none never reaches it. "" when the frame names none."""
    try:
        message: JsonValue = json.loads(data)
    except ValueError:
        return ""
    identity = message.get("id") if isinstance(message, dict) else None
    return identity if isinstance(identity, str) else ""


def decode_reply(data: bytes) -> Reply:
    return ReplyAdapter.validate_json(data)
