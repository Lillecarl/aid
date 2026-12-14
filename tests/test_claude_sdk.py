"""Claude SDK backend: round-trip, resume, live deltas, and the permission flow. Daemon-free."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Final

import anyio
import pytest
from pydantic import JsonValue, ValidationError

from aid.backends import claude_sdk
from aid.backends.claude_sdk import (
    RESUME_AT_FILE,
    SESSION_ID_FILE,
    USAGE_FILE,
    ClaudeSdkBackend,
    ModelTotals,
    open_sdk,
    spent,
)
from aid.mcp import AID_TOOLS_RULE, MCP_CONFIG_FILE
from aid.protocol import (
    AidError,
    AnswerPermission,
    McpServers,
    McpServerState,
    Output,
    PermissionDecider,
    PermissionDecision,
    PermissionRequest,
    QuestionAnswer,
    RemoteControl,
    TextDelta,
    ThoughtDelta,
    ToolCall,
    Usage,
)
from aid.spec import BUILTIN_MCP_SERVER, AgentKind, ClaudeSdkSpec, PermissionMode

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable
    from pathlib import Path

    from aid.backends.base import TurnReader
    from aid.protocol import SessionEvent


FAKE_ID = "sess-123"

PERMISSION_LINE = (
    '{"type":"control_request","request_id":"cr-1","request":{"subtype":"can_use_tool",'
    '"tool_name":"Bash","action_description":"Run echo hi","tool_use_id":"tu-1","input":{"command":"echo hi"}}}'
)

QUESTIONS: Final = {
    "questions": [
        {
            "question": "Which colour?",
            "header": "Colour",
            "options": [{"label": "Red", "description": "warm"}, {"label": "Blue", "description": "cool"}],
            "multiSelect": False,
        },
        {
            "question": "Which pets?",
            "header": "Pets",
            "options": [{"label": "Cat", "description": "", "preview": "kept"}, {"label": "Dog", "description": ""}],
            "multiSelect": True,
        },
    ]
}
"""AskUserQuestion's input as Claude Code 2.1.346 sends it; `preview` stands for a field aid does not model."""

MCP_SERVERS: Final[list[JsonValue]] = [
    {
        "name": "fake",
        "status": "connected",
        "serverInfo": {"name": "fake", "version": "1"},
        "config": {"type": "http", "url": "https://mcp.test", "headers": {"Authorization": "Bearer SECRET"}},
        "transport": "http",
        "scope": "dynamic",
        "source": "dynamic",
        "tools": [{"name": "ping", "annotations": {}}],
    },
    {
        "name": "broken",
        "status": "failed",
        "error": "Connection closed",
        "config": {"type": "stdio", "command": "false", "args": []},
        "transport": "stdio",
        "scope": "dynamic",
        "source": "dynamic",
    },
]
"""`mcp_status`'s servers as Claude Code 2.1.346 reports them; `config` can hold headers."""

QUESTION_LINE: Final = json.dumps(
    {
        "type": "control_request",
        "request_id": "cr-1",
        "request": {
            "subtype": "can_use_tool",
            "tool_name": "AskUserQuestion",
            "display_name": "AskUserQuestion",
            "input": QUESTIONS,
            "tool_use_id": "tu-1",
            "requires_user_interaction": True,
        },
    }
)

FAKE_CLAUDE = """\
#!/bin/sh
# apply_flag_settings, set_model and set_permission_mode, answered whenever they come as claude 2.1.346 answers
# them; every other line reaches the modes.
if [ -z "$FAKE_FILTERED" ]; then
  fifo="$FAKE_CLAUDE_STDIN.$$.fifo"; mkfifo "$fifo"
  exec 3>&1 4<&0  # 4: sh gives a background list /dev/null as stdin unless it names one
  (
    while IFS= read -r line; do
      case "$line" in
        *'"apply_flag_settings"'*|*'"set_model"'*|*'"set_permission_mode"'*|*'"mcp_reconnect"'*)
          echo "$line" >> "$FAKE_CLAUDE_STDIN"
          id=$(echo "$line" | grep -o '"request_id": *"[^"]*"' | cut -d'"' -f4)
          err=''; [ "$FAKE_APPLY" = error ] && err=',"error":"Connection closed"'
          echo '{"type":"control_response","response":{"subtype":"'"${FAKE_APPLY:-success}"'","request_id":"'$id'"'"$err"'}}' >&3 ;;
        *'"mcp_status"'*)
          id=$(echo "$line" | grep -o '"request_id": *"[^"]*"' | cut -d'"' -f4)
          echo '{"type":"control_response","response":{"subtype":"success","request_id":"'$id'","response":{"mcpServers":[__MCP_SERVERS__]}}}' >&3 ;;
        *) printf '%s\\n' "$line" ;;
      esac
    done
  ) <&4 > "$fifo" &
  FAKE_FILTERED=$! exec "$0" "$@" < "$fifo" 3>&- 4<&-
fi
trap 'kill $FAKE_FILTERED 2>/dev/null' EXIT  # it holds stdout: Claude's exit must close it
rm -f "$FAKE_CLAUDE_STDIN".*.fifo
echo "$@" >> "$FAKE_CLAUDE_ARGV"
permission_line='__PERMISSION_LINE__'
# Real claude serves turns until stdin closes; the other modes end after one, as a process that died would.
if [ "$FAKE_CLAUDE_MODE" = persist ]; then
  n=0
  while read line; do
    echo "$line" >> "$FAKE_CLAUDE_STDIN"
    case "$line" in *'"type": "user"'*)
      n=$((n+1))
      echo '{"type":"system","subtype":"init","session_id":"sess-123","tools":["Bash","Read","mcp__aid__send_message"]}'
      echo '{"type":"assistant","uuid":"a-'$n'","message":{"role":"assistant","content":[{"type":"text","text":"turn '$n'"}]}}'
      echo '{"type":"result","subtype":"success","result":"turn '$n'"}' ;;
    esac
  done
  echo "exited on eof" >> "$FAKE_CLAUDE_STDIN"
  exit 0
fi
# Session totals in each result, as claude 2.1.346 reports them: they grow by one turn's spend each, from FAKE_SPENT.
if [ "$FAKE_CLAUDE_MODE" = usage ]; then
  n=${FAKE_SPENT:-0}
  while read line; do
    echo "$line" >> "$FAKE_CLAUDE_STDIN"
    case "$line" in *'"type": "user"'*)
      n=$((n+1))
      echo '{"type":"system","subtype":"init","session_id":"sess-123","model":"claude-haiku-4-5","tools":["Bash"]}'
      [ "$n" = "${FAKE_BARE:-}" ] && echo '{"type":"result","subtype":"success","result":"bare"}' && continue
      echo '{"type":"result","subtype":"success","result":"turn '$n'","session_id":"sess-123","num_turns":2,'\
'"usage":{"input_tokens":8,"iterations":[{"input_tokens":8,"cache_read_input_tokens":1000,'\
'"cache_creation_input_tokens":100,"output_tokens":20}]},"modelUsage":{"claude-haiku-4-5":{"inputTokens":'$((10*n))','\
'"outputTokens":'$((50*n))',"cacheReadInputTokens":'$((2000*n))',"cacheCreationInputTokens":'$((100*n))','\
'"thinkingTokens":'$((30*n))',"costUSD":0.0'$n',"contextWindow":200000}}}' ;;
    esac
  done
  exit 0
fi
# Lifecycle modes, as claude 2.1.346 reports each user message by the uuid it came with (msg_lifecycle_v1).
user() {  # the next user line's uuid; other lines (the Remote Control enable, answers) are only logged
  while read line; do
    echo "$line" >> "$FAKE_CLAUDE_STDIN"
    case "$line" in *'"type": "user"'*) echo "$line" | grep -o '"uuid": *"[^"]*"' | cut -d'"' -f4; return ;; esac
  done
}
life() { echo '{"type":"command_lifecycle","command_uuid":"'$1'","state":"'$2'"}'; }
init='{"type":"system","subtype":"init","session_id":"sess-123","tools":["Bash"]}'
say() { echo '{"type":"assistant","message":{"role":"assistant","content":[{"type":"text","text":"'$1'"}]}}'; }
case "$FAKE_CLAUDE_MODE" in
  steer)  # taken while a tool runs: the same Claude turn answers both
    p=$(user); life $p queued; life $p started; echo "$init"
    echo '{"type":"assistant","message":{"role":"assistant","content":[{"type":"tool_use","id":"tu-1","name":"Bash","input":{"command":"sleep 1"}}]}}'
    s=$(user); life $s queued
    echo '{"type":"user","message":{"role":"user","content":[{"type":"tool_result","tool_use_id":"tu-1","content":"slept"}]}}'
    life $s started; say "both"
    echo '{"type":"result","subtype":"success","result":"both"}'
    life $s completed; life $p completed
    cat > /dev/null; exit 0 ;;
  late)  # after the last model request: a Claude turn of its own right after the result, then turns as persist
    p=$(user); life $p queued; life $p started; echo "$init"; say "first"
    s=$(user); life $s queued
    echo '{"type":"result","subtype":"success","result":"first","num_turns":1,"modelUsage":{"m":{"inputTokens":10}}}'
    life $p completed; life $s started; echo "$init"; say "second"
    echo '{"type":"result","subtype":"success","result":"second","num_turns":1,"modelUsage":{"m":{"inputTokens":25}}}'
    life $s completed
    n=1
    while u=$(user) && [ -n "$u" ]; do
      n=$((n+1)); life $u queued; life $u started; echo "$init"; say "turn$n"
      echo '{"type":"result","subtype":"success","result":"turn'$n'"}'; life $u completed
    done
    exit 0 ;;
  woke)  # a background task ends while idle, and Claude runs a turn by itself; then turns as persist (2.1.346)
    p=$(user); life $p queued; life $p started; echo "$init"; say "started"
    echo '{"type":"result","subtype":"success","result":"started"}'; life $p completed
    sleep "${FAKE_WOKE_AFTER:-0.5}"  # 0: Claude's turn may begin before the worker has ended the prompt's
    echo '{"type":"system","subtype":"task_notification","task_id":"b1","status":"completed","summary":"Background command done"}'
    echo "$init"
    sleep "${FAKE_WOKE_HOLD:-0}"
    tool='{"type":"assistant","message":{"role":"assistant","content":[{"type":"tool_use","id":"tu-1","name":"Bash","input":{"command":"sleep 9"}}]}}'
    case "${FAKE_WOKE_DOES:-say}" in
      say) say "woken"
        echo '{"type":"result","subtype":"success","result":"woken","origin":{"kind":"task-notification"}}' ;;
      ask) echo '__PERMISSION_LINE__'
        read answer; echo "$answer" >> "$FAKE_CLAUDE_STDIN"; say "woken"
        echo '{"type":"result","subtype":"success","result":"woken","origin":{"kind":"task-notification"}}' ;;
      steer) echo "$tool"
        s=$(user); life $s queued
        echo '{"type":"user","message":{"role":"user","content":[{"type":"tool_result","tool_use_id":"tu-1","content":"slept"}]}}'
        life $s started; say "both"
        echo '{"type":"result","subtype":"success","result":"both","origin":{"kind":"task-notification"}}'
        life $s completed ;;
      stop) echo "$tool"
        while read line; do
          echo "$line" >> "$FAKE_CLAUDE_STDIN"
          case "$line" in *'"interrupt"'*) break ;; esac
        done
        echo '{"type":"result","subtype":"error_during_execution","is_error":true}' ;;
    esac
    n=1
    while u=$(user) && [ -n "$u" ]; do
      n=$((n+1)); life $u queued; life $u started; echo "$init"; say "turn$n"
      echo '{"type":"result","subtype":"success","result":"turn'$n'"}'; life $u completed
    done
    exit 0 ;;
  steer_stop)  # a plain interrupt keeps the queued message and runs it after the cancelled work
    p=$(user); life $p queued; life $p started; echo "$init"
    echo '{"type":"assistant","message":{"role":"assistant","content":[{"type":"tool_use","id":"tu-1","name":"Bash","input":{"command":"sleep 20"}}]}}'
    s=$(user); life $s queued
    while read line; do
      echo "$line" >> "$FAKE_CLAUDE_STDIN"
      case "$line" in *'"interrupt"'*) break ;; esac
    done
    echo '{"type":"result","subtype":"error_during_execution","is_error":true}'
    life $p cancelled; life $s started; echo "$init"
    sleep 1  # longer than the test's interrupt grace: the taken message gets its full time
    say "answered"
    echo '{"type":"result","subtype":"success","result":"answered"}'
    life $s completed
    cat > /dev/null; exit 0 ;;
esac
read userline
echo "$userline" >> "$FAKE_CLAUDE_STDIN"
echo '{"type":"system","subtype":"init","session_id":"sess-123","tools":["Bash","Read","mcp__aid__send_message"]}'
# Claude Code sends can_use_tool only to a permission prompt tool; without one it refuses by itself (2.1.310).
case " $* " in
  *" --permission-prompt-tool stdio "*) ;;
  *) case "$FAKE_CLAUDE_MODE" in ask*)
       echo '{"type":"result","subtype":"success","result":"Claude requested permissions to use Bash"}'
       exit 0 ;;
     esac ;;
esac
case "$FAKE_CLAUDE_MODE" in
  drip)
    echo '{"type":"assistant","message":{"role":"assistant","content":[{"type":"text","text":"part one"}]}}'
    sleep 2
    echo '{"type":"assistant","message":{"role":"assistant","content":[{"type":"text","text":"part two"}]}}'
    echo '{"type":"result","subtype":"success","result":"part one"}'
    ;;
  ask)
    read rcline
    echo "$rcline" >> "$FAKE_CLAUDE_STDIN"
    echo "${FAKE_ASK_LINE:-$permission_line}"
    if read -t 15 answer; then
      echo "$answer" >> "$FAKE_CLAUDE_STDIN"
    fi
    echo '{"type":"assistant","message":{"role":"assistant","content":[{"type":"text","text":"done"}]}}'
    echo '{"type":"result","subtype":"success","result":"done"}'
    ;;
  ask_timeout)
    read rcline
    echo "$rcline" >> "$FAKE_CLAUDE_STDIN"
    echo "${FAKE_ASK_LINE:-$permission_line}"
    if read -t 5 answer; then
      echo "$answer" >> "$FAKE_CLAUDE_STDIN"
    fi
    ;;
  ask_hang)
    # As claude 2.1.330 answers an interrupt during an ask: it withdraws the ask and ends the turn.
    echo "${FAKE_ASK_LINE:-$permission_line}"
    while read line; do
      echo "$line" >> "$FAKE_CLAUDE_STDIN"
      case "$line" in *'"interrupt"'*)
        echo '{"type":"control_cancel_request","request_id":"cr-1"}'
        echo '{"type":"result","subtype":"error_during_execution","is_error":true}'
        cat > /dev/null
        exit 0 ;;
      esac
    done
    ;;
  max_turns)
    echo '{"type":"result","subtype":"error_max_turns","is_error":true}'
    ;;
  deaf)
    echo '{"type":"assistant","message":{"role":"assistant","content":[{"type":"text","text":"working"}]}}'
    exec sleep 30
    ;;
  crash)
    echo 'boom: no credentials' >&2
    exit 3
    ;;
  rc)
    read rcline
    echo "$rcline" >> "$FAKE_CLAUDE_STDIN"
    id=$(echo "$rcline" | grep -o '"request_id": *"[^"]*"' | cut -d'"' -f4)
    echo '{"type":"control_response","response":{"subtype":"success","request_id":"'$id'","response":{"session_url":"https://claude.ai/code/session_x","connect_url":"https://claude.ai/code?environment="}}}'
    echo '{"type":"assistant","message":{"role":"assistant","content":[{"type":"text","text":"hi"}]}}'
    echo '{"type":"result","subtype":"success","result":"hi"}'
    ;;
  rc_fail)
    read rcline
    echo "$rcline" >> "$FAKE_CLAUDE_STDIN"
    id=$(echo "$rcline" | grep -o '"request_id": *"[^"]*"' | cut -d'"' -f4)
    echo '{"type":"control_response","response":{"subtype":"error","request_id":"'$id'","response":"/login"}}'
    echo '{"type":"assistant","message":{"role":"assistant","content":[{"type":"text","text":"hi"}]}}'
    echo '{"type":"result","subtype":"success","result":"hi"}'
    ;;
  stream)
    echo '{"type":"stream_event","event":{"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"hmm"}}}'
    echo '{"type":"stream_event","event":{"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":""}}}'
    echo '{"type":"assistant","message":{"role":"assistant","content":[{"type":"thinking","thinking":"hmm","signature":"s"}]}}'
    echo '{"type":"stream_event","event":{"type":"content_block_delta","index":1,"delta":{"type":"text_delta","text":"hi"}}}'
    echo '{"type":"stream_event","event":{"type":"content_block_delta","index":1,"delta":{"type":"text_delta","text":" there"}}}'
    echo '{"type":"assistant","message":{"role":"assistant","content":[{"type":"text","text":"hi there"}]}}'
    echo '{"type":"result","subtype":"success","result":"hi there"}'
    ;;
  tools)
    echo '{"type":"assistant","parent_tool_use_id":null,"message":{"role":"assistant","content":[{"type":"tool_use","id":"tu-9","name":"Read","input":{"file_path":"pyproject.toml"}}]}}'
    echo '{"type":"assistant","parent_tool_use_id":"tu-9","message":{"role":"assistant","content":[{"type":"tool_use","id":"tu-sub","name":"Bash","input":{"command":"ls"}}]}}'
    echo '{"type":"user","parent_tool_use_id":null,"tool_use_result":{"type":"text","file":{"filePath":"pyproject.toml"}},"message":{"role":"user","content":[{"type":"tool_result","tool_use_id":"tu-9","content":"name = aid"}]}}'
    echo '{"type":"assistant","message":{"role":"assistant","content":[{"type":"text","text":"aid"}]}}'
    echo '{"type":"result","subtype":"success","result":"aid"}'
    ;;
  linger)
    echo '{"type":"assistant","message":{"role":"assistant","content":[{"type":"text","text":"done"}]}}'
    echo '{"type":"result","subtype":"success","result":"done"}'
    cat > /dev/null
    ;;
  *)
    echo '{"type":"assistant","message":{"role":"assistant","content":[{"type":"text","text":"hi there"}]}}'
    echo '{"type":"result","subtype":"success","result":"hi there"}'
    ;;
esac
""".replace("__PERMISSION_LINE__", PERMISSION_LINE).replace("__MCP_SERVERS__", json.dumps(MCP_SERVERS)[1:-1])


def write_fake(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path, Path]:
    """A fake `claude`: logs argv and stdin, prints canned NDJSON with init and result."""
    fake = tmp_path / "claude"
    fake.write_text(FAKE_CLAUDE)
    fake.chmod(0o755)
    argv_log = tmp_path / "argv.log"
    stdin_log = tmp_path / "stdin.log"
    argv_log.write_text("")
    stdin_log.write_text("")
    monkeypatch.setenv("FAKE_CLAUDE_ARGV", str(argv_log))
    monkeypatch.setenv("FAKE_CLAUDE_STDIN", str(stdin_log))
    monkeypatch.delenv("FAKE_CLAUDE_MODE", raising=False)
    return fake, argv_log, stdin_log


def make_spec(tmp_path: Path, fake: Path, **kwargs: object) -> ClaudeSdkSpec:
    return ClaudeSdkSpec.model_validate({"cwd": str(tmp_path), "model": "opus", "command": [str(fake)], **kwargs})


async def test_prompt_round_trip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake, argv_log, stdin_log = write_fake(tmp_path, monkeypatch)
    state = anyio.Path(str(tmp_path / "state"))
    await state.mkdir()
    events: list[SessionEvent] = []

    async def emit(event: SessionEvent) -> None:
        events.append(event)

    async with open_sdk(make_spec(tmp_path, fake), state) as backend:
        assert backend.started().agent == "claude-sdk"
        assert backend.started().model == "opus"
        assert backend.started().agent_session is None
        assert backend.started().resumed is False
        output = await backend.prompt("hello", emit)
        assert backend.started().agent_session == FAKE_ID
    assert output.output == "hi there"
    assert output.stop_reason == "end_turn"
    assert [event.text for event in events if isinstance(event, TextDelta)] == ["hi there"]
    assert "hello" in stdin_log.read_text()
    assert "--resume" not in argv_log.read_text()
    assert "--include-partial-messages" in argv_log.read_text()
    # aid's own MCP server, for send_message and list_sessions, with its tools allowed.
    assert (
        f"--mcp-config {tmp_path / 'state' / MCP_CONFIG_FILE} --allowedTools {AID_TOOLS_RULE}" in argv_log.read_text()
    )
    assert BUILTIN_MCP_SERVER in json.loads((tmp_path / "state" / MCP_CONFIG_FILE).read_text())["mcpServers"]
    assert "--model opus" in argv_log.read_text()
    assert (tmp_path / "state" / SESSION_ID_FILE).read_text() == FAKE_ID


async def test_partial_messages_stream_text_and_thinking_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Deltas stream as they come; the finished block's line adds the text to the output without repeating it, and
    a thinking delta with no text (Haiku's display "updates") shows nothing."""
    fake, _, _ = write_fake(tmp_path, monkeypatch)
    monkeypatch.setenv("FAKE_CLAUDE_MODE", "stream")
    state = anyio.Path(str(tmp_path / "state"))
    await state.mkdir()
    events: list[SessionEvent] = []

    async def emit(event: SessionEvent) -> None:
        events.append(event)

    async with open_sdk(make_spec(tmp_path, fake), state) as backend:
        output = await backend.prompt("hello", emit)
    assert output.output == "hi there"
    assert [(type(e).__name__, e.text) for e in events if isinstance(e, TextDelta | ThoughtDelta)] == [
        ("ThoughtDelta", "hmm"),
        ("TextDelta", "hi"),
        ("TextDelta", " there"),
    ]


async def test_tool_calls_and_their_results_reach_the_session(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Claude Code's tool_use blocks and tool_result lines, as the transcript path turns them; a subagent's are its
    own conversation and stay out."""
    fake, _, _ = write_fake(tmp_path, monkeypatch)
    monkeypatch.setenv("FAKE_CLAUDE_MODE", "tools")
    state = anyio.Path(str(tmp_path / "state"))
    await state.mkdir()
    events: list[SessionEvent] = []

    async def emit(event: SessionEvent) -> None:
        events.append(event)

    async with open_sdk(make_spec(tmp_path, fake), state) as backend:
        output = await backend.prompt("hello", emit)
    calls = [e for e in events if isinstance(e, ToolCall)]
    assert output.output == "aid"
    assert [(c.tool_call_id, c.status) for c in calls] == [("tu-9", "in_progress"), ("tu-9", "completed")]
    assert (calls[0].title, calls[1].output) == ("Read", "name = aid")


async def test_resume_argv_on_second_open(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake, argv_log, _ = write_fake(tmp_path, monkeypatch)
    state = anyio.Path(str(tmp_path / "state"))
    await state.mkdir()

    async def emit(event: SessionEvent) -> None:
        return None

    async with open_sdk(make_spec(tmp_path, fake), state) as first:
        await first.prompt("hello", emit)
    async with open_sdk(make_spec(tmp_path, fake), state) as second:
        assert second.started().resumed is True
        assert second.started().agent_session == FAKE_ID
        await second.prompt("again", emit)
    first_argv, second_argv = argv_log.read_text().splitlines()
    assert "--resume" not in first_argv
    assert f"--resume {FAKE_ID}" in second_argv


async def test_a_fork_starts_from_its_parents_session_then_resumes_its_own(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake, argv_log, _ = write_fake(tmp_path, monkeypatch)
    state = anyio.Path(str(tmp_path / "state"))
    await state.mkdir()

    async def emit(event: SessionEvent) -> None:
        return None

    spec = make_spec(tmp_path, fake).model_copy(update={"fork_from": "parent-id"})
    async with open_sdk(spec, state) as first:
        await first.prompt("hello", emit)
    async with open_sdk(spec, state) as second:
        await second.prompt("again", emit)
    first_argv, second_argv = argv_log.read_text().splitlines()
    assert "--resume parent-id --fork-session" in first_argv
    assert f"--resume {FAKE_ID}" in second_argv
    assert "--fork-session" not in second_argv


async def test_allow_answer_completes_turn(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake, _, stdin_log = write_fake(tmp_path, monkeypatch)
    monkeypatch.setenv("FAKE_CLAUDE_MODE", "ask")
    state = anyio.Path(str(tmp_path / "state"))
    await state.mkdir()
    events: list[SessionEvent] = []

    async def emit(event: SessionEvent) -> None:
        events.append(event)

    async with open_sdk(make_spec(tmp_path, fake, permission=PermissionMode.ALLOW), state) as backend:
        output = await backend.prompt("run echo hi", emit)
    assert output.output == "done"
    assert output.stop_reason == "end_turn"
    [request] = [event for event in events if isinstance(event, PermissionRequest)]
    assert (request.tool_name, request.title) == ("Bash", "Run echo hi")
    assert request.input == {"command": "echo hi"}
    [decision] = [event for event in events if isinstance(event, PermissionDecision)]
    assert (decision.option_id, decision.by) == ("allow", PermissionDecider.POLICY)
    stdin = stdin_log.read_text()
    assert '"cr-1"' in stdin and '"allow"' in stdin


async def test_deny_answer_refuses_turn(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake, _, stdin_log = write_fake(tmp_path, monkeypatch)
    monkeypatch.setenv("FAKE_CLAUDE_MODE", "ask")
    state = anyio.Path(str(tmp_path / "state"))
    await state.mkdir()
    events: list[SessionEvent] = []

    async def emit(event: SessionEvent) -> None:
        events.append(event)

    async with open_sdk(make_spec(tmp_path, fake, permission=PermissionMode.DENY), state) as backend:
        output = await backend.prompt("run echo hi", emit)
    assert output.stop_reason == "end_turn"
    [decision] = [event for event in events if isinstance(event, PermissionDecision)]
    assert (decision.option_id, decision.by) == ("deny", PermissionDecider.POLICY)
    stdin = stdin_log.read_text()
    assert '"cr-1"' in stdin and '"deny"' in stdin


async def test_ask_timeout_refuses(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Nobody answers in ASK mode: the wait ends refused after `permission_timeout`."""
    fake, _, stdin_log = write_fake(tmp_path, monkeypatch)
    monkeypatch.setenv("FAKE_CLAUDE_MODE", "ask_timeout")
    state = anyio.Path(str(tmp_path / "state"))
    await state.mkdir()
    events: list[SessionEvent] = []

    async def emit(event: SessionEvent) -> None:
        events.append(event)

    spec = make_spec(tmp_path, fake, permission=PermissionMode.ASK, permission_timeout=1)
    async with open_sdk(spec, state) as backend:
        output = await backend.prompt("run echo hi", emit)
    assert output.output == ""
    [decision] = [event for event in events if isinstance(event, PermissionDecision)]
    assert (decision.option_id, decision.by) == ("deny", PermissionDecider.TIMEOUT)
    assert '"deny"' in stdin_log.read_text()


def control_answer(stdin_log: Path) -> JsonValue:
    """The answer aid wrote to the fake's one control request."""
    [line] = [line for line in stdin_log.read_text().splitlines() if '"control_response"' in line]
    return json.loads(line)["response"]["response"]


async def ask_questions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    answer: AnswerPermission | None,
    line: str = QUESTION_LINE,
    *,
    spec: dict[str, object],
) -> tuple[list[SessionEvent], JsonValue]:
    """One turn in which Claude asks `line`, answered with `answer` once it waits; the events and aid's reply."""
    fake, _, stdin_log = write_fake(tmp_path, monkeypatch)
    monkeypatch.setenv("FAKE_CLAUDE_MODE", "ask")
    monkeypatch.setenv("FAKE_ASK_LINE", line)
    state = anyio.Path(str(tmp_path / "state"))
    await state.mkdir()
    events: list[SessionEvent] = []
    asked = anyio.Event()

    async def emit(event: SessionEvent) -> None:
        events.append(event)
        if isinstance(event, PermissionRequest):
            asked.set()

    async def answering(backend: ClaudeSdkBackend, answer: AnswerPermission) -> None:
        await asked.wait()
        [request] = [event for event in events if isinstance(event, PermissionRequest)]
        while True:  # The wait opens just after the request is emitted.
            if backend.answer_permission(answer.model_copy(update={"request_id": request.request_id})):
                return
            await anyio.sleep(0.01)

    with anyio.fail_after(15):
        async with open_sdk(make_spec(tmp_path, fake, **spec), state) as backend, anyio.create_task_group() as tg:
            if answer is not None:
                tg.start_soon(answering, backend, answer)
            await backend.prompt("ask me", emit)
    return events, control_answer(stdin_log)


async def test_a_person_answers_claudes_questions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """AskUserQuestion is a form: the answers go back as `updatedInput.answers`, a multi-select's picks and words
    joined, beside the input Claude sent, fields aid does not model included."""
    answers = {
        "Which colour?": QuestionAnswer(picks=["Blue"]),
        "Which pets?": QuestionAnswer(picks=["Cat", "Dog"], text="and a fish"),
    }
    answer = AnswerPermission(session="s", request_id="", option_id=None, answers=answers)
    events, reply = await ask_questions(tmp_path, monkeypatch, answer, spec={"permission": PermissionMode.ASK})
    [request] = [event for event in events if isinstance(event, PermissionRequest)]
    assert request.options == []
    assert [(q.header, q.multi_select, [o.label for o in q.options]) for q in request.questions or []] == [
        ("Colour", False, ["Red", "Blue"]),
        ("Pets", True, ["Cat", "Dog"]),
    ]
    [decision] = [event for event in events if isinstance(event, PermissionDecision)]
    assert (decision.by, decision.answers) == (PermissionDecider.PERSON, answers)
    assert reply == {
        "behavior": "allow",
        "updatedInput": {**QUESTIONS, "answers": {"Which colour?": "Blue", "Which pets?": "Cat, Dog, and a fish"}},
    }


PLAN: Final = "**Plan**: touch five.txt"
PLAN_LINE: Final = json.dumps(
    {
        "type": "control_request",
        "request_id": "cr-1",
        "request": {
            "subtype": "can_use_tool",
            "tool_name": "ExitPlanMode",
            "input": {"plan": PLAN, "planFilePath": "/home/x/.claude/plans/p.md"},
            "tool_use_id": "tu-1",
        },
    }
)
"""ExitPlanMode as Claude Code 2.1.346 asks it in plan mode; `planFilePath` stands for fields aid does not model."""


@pytest.mark.parametrize(
    ("answer", "reply"),
    [
        (AnswerPermission(session="s", request_id="", option_id="allow"), {"behavior": "allow"}),
        (
            AnswerPermission(session="s", request_id="", option_id="deny", text="split step one"),
            {
                "behavior": "deny",
                "message": "The person did not approve the plan. Keep planning. They said: split step one",
            },
        ),
    ],
    ids=["approve", "refuse"],
)
async def test_a_plan_waits_for_a_person_whatever_the_session_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, answer: AnswerPermission, reply: JsonValue
) -> None:
    """#87: a plan session starts each turn in plan mode; Claude's plan is a card a person answers, even in a session
    that allows everything."""
    events, got = await ask_questions(
        tmp_path, monkeypatch, answer, PLAN_LINE, spec={"permission": PermissionMode.ALLOW, "plan": True}
    )
    [request] = [event for event in events if isinstance(event, PermissionRequest)]
    assert (request.tool_name, request.plan, request.mode) == ("ExitPlanMode", PLAN, "ask")
    assert [o.name for o in request.options] == ["Approve plan", "Keep planning"]
    assert got == reply
    sent = [json.loads(line) for line in (tmp_path / "stdin.log").read_text().splitlines() if line.startswith("{")]
    kinds = [line.get("request", {}).get("subtype", line["type"]) for line in sent]
    assert kinds.index("set_permission_mode") < kinds.index("user")
    assert [line["request"]["mode"] for line in sent if "set_permission_mode" in json.dumps(line)] == ["plan"]


@pytest.mark.parametrize(
    ("spec", "answer", "by", "message"),
    [
        ({"permission": PermissionMode.ALLOW}, None, PermissionDecider.POLICY, "No one is watching to answer"),
        ({"permission": PermissionMode.DENY}, None, PermissionDecider.POLICY, "This session declines questions"),
        (
            {"permission": PermissionMode.ASK, "permission_timeout": 1},
            None,
            PermissionDecider.TIMEOUT,
            "Nobody answered in time",
        ),
        (
            {"permission": PermissionMode.ASK},
            AnswerPermission(session="s", request_id="", option_id=None),
            PermissionDecider.PERSON,
            "The person declined to answer",
        ),
    ],
)
async def test_unanswered_questions_tell_claude_why(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    spec: dict[str, object],
    answer: AnswerPermission | None,
    by: PermissionDecider,
    message: str,
) -> None:
    """A policy cannot answer a question: Claude reads a deny saying why, and goes on with its own judgment."""
    events, reply = await ask_questions(tmp_path, monkeypatch, answer, spec=spec)
    [decision] = [event for event in events if isinstance(event, PermissionDecision)]
    assert (decision.by, decision.option_id, decision.answers) == (by, None, None)
    assert reply == {"behavior": "deny", "message": f"{message}; proceed with your best judgment."}


async def test_questions_shaped_otherwise_ask_as_any_tool(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    line = QUESTION_LINE.replace(json.dumps(QUESTIONS), json.dumps({"questions": "which?"}))
    events, reply = await ask_questions(tmp_path, monkeypatch, None, line, spec={"permission": PermissionMode.ALLOW})
    [request] = [event for event in events if isinstance(event, PermissionRequest)]
    assert (request.questions, request.options) == (None, claude_sdk.SDK_OPTIONS)
    assert reply == {"behavior": "allow"}


async def test_a_form_takes_only_answers_that_fit_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The worker rechecks what the daemon checked: a wrong answer leaves the question waiting."""
    wrong = [
        {"Which colour?": QuestionAnswer(picks=["Green"])},
        {"Which colour?": QuestionAnswer(picks=["Red", "Blue"])},
        {"Which size?": QuestionAnswer(text="big")},
        {},
    ]
    right = {"Which colour?": QuestionAnswer(text="green, really")}
    refused: list[bool] = []

    async def answer_wrong_first(backend: ClaudeSdkBackend, request_id: str) -> None:
        for answers in wrong:
            given = AnswerPermission(session="s", request_id=request_id, option_id=None, answers=answers)
            refused.append(not backend.answer_permission(given))
        given = AnswerPermission(session="s", request_id=request_id, option_id="allow", answers=right)
        refused.append(not backend.answer_permission(given))
        given = AnswerPermission(session="s", request_id=request_id, option_id=None, answers=right)
        assert backend.answer_permission(given)

    fake, _, stdin_log = write_fake(tmp_path, monkeypatch)
    monkeypatch.setenv("FAKE_CLAUDE_MODE", "ask")
    monkeypatch.setenv("FAKE_ASK_LINE", QUESTION_LINE)
    state = anyio.Path(str(tmp_path / "state"))
    await state.mkdir()
    with anyio.fail_after(15):
        spec = make_spec(tmp_path, fake, permission=PermissionMode.ASK)
        async with open_sdk(spec, state) as backend, anyio.create_task_group() as tg:

            async def emit(event: SessionEvent) -> None:
                if isinstance(event, PermissionRequest):
                    tg.start_soon(answer_wrong_first, backend, event.request_id)

            await backend.prompt("ask me", emit)
    assert refused == [True] * 5
    assert control_answer(stdin_log) == {
        "behavior": "allow",
        "updatedInput": {**QUESTIONS, "answers": {"Which colour?": "green, really"}},
    }


def applied(stdin_log: Path) -> list[JsonValue]:
    """The permission rules of each `apply_flag_settings` the fake read, in order."""
    lines = [json.loads(line) for line in stdin_log.read_text().splitlines() if '"apply_flag_settings"' in line]
    return [line["request"]["settings"]["permissions"] for line in lines]


def nothing_emitted() -> Callable[[SessionEvent], Awaitable[None]]:
    async def emit(event: SessionEvent) -> None:
        return None

    return emit


async def test_tool_modes_become_claudes_own_rules(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """deny goes to Claude Code as a flag, hiding the tool; allow and ask as live settings before the first turn. A
    deny change restarts the running process for the next prompt, resumed, and applies the rules again."""
    fake, argv_log, stdin_log = write_fake(tmp_path, monkeypatch)
    monkeypatch.setenv("FAKE_CLAUDE_MODE", "persist")
    state = anyio.Path(str(tmp_path / "state"))
    await state.mkdir()
    emit = nothing_emitted()

    modes = {"Edit": PermissionMode.ALLOW, "WebFetch": PermissionMode.DENY, "Read": PermissionMode.ASK}
    async with open_sdk(make_spec(tmp_path, fake, tool_permissions=modes), state) as backend:
        assert backend.session_tools() == []
        await backend.prompt("hello", emit)
        tools = backend.session_tools()
        backend.set_permissions(PermissionMode.ASK, {"Read": None, "WebFetch": PermissionMode.ALLOW})
        await backend.prompt("again", emit)
    first, second = argv_log.read_text().splitlines()
    assert f"--allowedTools {AID_TOOLS_RULE} --disallowedTools WebFetch --verbose" in first
    assert "--settings" not in first
    assert f"--allowedTools {AID_TOOLS_RULE} --verbose" in second
    assert "--disallowedTools" not in second
    assert f"--resume {FAKE_ID}" in second
    assert applied(stdin_log) == [{"allow": ["Edit"], "ask": ["Read"]}, {"allow": ["Edit", "WebFetch"], "ask": []}]
    # Each apply precedes its turn's user line.
    lines = [json.loads(line) for line in stdin_log.read_text().splitlines() if line.startswith("{")]
    kinds = [line.get("request", {}).get("subtype", line["type"]) for line in lines]
    assert [k for k in kinds if k != "remote_control"] == ["apply_flag_settings", "user"] * 2
    assert [(t.name, t.group) for t in tools] == [
        ("Bash", "claude"),
        ("Read", "claude"),
        ("mcp__aid__send_message", "aid"),
    ]


async def test_an_allow_or_ask_change_applies_without_a_restart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """aid#85: Claude keeps running, so its background tasks live on. A session without rules sends none."""
    fake, argv_log, stdin_log = write_fake(tmp_path, monkeypatch)
    monkeypatch.setenv("FAKE_CLAUDE_MODE", "persist")
    state = anyio.Path(str(tmp_path / "state"))
    await state.mkdir()
    emit = nothing_emitted()
    async with open_sdk(make_spec(tmp_path, fake), state) as backend:
        await backend.prompt("one", emit)
        assert applied(stdin_log) == []
        backend.set_permissions(None, {"Bash": PermissionMode.ASK, "Edit": PermissionMode.ALLOW})
        await backend.prompt("two", emit)
        await backend.prompt("three", emit)
        backend.set_permissions(None, {"Bash": None})
        await backend.prompt("four", emit)
    assert len(argv_log.read_text().splitlines()) == 1
    assert applied(stdin_log) == [{"allow": ["Edit"], "ask": ["Bash"]}, {"allow": ["Edit"], "ask": []}]


async def test_a_new_model_applies_without_a_restart(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """#85: `set_model` on the running process before the next turn's user line; a new process starts on the
    spec's model, so it needs none."""
    fake, argv_log, stdin_log = write_fake(tmp_path, monkeypatch)
    monkeypatch.setenv("FAKE_CLAUDE_MODE", "persist")
    state = anyio.Path(str(tmp_path / "state"))
    await state.mkdir()
    emit = nothing_emitted()
    async with open_sdk(make_spec(tmp_path, fake), state) as backend:
        await backend.prompt("one", emit)
        backend.set_model("haiku")
        await backend.prompt("two", emit)
        await backend.prompt("three", emit)
    assert len(argv_log.read_text().splitlines()) == 1
    assert "--model opus" in argv_log.read_text()
    lines = [json.loads(line) for line in stdin_log.read_text().splitlines() if line.startswith("{")]
    kinds = [line.get("request", {}).get("subtype", line["type"]) for line in lines]
    assert [k for k in kinds if k != "remote_control"] == ["user", "set_model", "user", "user"]
    assert [line["request"]["model"] for line in lines if "set_model" in json.dumps(line)] == ["haiku"]


async def test_a_rewind_resumes_at_the_turns_last_assistant_message(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#86: each turn's Output names its last assistant message; a rewind ends the process, and the next one resumes
    the same session there, once: after its `system init`, a new process resumes at the session's end."""
    fake, argv_log, _ = write_fake(tmp_path, monkeypatch)
    monkeypatch.setenv("FAKE_CLAUDE_MODE", "persist")
    state = anyio.Path(str(tmp_path / "state"))
    await state.mkdir()
    emit = nothing_emitted()
    async with open_sdk(make_spec(tmp_path, fake), state) as backend:
        first = await backend.prompt("one", emit)
        await backend.prompt("two", emit)
        assert first.anchor == "a-1"
        await backend.rewind("a-1")
        assert (await (state / RESUME_AT_FILE).read_text()) == "a-1"
        await backend.prompt("again", emit)
        assert not await (state / RESUME_AT_FILE).exists()
        backend.set_permissions(None, {"WebFetch": PermissionMode.DENY})  # a new process
        await backend.prompt("later", emit)
    runs = argv_log.read_text().splitlines()
    assert len(runs) == 3
    assert "--resume" not in runs[0]
    assert f"--resume {FAKE_ID} --resume-session-at a-1" in runs[1]
    assert f"--resume {FAKE_ID}" in runs[2] and "--resume-session-at" not in runs[2]


async def test_refused_rules_fail_the_turn_before_it_starts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An ask rule Claude did not take would let the tool run unasked: the prompt fails, unsent."""
    fake, _, stdin_log = write_fake(tmp_path, monkeypatch)
    monkeypatch.setenv("FAKE_CLAUDE_MODE", "persist")
    monkeypatch.setenv("FAKE_APPLY", "error")
    state = anyio.Path(str(tmp_path / "state"))
    await state.mkdir()
    spec = make_spec(tmp_path, fake, tool_permissions={"Bash": PermissionMode.ASK})
    async with open_sdk(spec, state) as backend:
        with pytest.raises(AidError) as refused:
            await backend.prompt("run it", nothing_emitted())
    assert refused.value.code == "sdk_failed"
    assert '"type": "user"' not in stdin_log.read_text()


async def test_a_tool_set_to_ask_waits_whatever_the_session_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake, _, _ = write_fake(tmp_path, monkeypatch)
    monkeypatch.setenv("FAKE_CLAUDE_MODE", "ask_timeout")
    state = anyio.Path(str(tmp_path / "state"))
    await state.mkdir()
    events: list[SessionEvent] = []

    async def emit(event: SessionEvent) -> None:
        events.append(event)

    spec = make_spec(
        tmp_path,
        fake,
        permission=PermissionMode.ALLOW,
        tool_permissions={"Bash": PermissionMode.ASK},
        permission_timeout=1,
    )
    async with open_sdk(spec, state) as backend:
        await backend.prompt("run echo hi", emit)
    [decision] = [event for event in events if isinstance(event, PermissionDecision)]
    assert decision.by is PermissionDecider.TIMEOUT


async def cancel_when(
    backend: ClaudeSdkBackend, prompt: str, emit: Callable[[SessionEvent], Awaitable[None]], ready: anyio.Event
) -> Output:
    """Run a prompt and cancel it once `ready` is set."""
    outputs: list[Output] = []

    async def run() -> None:
        outputs.append(await backend.prompt(prompt, emit))

    async with anyio.create_task_group() as tg:
        tg.start_soon(run)
        await ready.wait()
        await backend.cancel()
    return outputs[0]


@pytest.mark.parametrize("line", [PERMISSION_LINE, QUESTION_LINE], ids=["tool", "questions"])
async def test_cancelled_ask_interrupts_the_turn(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, line: str) -> None:
    """`cancel` during an ASK wait interrupts: Claude withdraws the ask, so aid answers nothing, and the turn ends
    cancelled on its `result`."""
    fake, _, stdin_log = write_fake(tmp_path, monkeypatch)
    monkeypatch.setenv("FAKE_ASK_LINE", line)
    monkeypatch.setenv("FAKE_CLAUDE_MODE", "ask_hang")
    state = anyio.Path(str(tmp_path / "state"))
    await state.mkdir()
    events: list[SessionEvent] = []
    asked = anyio.Event()

    async def emit(event: SessionEvent) -> None:
        events.append(event)
        if isinstance(event, PermissionRequest):
            asked.set()

    with anyio.fail_after(15):
        async with open_sdk(make_spec(tmp_path, fake, permission=PermissionMode.ASK), state) as backend:
            output = await cancel_when(backend, "run echo hi", emit, asked)
    assert output.stop_reason == "cancelled"
    assert [decision.by for decision in events if isinstance(decision, PermissionDecision)] == [
        PermissionDecider.CANCEL
    ]
    stdin = stdin_log.read_text()
    assert '"interrupt"' in stdin
    assert "behavior" not in stdin


async def test_an_unanswered_interrupt_kills_after_its_grace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A process that never ends its turn after an interrupt is killed; the next prompt resumes in a new one."""
    fake, argv_log, _ = write_fake(tmp_path, monkeypatch)
    monkeypatch.setenv("FAKE_CLAUDE_MODE", "deaf")
    monkeypatch.setattr(claude_sdk, "INTERRUPT_GRACE", 0.5)
    state = anyio.Path(str(tmp_path / "state"))
    await state.mkdir()
    working = anyio.Event()

    async def emit(event: SessionEvent) -> None:
        if isinstance(event, TextDelta):
            working.set()

    with anyio.fail_after(15):
        async with open_sdk(make_spec(tmp_path, fake), state) as backend:
            output = await cancel_when(backend, "hello", emit, working)
            monkeypatch.setenv("FAKE_CLAUDE_MODE", "persist")
            again = await backend.prompt("again", emit)
    assert (output.output, output.stop_reason) == ("working", "cancelled")
    assert again.output == "turn 1"
    assert len(argv_log.read_text().splitlines()) == 2


async def steer_when(
    backend: ClaudeSdkBackend, prompt: str, text: str, ready: anyio.Event, events: list[SessionEvent] | None = None
) -> tuple[Output, bool]:
    """Run a prompt, steer `text` into it once `ready` is set: the prompt's output and whether the steer was taken."""
    outputs: list[Output] = []
    taken: list[bool] = []

    async def emit(event: SessionEvent) -> None:
        if events is not None:
            events.append(event)
        if isinstance(event, ToolCall | TextDelta):
            ready.set()

    async def run() -> None:
        outputs.append(await backend.prompt(prompt, emit))

    async with anyio.create_task_group() as tg:
        tg.start_soon(run)
        await ready.wait()
        taken.append(await backend.steer(text))
    return outputs[0], taken[0]


async def test_a_steer_joins_the_running_turn(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A message steered while a tool runs goes in stamped with a uuid; the turn ends once both are completed."""
    fake, _, stdin_log = write_fake(tmp_path, monkeypatch)
    monkeypatch.setenv("FAKE_CLAUDE_MODE", "steer")
    state = anyio.Path(str(tmp_path / "state"))
    await state.mkdir()
    with anyio.fail_after(15):
        async with open_sdk(make_spec(tmp_path, fake), state) as backend:
            output, taken = await steer_when(backend, "run sleep", "also this", anyio.Event())
    assert taken
    assert (output.output, output.stop_reason) == ("both", "end_turn")
    [steered] = [json.loads(line) for line in stdin_log.read_text().splitlines() if "also this" in line]
    assert steered["uuid"]


async def test_a_late_steer_is_read_as_part_of_its_turn(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A message that missed the last model request runs as a Claude turn of its own after the `result`: this
    prompt reads it to its end, so the next prompt's output is its own."""
    fake, _, _ = write_fake(tmp_path, monkeypatch)
    monkeypatch.setenv("FAKE_CLAUDE_MODE", "late")
    state = anyio.Path(str(tmp_path / "state"))
    await state.mkdir()

    async def emit(event: SessionEvent) -> None:
        pass

    events: list[SessionEvent] = []
    with anyio.fail_after(15):
        async with open_sdk(make_spec(tmp_path, fake), state) as backend:
            output, taken = await steer_when(backend, "hello", "one more", anyio.Event(), events)
            after = await backend.prompt("again", emit)
    assert taken
    assert (output.output, output.stop_reason) == ("firstsecond", "end_turn")
    assert after.output == "turn2"
    # One Usage for the turn, covering both of its results.
    (usage,) = [event for event in events if isinstance(event, Usage)]
    assert (usage.input_tokens, usage.requests, usage.models) == (25, 2, ["m"])


async def test_a_turn_claude_starts_by_itself_is_a_turn_of_its_own(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Claude runs a turn when a background task ends while the session is idle (aid#81, 2.1.346): the reader
    asks the worker to open it, reads it to its `result`, and the next prompt's output is its own."""
    fake, _, _ = write_fake(tmp_path, monkeypatch)
    monkeypatch.setenv("FAKE_CLAUDE_MODE", "woke")
    state = anyio.Path(str(tmp_path / "state"))
    await state.mkdir()
    own: list[tuple[str | None, Output, list[SessionEvent]]] = []
    prompted: list[Output] = []
    read_own = anyio.Event()

    async def ignore(event: SessionEvent) -> None:
        pass

    with anyio.fail_after(15):
        async with anyio.create_task_group() as tg, open_sdk(make_spec(tmp_path, fake), state) as backend:

            async def woke(woke_by: str | None, claim: Callable[[], bool], read: TurnReader) -> None:
                async def run() -> None:
                    events: list[SessionEvent] = []

                    async def emit(event: SessionEvent) -> None:
                        events.append(event)

                    own.append((woke_by, await read(emit), events))
                    read_own.set()

                assert claim()
                tg.start_soon(run)

            backend.woke = woke
            prompted.append(await backend.prompt("one", ignore))
            await read_own.wait()
            prompted.append(await backend.prompt("two", ignore))
    assert prompted == [
        Output(output="started", stop_reason="end_turn"),
        Output(output="turn2", stop_reason="end_turn"),
    ]
    assert own == [
        ("Background command done", Output(output="woken", stop_reason="end_turn"), [TextDelta(text="woken")])
    ]


async def test_a_prompt_takes_a_turn_the_worker_has_not_opened(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Claude woke while the worker was busy: a prompt that comes first reads Claude's turn, as Claude joins its
    message to the running turn (2.1.346), and the worker's claim then fails."""
    fake, _, _ = write_fake(tmp_path, monkeypatch)
    monkeypatch.setenv("FAKE_CLAUDE_MODE", "woke")
    state = anyio.Path(str(tmp_path / "state"))
    await state.mkdir()
    claims: list[Callable[[], bool]] = []
    asked = anyio.Event()

    async def ignore(event: SessionEvent) -> None:
        pass

    async def busy(woke_by: str | None, claim: Callable[[], bool], read: TurnReader) -> None:
        claims.append(claim)
        asked.set()

    with anyio.fail_after(15):
        async with open_sdk(make_spec(tmp_path, fake), state) as backend:
            backend.woke = busy
            await backend.prompt("one", ignore)
            await asked.wait()
            second = await backend.prompt("two", ignore)
    assert second == Output(output="wokenturn2", stop_reason="end_turn")
    assert [claim() for claim in claims] == [False]


async def test_stop_runs_a_taken_steer_after_the_cancelled_work(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A plain interrupt keeps the queued message, as Claude does (2.1.346): the turn reads its answer past the
    interrupt's grace, and ends cancelled."""
    fake, _, stdin_log = write_fake(tmp_path, monkeypatch)
    monkeypatch.setenv("FAKE_CLAUDE_MODE", "steer_stop")
    monkeypatch.setattr(claude_sdk, "INTERRUPT_GRACE", 0.5)
    state = anyio.Path(str(tmp_path / "state"))
    await state.mkdir()
    ready = anyio.Event()
    outputs: list[Output] = []

    async def emit(event: SessionEvent) -> None:
        if isinstance(event, ToolCall):
            ready.set()

    async def run() -> None:
        outputs.append(await backend.prompt("run sleep", emit))

    with anyio.fail_after(15):
        async with open_sdk(make_spec(tmp_path, fake), state) as backend, anyio.create_task_group() as tg:
            tg.start_soon(run)
            await ready.wait()
            assert await backend.steer("stop and do this")
            await backend.cancel()
            assert not await backend.steer("refused while interrupting")
    assert (outputs[0].output, outputs[0].stop_reason) == ("answered", "cancelled")
    stdin = stdin_log.read_text()
    assert '"interrupt"' in stdin
    assert "cancel_queued" not in stdin
    assert "refused while interrupting" not in stdin


async def test_no_steer_without_lifecycle_reports(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A Claude Code that reports no `command_lifecycle` could not show a late message's turn: nothing is sent."""
    fake, _, stdin_log = write_fake(tmp_path, monkeypatch)
    monkeypatch.setenv("FAKE_CLAUDE_MODE", "drip")
    state = anyio.Path(str(tmp_path / "state"))
    await state.mkdir()
    with anyio.fail_after(15):
        async with open_sdk(make_spec(tmp_path, fake), state) as backend:
            output, taken = await steer_when(backend, "hello", "not sent", anyio.Event())
    assert not taken
    assert output.stop_reason == "end_turn"
    assert "not sent" not in stdin_log.read_text()


async def test_mcp_status_names_each_server_and_never_its_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """#88: `mcp_status` on the running process; with none running nothing starts to ask."""
    fake, argv_log, _ = write_fake(tmp_path, monkeypatch)
    monkeypatch.setenv("FAKE_CLAUDE_MODE", "persist")
    state = anyio.Path(str(tmp_path / "state"))
    await state.mkdir()
    with anyio.fail_after(15):
        async with open_sdk(make_spec(tmp_path, fake), state) as backend:
            assert await backend.mcp_status() == McpServers(running=False)
            assert argv_log.read_text() == ""
            await backend.prompt("one", nothing_emitted())
            report = await backend.mcp_status()
    assert report == McpServers(
        running=True,
        servers=[
            McpServerState(name="fake", status="connected", tools=["ping"]),
            McpServerState(name="broken", status="failed", error="Connection closed"),
        ],
    )
    assert "SECRET" not in report.model_dump_json()


@pytest.mark.parametrize("answer", ["success", "error"])
async def test_a_reconnect_asks_claude_and_passes_on_its_refusal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, answer: str
) -> None:
    fake, _, stdin_log = write_fake(tmp_path, monkeypatch)
    monkeypatch.setenv("FAKE_CLAUDE_MODE", "persist")
    monkeypatch.setenv("FAKE_APPLY", answer)
    state = anyio.Path(str(tmp_path / "state"))
    await state.mkdir()
    with anyio.fail_after(15):
        async with open_sdk(make_spec(tmp_path, fake), state) as backend:
            with pytest.raises(AidError) as stopped:
                await backend.mcp_reconnect("broken")
            assert stopped.value.code == "not_running"
            await backend.prompt("one", nothing_emitted())
            if answer == "success":
                await backend.mcp_reconnect("broken")
            else:
                with pytest.raises(AidError) as refused:
                    await backend.mcp_reconnect("broken")
                assert refused.value.code == "mcp_failed"
                assert "Connection closed" in refused.value.message
    sent = [json.loads(line) for line in stdin_log.read_text().splitlines() if '"mcp_reconnect"' in line]
    assert [line["request"]["serverName"] for line in sent] == ["broken"]


async def test_one_process_serves_every_turn(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Turns reuse the running process; closing the session closes its stdin, and Claude exits on that."""
    fake, argv_log, stdin_log = write_fake(tmp_path, monkeypatch)
    monkeypatch.setenv("FAKE_CLAUDE_MODE", "persist")
    state = anyio.Path(str(tmp_path / "state"))
    await state.mkdir()
    events: list[SessionEvent] = []

    async def emit(event: SessionEvent) -> None:
        events.append(event)

    with anyio.fail_after(15):
        async with open_sdk(make_spec(tmp_path, fake), state) as backend:
            first = await backend.prompt("one", emit)
            second = await backend.prompt("two", emit)
            assert "exited on eof" not in stdin_log.read_text()
    assert (first.output, second.output) == ("turn 1", "turn 2")
    assert len(argv_log.read_text().splitlines()) == 1
    stdin = stdin_log.read_text()
    # Remote Control is enabled once per process, not per turn.
    assert stdin.count('"remote_control"') == 1
    assert stdin.rstrip().endswith("exited on eof")


async def usages(state: anyio.Path, spec: ClaudeSdkSpec, prompts: int) -> list[Usage]:
    events: list[SessionEvent] = []

    async def emit(event: SessionEvent) -> None:
        events.append(event)

    with anyio.fail_after(15):
        async with open_sdk(spec, state) as backend:
            for _ in range(prompts):
                await backend.prompt("go", emit)
    return [event for event in events if isinstance(event, Usage)]


async def test_each_turn_records_what_it_spent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A `result`'s totals cover the whole agent session, so a turn's Usage is what they grew by: across a worker
    restart too, from the totals kept in the state dir. Context is the last request's; tokens unknown without a
    baseline, never the session's whole total."""
    fake, _, _ = write_fake(tmp_path, monkeypatch)
    monkeypatch.setenv("FAKE_CLAUDE_MODE", "usage")
    state = anyio.Path(str(tmp_path / "state"))
    await state.mkdir()
    spec = make_spec(tmp_path, fake)
    one_turn = {
        "input_tokens": 10,
        "output_tokens": 50,
        "cache_read_tokens": 2000,
        "cache_write_tokens": 100,
        "thought_tokens": 30,
        "requests": 2,
        "models": ["claude-haiku-4-5"],
        "context_used": 1128,
        "context_size": 200000,
    }

    first = await usages(state, spec, 2)
    monkeypatch.setenv("FAKE_SPENT", "2")
    restarted = await usages(state, spec, 1)
    for usage in [*first, *restarted]:
        assert usage.model_dump(include=set(one_turn)) == one_turn
        assert usage.cost is not None and usage.cost.currency == "USD"
        assert usage.cost.amount == pytest.approx(0.01)
    assert len(first) == 2 and len(restarted) == 1

    await (state / USAGE_FILE).unlink()
    monkeypatch.setenv("FAKE_SPENT", "5")
    (unknown,) = await usages(state, spec, 1)
    assert (unknown.input_tokens, unknown.output_tokens, unknown.cost) == (None, None, None)
    assert (unknown.models, unknown.requests, unknown.context_used) == (["claude-haiku-4-5"], 2, 1128)


async def test_a_result_without_totals_counts_in_the_next(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake, _, _ = write_fake(tmp_path, monkeypatch)
    monkeypatch.setenv("FAKE_CLAUDE_MODE", "usage")
    monkeypatch.setenv("FAKE_BARE", "2")
    state = anyio.Path(str(tmp_path / "state"))
    await state.mkdir()
    first, third = await usages(state, make_spec(tmp_path, fake), 3)
    assert (first.input_tokens, third.input_tokens) == (10, 20)
    assert third.cost is not None and third.cost.amount == pytest.approx(0.02)


def test_totals_that_shrink_are_another_sessions() -> None:
    before = {"m": ModelTotals(input_tokens=10, cost=0.5)}
    assert spent(before, {"m": ModelTotals(input_tokens=4, cost=0.6)}) is None
    grown = spent(before, {"m": ModelTotals(input_tokens=12, cost=0.5), "sub": ModelTotals(output_tokens=3)})
    assert grown is not None
    assert {name: each.model_dump(exclude_defaults=True) for name, each in grown.items()} == {
        "m": {"input_tokens": 2},
        "sub": {"output_tokens": 3},
    }


async def test_a_dead_process_is_resumed_by_the_next_turn(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The default fake exits after its turn, as a crashed Claude would: the next prompt starts one with --resume."""
    fake, argv_log, _ = write_fake(tmp_path, monkeypatch)
    state = anyio.Path(str(tmp_path / "state"))
    await state.mkdir()

    async def emit(event: SessionEvent) -> None:
        return None

    async with open_sdk(make_spec(tmp_path, fake), state) as backend:
        await backend.prompt("hello", emit)
        await backend.prompt("again", emit)
    first, second = argv_log.read_text().splitlines()
    assert "--resume" not in first
    assert f"--resume {FAKE_ID}" in second


async def test_an_exit_before_the_result_fails_with_stderr(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake, _, _ = write_fake(tmp_path, monkeypatch)
    monkeypatch.setenv("FAKE_CLAUDE_MODE", "crash")
    state = anyio.Path(str(tmp_path / "state"))
    await state.mkdir()

    async def emit(event: SessionEvent) -> None:
        return None

    async with open_sdk(make_spec(tmp_path, fake), state) as backend:
        with pytest.raises(AidError) as caught:
            await backend.prompt("hello", emit)
    assert caught.value.code == "sdk_failed"
    assert "claude exited with 3: boom: no credentials" in caught.value.message


async def test_deltas_arrive_before_process_exit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The drip fake sleeps between lines: the first delta lands while the turn still runs."""
    fake, _, _ = write_fake(tmp_path, monkeypatch)
    monkeypatch.setenv("FAKE_CLAUDE_MODE", "drip")
    state = anyio.Path(str(tmp_path / "state"))
    await state.mkdir()
    seen: list[str] = []
    first = anyio.Event()

    async def emit(event: SessionEvent) -> None:
        if isinstance(event, TextDelta):
            seen.append(event.text)
            first.set()

    async with open_sdk(make_spec(tmp_path, fake), state) as backend:
        outputs: list[Output] = []

        async def run() -> None:
            outputs.append(await backend.prompt("hello", emit))

        async with anyio.create_task_group() as tg:
            tg.start_soon(run)
            with anyio.fail_after(10):
                await first.wait()
            await anyio.sleep(0.2)
            assert outputs == []
        assert seen == ["part one", "part two"]
        assert outputs[0].output == "part onepart two"
        assert outputs[0].stop_reason == "end_turn"


async def test_result_ends_the_turn_while_the_process_lingers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Real claude stays alive on open stdin after its result; the turn still ends, closing stdin behind it."""
    fake, _, _ = write_fake(tmp_path, monkeypatch)
    monkeypatch.setenv("FAKE_CLAUDE_MODE", "linger")
    state = anyio.Path(str(tmp_path / "state"))
    await state.mkdir()
    events: list[SessionEvent] = []

    async def emit(event: SessionEvent) -> None:
        events.append(event)

    async with open_sdk(make_spec(tmp_path, fake), state) as backend:
        with anyio.fail_after(15):
            output = await backend.prompt("hello", emit)
    assert output.output == "done"
    assert output.stop_reason == "end_turn"


async def test_an_error_result_keeps_its_subtype(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`success` reads as every engine's `end_turn`; an error subtype is the stop reason as Claude named it."""
    fake, _, _ = write_fake(tmp_path, monkeypatch)
    monkeypatch.setenv("FAKE_CLAUDE_MODE", "max_turns")
    state = anyio.Path(str(tmp_path / "state"))
    await state.mkdir()

    async def emit(event: SessionEvent) -> None:
        return None

    async with open_sdk(make_spec(tmp_path, fake), state) as backend:
        output = await backend.prompt("hello", emit)
    assert output.stop_reason == "error_max_turns"


def test_spec_shape() -> None:
    spec = ClaudeSdkSpec(cwd="/", model="opus")
    assert spec.kind is AgentKind.CLAUDE_SDK
    assert spec.command == ["claude"]
    assert spec.permission is PermissionMode.DENY
    with pytest.raises(ValidationError):
        ClaudeSdkSpec.model_validate({"cwd": "/", "model": "opus", "bogus": 1})
    with pytest.raises(ValidationError):
        spec.model = "haiku"  # pyrefly: ignore[read-only] -- the frozen model refuses it at runtime


async def test_remote_control_url_emitted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The RC enable goes out after the user line; its answer emits the bridge URLs."""
    fake, _, stdin_log = write_fake(tmp_path, monkeypatch)
    monkeypatch.setenv("FAKE_CLAUDE_MODE", "rc")
    state = anyio.Path(str(tmp_path / "state"))
    await state.mkdir()
    events: list[SessionEvent] = []

    async def emit(event: SessionEvent) -> None:
        events.append(event)

    async with open_sdk(make_spec(tmp_path, fake), state) as backend:
        output = await backend.prompt("hello", emit)
    assert output.output == "hi"
    stdin = stdin_log.read_text()
    assert '"remote_control"' in stdin and '"enabled":true' in stdin.replace(" ", "")
    [remote] = [event for event in events if isinstance(event, RemoteControl)]
    assert remote.session_url == "https://claude.ai/code/session_x"
    assert remote.connect_url == "https://claude.ai/code?environment="


async def test_remote_control_failure_is_loud_in_logs_not_turns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A refused bridge enable warns and continues: the phone link is additive, not the work."""
    fake, _, _ = write_fake(tmp_path, monkeypatch)
    monkeypatch.setenv("FAKE_CLAUDE_MODE", "rc_fail")
    state = anyio.Path(str(tmp_path / "state"))
    await state.mkdir()
    events: list[SessionEvent] = []

    async def emit(event: SessionEvent) -> None:
        events.append(event)

    async with open_sdk(make_spec(tmp_path, fake), state) as backend:
        output = await backend.prompt("hello", emit)
    assert output.output == "hi"
    assert [event for event in events if isinstance(event, RemoteControl)] == []
