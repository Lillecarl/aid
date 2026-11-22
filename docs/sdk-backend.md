# Claude SDK backend: measured protocol facts

Driving `claude` directly over NDJSON instead of through claude-agent-acp, so
sessions get Remote Control. Measured 2026-10-10 against CLI 2.1.296 (checkout
`~/Code/claude-code` read alongside; versions drift, re-measure on surprises).

## Invocation

`claude -p --verbose --output-format stream-json --input-format stream-json
--model <id> [--permission-mode <mode>] [--resume <session-id>]`. Without
`--verbose`, stream-json refuses to start. stdin and stdout are NDJSON, one
message per line.

## Inbound (stdin)

- `{"type":"user","message":{"role":"user","content":"text"}}` starts a turn.
- `{"type":"control_request","request":{"subtype":"remote_control","enabled":true},"request_id":"..."}`:
  enables the bridge mid-session. The answer arrives on stdout as
  `control_response` with `session_url`, `connect_url`, `environment_id`,
  framed by `system bridge_state` `ready` then `connected`. Cost of one
  enable: nothing beyond the turn.
- `control_response` also answers `can_use_tool` permission prompts (shape
  below); denial behavior measured at implementation time.

## Outbound (stdout)

- `system init` first, at the start of every turn: session id, tools,
  models, skills. `system bridge_state` tracks the bridge. `assistant`
  carries model content blocks (tool_use included). `result` ends the turn
  (`subtype: success`, spend attached).
- `rate_limit_event` may appear mid-stream; worth surfacing, not fatal.
- One process serves every turn (measured 2026-11-22, 2.1.330, Haiku): with
  stdin held open it stays alive after `result`, the next `user` line starts
  the next turn with the conversation kept, and closed stdin makes it exit 0.
  aid keeps one per session, started on the first prompt; a permission flag
  change or a dead process starts a new one with `--resume`. Remote Control
  is enabled once per process.

## Messages into a running turn

Measured 2026-12-14, 2.1.346, Haiku (`claude -p` stream-json, a Bash `sleep`
running when the second `user` line arrives):

- A `user` line written mid-turn joins the running turn at its next model
  request: one `result` answers both. `priority` `next` (t3code's steer)
  behaves the same; `now` cancels the running tool ("Error calling tool
  (Bash): interrupt"), ends that turn and starts one on the message.
- A line that arrives after the last model request runs as a turn of its own
  right after the `result`: a second `system init` and `result`.
- A `uuid` on the `user` line gets `command_lifecycle` lines
  (`command_uuid`, `state` `queued` → `started` → `completed`; also
  `cancelled`, `discarded`, `refused`), no `--replay-user-messages` needed.
  The prompt's `completed` comes after its `result`. Each `result` lists
  `user_message_uuids`. `system init` advertises `msg_lifecycle_v1` among
  `capabilities`.
- A plain interrupt answers `still_queued` with the queued message's uuid,
  ends the turn (`error_during_execution`, the prompt `cancelled`), then runs
  the message as a turn of its own. `cancel_queued: true` drops it instead
  (`cancelled` lifecycle, listed under `cancelled`).

aid stamps every `user` line with a uuid and ends a prompt at a `result` once
each line it wrote is terminal, so a late message is read as part of the
prompt and the next prompt never reads its lines. The daemon hands a running
turn its interrupting messages (`Steer`) only once the process has reported a
lifecycle line; Stop is the plain interrupt, so a taken message still gets
its answer, as a native session's inbox does after Stop.

## Permissions

`--permission-mode`: acceptEdits, bypassPermissions, default, dontAsk, plan
(+auto behind a flag). Working hypothesis, verify at implementation:
aid ALLOW runs bypassPermissions, ASK runs default (prompts surface as
`control_request` and aid answers), DENY runs dontAsk. Default mode runs
`echo` with no prompt; the exact `can_use_tool` bytes
(`tool_name`, `action_description`, `tool_use_id`, `request_id`, `input`)
were read in structuredIO.ts, not yet captured live.

## Resume and abort

- `--resume <session-id>` continues the on-disk transcript
  (`~/.claude/projects/<slug>/`); the id is stable across processes and is
  what aid persists per session. Verify with one live run.
- Abort is `{"type":"control_request","request":{"subtype":"interrupt"}}`
  (measured 2026-11-22, 2.1.330): `control_response` success, then `result`
  `error_during_execution`, and the process takes the next turn. During a
  pending `can_use_tool`, Claude first sends `control_cancel_request` and
  withdraws the ask itself (the tool did not run), so aid answers nothing.
  aid reports the turn `cancelled`. A turn with no `result` within
  `INTERRUPT_GRACE` is killed; the next turn resumes in a new process.

## Spend log

- `say hi` on Opus 5.5: $0.18. `run echo hi` + RC enable on Haiku: $0.006.
  Spike discipline: Haiku, microscopic prompts, batch questions per run.
