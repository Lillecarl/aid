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
- `content` may also be a list of Anthropic content blocks (aid#84, 2.1.346):
  a `text` block, then each attachment as an `image` or `document` block with
  a `base64` source. Haiku read both a PNG and a PDF. Claude's transcript keeps
  the blocks, so a `--resume`d process sends them again. A list message gets
  `command_lifecycle` lines as a string message does. aid also keeps each
  attachment in the session dir, where aid web serves it.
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

## Turns Claude starts by itself

Measured 2026-12-14, 2.1.346, Haiku (aid#81), a Bash `run_in_background`
that ends after its turn:

- While idle: `system task_updated`, `task_notification` (`summary`,
  `status`, `output_file`), `background_tasks_changed`, then `system init`
  and a whole turn. Its `result` has `origin` `{kind: task-notification}` and
  `user_message_uuids` null. No `user` line carries the notification.
- That turn asks too: a Write in it sent `can_use_tool`.
- A prompt written while it runs: `queued`, then `started` once the running
  tool returns; it joins the turn. That `result` has both `origin`
  task-notification and the prompt's uuid.
- A task that ends during a prompt's turn joins it: no extra `result`.

Every line between two turns, logged raw: only `command_lifecycle` and the
`system` task lines above. Claude's own turn begins with `system init`, as a
prompt's does.

aid reads stdout for the process's life (`_read`). A `system init` outside
any turn opens one: the worker sends `Woke` and reads it under its own id
(at once, or when its running turn ends), and the daemon routes it as a wake
turn (working, streamed, Stop, steering, asks), first entry
`Lifecycle(woke, detail=summary)`. A prompt that reaches the backend before
the worker opened it reads it instead, and the worker's claim then fails. A
turn the daemon holds when `Woke` arrives (a prompt the busy worker refuses,
a work turn) keeps its place; Claude's turn follows it, and a refused prompt's
messages wait for it. A Remote Control `control_response` between turns goes
to the next turn. t3code also counts a Monitor event and a `ScheduleWakeup`
as wakes without a `task_notification` line; aid opens on `system init`, so
it needs neither.

## Permissions

`--permission-mode`: acceptEdits, bypassPermissions, default, dontAsk, plan
(+auto behind a flag). Working hypothesis, verify at implementation:
aid ALLOW runs bypassPermissions, ASK runs default (prompts surface as
`control_request` and aid answers), DENY runs dontAsk. Default mode runs
`echo` with no prompt; the exact `can_use_tool` bytes
(`tool_name`, `action_description`, `tool_use_id`, `request_id`, `input`)
were read in structuredIO.ts, not yet captured live.

### Changes on a running process (aid#85, 2.1.346, Haiku)

Each `control_request` below answered `success` between turns, and the next
turn's `system init` showed the change.

- `{"subtype":"set_model","model":M}` answers `{"model":M}`. The next turn
  runs on M; `modelUsage` keeps the earlier model's totals beside it.
- `{"subtype":"set_permission_mode","mode":"plan"}` answers `{"mode":"plan"}`;
  `init` reports `permissionMode: plan`. In plan mode Haiku wrote its plan to
  `~/.claude/plans/` and asked `ExitPlanMode` through `can_use_tool` before it
  ran Bash (aid#87).
- `{"subtype":"apply_flag_settings","settings":{"permissions":{...}}}` sets
  allow, ask and deny rules live. An allowed `touch` stopped asking; an `ask`
  rule made `echo` ask; a deny rule refuses the call ("Permission to use Bash
  has been denied."), but the tool stays in the model's list, unlike
  `--disallowedTools`.
- Each apply replaces the previous apply's `permissions` whole: an apply naming
  only `ask` dropped the earlier apply's `allow`. It does not replace what
  `--settings` set at startup: a startup allow survived such an apply. So a
  rule given in argv cannot be taken back live.
- Default mode runs a read-only command (`echo`) with no `can_use_tool`.

### Plan mode (aid#87)

`ClaudeSdkSpec.plan` (`SetPlan`, page "Plan first", `aid plan`): aid sends
`set_permission_mode` `plan` before each turn's user line while Claude is not
in it. Claude writes its plan to `~/.claude/plans/` (outside the session's
cwd) and asks `ExitPlanMode` through `can_use_tool`, input `plan` (Markdown).
aid shows it as a plan card (`PermissionRequest.plan`, options "Approve plan"
and "Keep planning") that waits for a person even when the session allows
everything, unless `tool_permissions` names ExitPlanMode. Measured through
aid's backend on Haiku: approved, Claude left plan mode and ran Bash in the
same turn; the next turn started in plan mode again, because aid sets it
anew after an approval. Refused with words ("use touch -c"), Claude kept
planning, revised the plan to use them, and asked again. In between it may
ask AskUserQuestion.

aid's use of the rules: deny rules stay `--disallowedTools`, so the model never sees the
tool, and a deny change restarts. Allow and ask rules go by
`apply_flag_settings` before the turn's user line, whole each time, on a new
process too, so their changes need no restart and Claude's background tasks
live on. An apply sent before a process's first user line takes effect for
that turn (measured through aid's backend on Haiku). A rule change reaches
Claude at aid's next prompt; a turn Claude starts by itself before that runs
under the rules it holds.

## Questions (AskUserQuestion)

Measured on 2.1.346 with Haiku (aid#82):

- Claude asks AskUserQuestion through `can_use_tool`, with
  `requires_user_interaction: true`. It asks with no rules set, with
  `--allowedTools AskUserQuestion`, and under an ask rule.
- `input.questions` is a list (two in every probe). Each has `question`,
  `header`, `options` (`label`, `description`) and `multiSelect`.
- Allow with `updatedInput: {questions, answers}`, where `answers` maps a
  question's text to a string. With one label per question, Claude read
  "Your questions have been answered: "Q"="A", …". With words outside the
  labels for one question and "Cat, Dog" for the multi-select, it read "The
  user answered: …" instead, and repeated both as given. t3code also joins
  multi-select labels with ", ".
- Allow without `answers`: Claude reads "The user did not answer the
  questions." (not an error).
- Deny with a `message`: Claude reads the message as an error result.

aid shows the questions as one form (`PermissionRequest.questions`, with no
options). A person answers with `AnswerPermission.answers`: picks plus their
own words per question. Anything else goes to Claude as a deny whose message
says why: a policy (allow: nobody watches; deny: the session declines
questions), a timeout, or the person declining. A turn cancel sends nothing,
as for any ask. Input that does not parse as above asks Yes/No, as any tool
does.

## Usage (aid#83)

Measured 2026-12-14 on 2.1.346, Haiku: three turns in one process (text, a
Bash call, a Task subagent), then one more in a process resuming the session.

- `result.usage`: the main agent's requests of this turn only, no subagents.
  `usage.iterations` holds the turn's last request alone.
- `result.modelUsage` and `total_cost_usd`: the agent session's running
  totals per model, subagents included. A `--resume` starts from the totals
  before it: they cover the session, not the process.
- `outputTokens` includes `thinkingTokens`. `num_turns` counts the main
  agent's requests. `system init` names the main model as `modelUsage` keys it.

aid records per turn what the totals grew by since the previous `result`
(subagents included), and keeps them in `claude-usage.json` beside the
session id, so a worker restart counts on. With no totals before (a fork's
first turn, a session from before aid kept them) tokens and cost are unknown;
context and models still come. An interrupted turn's `error_during_execution`
`result` carries the totals too (measured live through aid's backend); a turn
killed before its `result` shows its spend in the next turn's. Context is the last request: input, cache reads and
writes, output; size is the main model's `contextWindow`.

## MCP servers (aid#88, 2.1.346, Haiku)

Control requests on the running process, answered mid-turn too (during a 20 s Bash call):

- `mcp_status` → `response.mcpServers`: each `name`, `status` (`connected`, `failed`, `disabled`, …), `error`
  when failed ("Connection closed"), `serverInfo`, `config` (command and args; can hold headers), `transport`,
  `scope`, `source`, `tools` (`name`, `annotations`). It lists servers the `claude` wrapper's own config adds,
  `--strict-mcp-config` or not.
- `mcp_reconnect {serverName}` → `success`, or `subtype: error` with `error` ("Connection closed").
- `mcp_toggle {serverName, enabled}` → `success`; a disabled server reports `disabled`. aid does not send it.

aid: `GetMcpStatus` (op `mcp_status`) and `ReconnectMcp` (op `mcp_reconnect`) go to the running worker; the backend
asks the running process only, never starts one, and passes on name, status, error and tool names (`McpServers`),
never `config`. A refused reconnect is `mcp_failed` with Claude's reason. Not built: OAuth login
(`mcp_authenticate`), toggling.

Processes Claude leaves (measured, not acted on by decision):

- Stdin closed: Claude ends its background tasks and MCP servers. What a Bash call starts with `&`, `setsid` or
  `nohup` lives on: reparented to init during the turn, each Bash call in a session of its own, so a process-group
  kill misses it. All keep the environment, so an env mark would find them (pyrun's `terminate`).
- Killed: those, the background tasks and some MCP servers live on.
- tini exits with its child and its adopted orphans go back to init alive; `-g` reaches the child's group only.

## Plugin UI (not used; aid#89)

Measured 2026-12-14 on 2.1.346, Haiku. aid does not use any of this yet.

- Claude Code plugins ("mods") load under `-p`: `system init` lists them in
  `plugins`. Their hooks, tools and commands run. Drawn UI goes nowhere
  unless a surface attaches.
- Plugin types (`$.ui.*`, in a plugin's `types/claude-code/index.d.ts`): the
  surfaces are `terminal` (Ink) and the remote `desktop`, `mobile`, `vscode`.
  A remote surface asks for renders over the wire. Without one, `$.ui.log`
  arrives as `ui_log`, and toasts and the status bar arrive as text.
  `$.ui.ask` rejects under `-p`.
- Attach: `control_request` `{"subtype":"ui_attach","surface":"desktop",
  "client_id":"…","viewport":{"columns":120,"rows":40,"isFullscreen":true}}`
  answers success `{"surfaces":["desktop"]}`. Optional `draws` (elements the
  client draws: Input, Select, Progress) and `answers` (`ui_copy`, `ui_view`,
  `ui_prompt_read`, `ui_prompt_fill`, `ui_prompt_paint`, `ui_prompt_suggest`,
  `ui_read_selection`). A wrong key (`clientId`) fails with an error naming
  the shape.
- Then Claude sends `system ui_panes` lines: `panes` (id, title, plugin),
  `shown_id`, `focused_id`, `focus_requested_id`. dynamcp's `usertee` pane
  appeared after the model ran `echo hello | usertee`.
- Not measured: how a surface asks for a pane's render tree (Box, Text,
  Button, Input, Select, Svg, Link, Code, Markdown, Progress, …), how it sends
  input back, and how updates arrive.

The protocol is internal to Anthropic's apps; aid would attach posing as
`desktop`. Probe: the session scratchpad's `ui_probe.py`, not kept.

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

### Rewind (aid#86, 2.1.346, Haiku)

Hidden flags: `--resume-session-at <message id>` (needs `--resume`),
`--resume-drops-turn` (needs `--resume-session-at`), `--rewind-files
<user-message id>`.

- Every `assistant` line carries `uuid`, its message id in the transcript;
  a turn writes several (one per content block).
- `--resume S --resume-session-at <turn 1's last assistant uuid>`: the model
  knows turn 1 only. Without `--fork-session` the session id stays S; the
  transcript keeps the later turns and the new ones on another branch, and a
  plain `--resume S` after follows the newest branch. With `--fork-session`
  the same, under a new id.
- At a user message's uuid, that message stays in (the model saw it, and no
  answer): aid resumes only at an assistant uuid.
- `--resume-drops-turn` with a user uuid and `--fork-session` gave a `result`
  with no text; aid does not use it.
- `modelUsage` keeps growing across a rewind: no turn's cost came out
  unknown.

aid: each claude-sdk `Output` carries `anchor`, the turn's last main-thread
assistant uuid. `Rewind` writes it to `claude-resume-at` and ends the process;
the next starts with `--resume-session-at` it and removes the file at its
first `system init`.

## Spend log

- `say hi` on Opus 5.5: $0.18. `run echo hi` + RC enable on Haiku: $0.006.
- aid#83 usage probes on Haiku, five runs: about $0.15.
- Plugin UI probes (aid#89) on Haiku, two runs: $0.08.
- Live control probes (aid#85) on Haiku, three runs: about $0.15.
- Rewind probes (aid#86) on Haiku: about $0.15 raw, $0.06 through aid's backend.
- Plan mode (aid#87) through aid's backend on Haiku, two runs: about $0.30.
- MCP and leftover-process probes (aid#88) on Haiku, six raw runs: about $0.15.
- Attachment probes (aid#84) on Haiku: a raw run of two turns, $0.05; aid's backend, two turns, about $0.05.
  Spike discipline: Haiku, microscopic prompts, batch questions per run.
