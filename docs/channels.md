# Channels end as user messages

Claude Code's channel machinery controls when text arrives and how it is framed. It adds no new
message kind. Everything the model sees is a normal user message with an XML tag around it.

Source: the Claude Code CLI source of 2026-03-31 (`~/Code/claude-code`, `tanbiralam/claude-code`).
Re-measure before changing anything built on it; channels are a research preview.

## The two paths

- A `notifications/claude/channel` event is wrapped in `<channel source="…">…</channel>`
  (`services/mcp/channelNotification.ts: `wrapChannelMessage``) and enqueued with `mode: 'prompt'`
  (`cli/print.ts:4751`). The queue drains between turns; each entry becomes its own user message
  with its own UUID, batched with other prompts into one follow-up turn (`utils/queueProcessor.ts:40`).
- A background-agent completion arrives as `mode: 'task-notification'` (`<task-id>`, `<status>` tags)
  and falls through to `ask()`, so the model sees the result (`cli/print.ts:2015`).

## The gate chain

`gateChannelServer` registers the notification handler only after all of these pass: the server
declares `experimental['claude/channel']`; the `tengu_harbor` runtime gate is on (default off);
auth is OAuth (API key users are blocked); a team/enterprise org opts in; the server is on the
session `--channels` list; and a plugin server is on the GrowthBook allowlist. A bare `server:`
entry always fails that last check — only `--dangerously-load-development-channels` bypasses it.

## What this means for aid

- aid's tty channel is the same mechanism: `aid.mcp_server` declares `claude/channel` and pushes
  one event per mailbox message; Claude starts with `server:aid` on the dev-channels flag. Measured
  on 2.1.284: the model sees `<channel source="aid" from="…">` and treats it as untrusted.
- The same server attached to `claude-agent-acp` 0.75.1 delivers nothing. Its inner Claude 2.1.266
  runs without the flag, and the model reports no channel event while wake-disabled (measured
  2026-10-07, scratch daemon, `uses_channel` flipped for isolation, reverted after). Turns XOR
  channel stays: ACP keeps wake turns.
- The adapter takes SDK options from `session/new` `_meta.claudeCode.options` (read from its bundle),
  so aid can plant inner-CLI flags via `extraArgs` — measured in the process table with both
  `--channels server:aid` and `--dangerously-load-development-channels server:aid` present. The
  model still reports PROMPT-only. Remaining gates live outside aid: the `tengu_harbor` killswitch,
  and whether 2.1.266 honors `--channels` at all. Re-test when either moves; the recipe is the
  scratch-daemon essay probe above. The `_meta` kwargs of the Python ACP library spread as the
  request's `_meta` content — `**{"_meta": meta}` double-wraps.
- Framing is available everywhere with no protocol: `wake_prompt` can tag firings the way Claude
  tags channel and system-reminder blocks. Mid-turn timing over ACP needs a blocking wait tool
  (their SleepTool pattern); nothing else in this source offers it.

## aid's own channels (aid#91, 2026-12-15)

An MCP server in a session's spec takes `channel: true` (`aid new-* --channel NAME`). Nothing else
may push into a session, as Claude Code hears only servers on its `--channels` list.

- **Native.** `aid.mcp_client` binds `notifications/claude/channel` through an mcp `ClientExtension`.
  The mcp 2.3 client drops unknown notifications before `message_handler`, so a binding is the only
  way to hear them. A server must also declare `experimental['claude/channel']`. Each event becomes
  `channel_text`, Claude Code's `wrapChannelMessage` shape: `<channel source="…" k="v">`, meta keys
  limited to `[A-Za-z_][A-Za-z0-9_]*`. aid also escapes a `</channel` inside the content. The worker
  sends it as `ChannelMessage`, and the daemon records it from `channel:<server>`. It then interrupts
  a running turn or wakes an idle session, like any message. Events wait in a backlog of 100 until
  the worker drains them, so a push made before the session is ready is kept.
- **claude-sdk and ACP refuse `channel: true`** (`spec.EngineMcpServers`). Claude Code's `-p` mode
  cannot hear a server aid names. Measured on 2.1.347, Haiku, both with `ANTHROPIC_API_KEY` and
  under a claude.ai login (2026-12-16):
  - With `--dangerously-load-development-channels server:fake`, the server connects
    (`protocolEra: legacy`), but the debug log has no channel gate line. The model sees nothing,
    and Claude starts no turn. The source shows why: `main.tsx` hands dev channels to
    `showSetupScreens`, which only an interactive run reaches.
  - `-p` takes channels only by the `channel_enable` control request. Claude answers it with
    `"server fake is not plugin-sourced; channel_enable requires a marketplace plugin"`. A
    marketplace plugin must then also pass the allowlist (`allowedChannelPlugins` or Anthropic's
    ledger).
  - The way left is for aid to stand between Claude and the server: a stdio proxy that passes
    tools through and turns pushes into aid messages. Not built; it is User's call.
- Strings in the 2.1.347 binary: "connection negotiated a modern protocol revision with no
  unsolicited notification path". Over a 2026-07-28 connection a server has no way to push, so aid
  connects stdio servers with `mode="legacy"`.
