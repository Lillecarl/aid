# aid

AI server for persistent, cooperating agent sessions, with separate execution engines and extension hosts.
Runs external ACP agents (`claude-agent-acp`, `opencode acp`, …), native agents (aid's own loop), and Claude Code
through its SDK protocol (`claude -p`), behind an async Python API, CLI and web UI.

## Architecture stance

Fixed: a plugin architecture, async (anyio). Everything else is a current shape, not a decision to defend.

- aid is agent glue. The daemon does as little as possible: sessions, routing, delivery, authorization. Behaviour
  that can live in an agent, a backend or a plugin goes there. Before adding to the daemon, ask what could own it.
- What can reasonably be a plugin is one, bundled and on by default where it matters (skills, chat bridges).
- Essential conventions (Agent Skills, AGENTS.md, MCP) follow the common baseline other harnesses share; go beyond
  it, never around it.
- Re-evaluate the architecture as work lands; each layer built on a weak shape makes it costlier to change. A better
  way found is a way taken: change the code, then this file.
- Architectural suggestions go to User before building them: what, why, cost, recommendation.

## Working method — read first

The goal is reliable agent work, not merely code that passes a happy-path test. Use this sequence:

1. **Define the observable outcome.** State what should happen and what must remain unchanged. A request to
   stop loops does not authorize an arbitrary turn cap; a request for plugins does not imply one universal ABC.
2. **Trace the actual path before editing.** Follow caller → protocol → daemon → worker → backend → stored
   state → response. Read the relevant tests too. A helper's docstring is not proof that callers use it correctly.
3. **Identify the owner and invariant.** Who owns the state, who may mutate it, how long does it live, and what
   happens on cancellation/restart? Prefer one owner and explicit transitions over two copies kept in sync.
4. **Reproduce with the smallest real path.** Use deterministic local models/fake agents, not paid API calls.
   Check the installed dependency version and runtime behaviour when a default or API is involved. Separate
   confirmed failures, hypotheses and recommendations in updates; do not present guesses as findings.
5. **Fix the cause at its owning layer.** Keep decisions pure where practical; keep IO and lifecycle effects
   explicit. Make small coherent changes. Do not rearrange directories, add abstractions or tune thresholds
   merely to make the code look organized.
6. **Prove the lifecycle, not just the return value.** Add a regression that fails before the fix. Check success,
   failure, cancellation, resume/restart and stale/duplicate input where relevant. Verify persisted state, usage,
   attribution and actual effects. A compaction test outside a turn does not prove the compact tool works inside one.
7. **Validate and close the change.** Run targeted tests, formatting/lint/types, then the wider affected suite.
   Regenerate schema/types when models change. Report what changed, the checks run and remaining limitations.
   Never claim a suite passed if only a subset ran, and never weaken a test just to obtain green output.

If an experiment fails, preserve the evidence and investigate the boundary it exposed. Do not patch blindly
around a failed check. Change a test's expectation only when the intended contract changed, and explain why.

## Decision guide

| Tempting shortcut | Better decision |
| --- | --- |
| Increase a request limit to stop errors | First check whether the user requested a limit, and whether `None` inherits an engine default. |
| Cancel whenever messages look similar | Raise a suspicion with evidence; let the supervisor judge progress. Polling and repetitive work can be legitimate. |
| Send a nudge to an indefinitely running turn | Check delivery timing. A queued message cannot redirect that turn; interruption needs an explicit, turn-scoped operation. |
| Retry a failed/interrupted tool automatically | Its effects may already have happened. Preserve the result/state and inspect before replaying a side effect. |
| Compare only the newest history entries | Define the signal's unit. Ten tool events are not ten answers; load/cache the relevant completed units. |
| Catch every error and continue | Distinguish normal outcomes from faults. Preserve work and usage, propagate cancellation, and log faults with their original cause. |
| Reconstruct every plugin during reconciliation | Select eligible classes first; the lifecycle host constructs only instances it needs to start. |
| Put critical control on PUB | Use addressed request/reply or the reliable inbox. PUB is observation and may drop events. |

## Ownership and extension boundaries

- **Daemon:** durable session state, routing, supervision links and authorization of daemon operations.
- **Worker:** one session's execution lifecycle and backend capabilities. Recheck turn identity here before an
  interruption: a daemon check can become stale while a request travels.
- **Backend:** engine adaptation, engine conversation history, cancellation and usage. Do not spread engine
  assumptions across the daemon, CLI and UI. Different engines expose different capabilities; say so explicitly.
- **Launcher:** process/environment setup and placement, not the agent's conversation or supervision policy.
- **Extensions:** use the appropriate ABC/contract for their host (`Plugin`, `AgentDefinition`,
  `InstructionsProvider`, backend capabilities), not a catch-all object. Specify construction, context,
  shutdown, restart and failure ownership before adding a new extension type. Discovery is not instantiation.

The daemon transcript and the engine's resumable conversation are different stores; preserving one does not
prove the other survived. A status flag is not enforcement, and a grant checked on one socket does not secure
another socket. Missing telemetry is unknown, not proof that nothing changed.

The layout below describes the current implementation, not a mandate to preserve every historical design.
When prose and code disagree, reproduce the behaviour, fix the contract and update both. Keep this file focused
on reusable decisions and current boundaries; put long investigations and dated measurements in `docs/`.

## Layout

- `src/aid/spec.py` — `AcpSpec` / `NativeSpec` / `ClaudeSdkSpec`: what a session runs.
- `src/aid/protocol.py` — pydantic messages on the zmq sockets; `AidError`, `ModelCost`, `ModelEntry`, the run events (re-exported
  from `aid_models`: same classes).
- `src/aid/daemon.py` — ROUTER for clients (`control.sock`), ROUTER for workers (`workers.sock`), session state.
- `src/aid/launcher.py` — `Launcher` protocol; `ForkserverLauncher`.
- `src/aid/worker.py` — worker entry `main(endpoint, server_key, public_key, secret_key, spec_json, state_dir)`;
  DEALER to the daemon.
- `src/aid/zap.py` — every worker connection is CURVE. The daemon issues a keypair per launch; its ZAP handler
  names the session as the connection's User-Id, and the daemon routes by that, never by a worker's routing id.
  A `wss://` worker sets WSS_HOSTNAME: without it libzmq accepts a trusted certificate for any name. Domains:
  workers, plugins, plugin events (wants `read`), plugin private events (`read` + `private`).
- `src/aid/plugins.py` — plugins: a registered CURVE public key + grants (`read`, `prompt`, `message`,
  `permissions`, `manage`, `supervise`, `private`; `NEEDS` maps op → grant, unlisted ops no plugin may send). Sockets
  `plugins.sock` (ROUTER), `plugin-events.sock` and `plugin-private-events.sock` (PUB), all CURVE; `_plugin_loop`
  checks each request against the grants as they are now → `forbidden`. The daemon stamps what a plugin cannot
  claim: a message's sender is `plugin:<name>`, `AnswerPermission.plugin` is the connection's (None on control) →
  `PermissionDecision.by=plugin` + name.
  Calls: a plugin overriding `Plugin.call(caller, method, args)` serves them (`plugin_host.run` → `serve_calls`,
  `ServeCalls` renewed every `SERVE_RENEW`, no grant needed); `CallPlugin` from a session tool or control gets
  `caller` stamped (agent connection → its session; control → as sent, None = operator), goes out as an
  `Invocation` under a daemon id, answered by `CallResult` from that plugin only, bounded by `PLUGIN_CALL_TIMEOUT`.
  Plugins themselves may not send `CallPlugin`. The plugin authorizes by `caller`. `supervise` (trusted: watching
  over sessions) adds `spec`, `attention`, `publish_supervision`, the `message` hook (`Plugin.on_message`, asked
  before each `SendMessage` is accepted; refusal = its code, silence/absence = pass), a kept `SendMessage.sender`
  and `AnswerPermission.supervisor`. plugin.toml `autostart = true`: hosted with declared grants, registered in
  memory each start; removal keeps it off for the daemon's lifetime.
  Registry ops (`add_plugin`, `plugins`, `remove_plugin`) only on control.sock, never in `PageRequest`. State:
  `state_dir/plugins/<name>/plugin.json` + `secret` (0600, `aid plugin add` makes it); the daemon writes its public
  key to `runtime_dir/server.key` at start (new each start). Client: `aid.connect(plugin=NAME)`,
  `register_plugin`. Grants bind only what arrives on the plugin sockets: a same-user local plugin can open
  control.sock, which checks nothing, until confined (Lillecarl/aid#4). The events PUB cannot drop a subscriber: a
  plugin losing `read` hears events until it reconnects.
- `src/aid/discovery.py` — the plugins path (`AID_PLUGINS_PATH`, `~/.config/aid/plugins`, `AID_PLUGINS_DIST`):
  a plugin is a directory named as an import name, with `__init__.py` and/or optional `plugin.toml` (`name` = dir,
  `version`, `description`, `requires`). `resolve` reads manifests only (first tier wins a name; missing requirement
  or cycle drops dependents); `discover` imports packages in dependency order, under their own names, never via
  `sys.path`, and sorts by interface: `AgentDefinition`, `InstructionsProvider`, `ModelProvider` (by the prefix it
  serves, `Catalog.model_providers`), `@aid.mcptool`, `Plugin` (≤1 per
  plugin; `plugin_name()` = top-level package); abstract and `_`-named classes are bases, skipped. Data-only plugins (`skills/`) need no `__init__.py`. Workers and
  `aid.mcp_server` import everything; the daemon never imports a plugin without a task (below).
- `src/aid/catalog.py` — `python -m aid.catalog [--path DIR]`, the catalog as JSON (`AgentCatalog`, plugins
  included); `listing()` runs it as a subprocess for the daemon. `session_catalog()` is what a session gets.
- `src/aid/plugin_host.py` — in-process plugins: `hosted()` lists the daemon's `plugin_dirs` (None means the standard
  tiers) in a subprocess and imports only plugins with a task, plus what they require. Registered ones run as
  supervised tasks speaking the same protocol over
  `inproc://aid-plugins` / `inproc://aid-plugin-events`, through the same loop (identity is the DEALER name the
  daemon set). `_reconcile_plugins` runs at startup and after every registry change: unregistered, under-granted
  and declined code stays outside with a log; removal stops the task at once. Failures restart after
  `RESTART_DELAY`, give up after `MAX_FAILURES` in `FAIL_WINDOW`. Tests pass `plugin_dirs=[]`; the daemon's own
  environment is what hosted plugins read.
- `src/aid/readonly.py` — pure rules: does a call only read? shlex with punctuation: pipes, `;`, `&&`, `||`;
  `NAME=literal` statements expand later `$NAME` (never before a program: its environment; never a `RUNS_CODE`
  name); output only to /dev/null or another fd. Each program: `READERS` (any args: nothing in them may write or
  run a program), `PROGRAMS` rules (git/jj/nix subcommands, sed without -i/w/e/-f, `_without` options that write
  or run programs: sort -o, fd -x, rg --pre, jj --config, nix unsafe flags, …), `--help`/`--version` alone;
  credential-shaped paths (`SENSITIVE`) never. Anything unclear is False. A parser, not enforcement: confinement
  is parked in Lillecarl/aid#44.
- `src/aid/guard.py` — `aid guard`: plugin (read, permissions) that allows what `aid.readonly` calls a read, and
  leaves the rest for a person. Seed for aid#3.
- `plugins/discord/` — the Discord plugin (read, message): `gateway.py` (the gateway over anyio streams, no
  Discord library — wsproto frames, anyio owns the sockets; resume policy follows the close-code table),
  `rest.py` (channels, messages, interaction answers; 429s honored and retried, the rest raises at once),
  `channels.py` (one channel per session under one category, id-mapped on disk, reconciled at startup and
  on list changes), `serve.py` (bare text in session channels as messages, `!`-commands everywhere,
  taps as new messages or in-place rewrites, settled notices to session channels). Custom ids hold
  `action:session` directly (100 bytes); Discord messages clip at 1900/2000.
- `plugins/skills/` — Agent Skills, bundled: an `InstructionsProvider` lists each skill's name and description, the
  `skill` tool loads a body or file. Spec-checked frontmatter (YAML); project `.aid|.agents|.claude/skills` up to the
  git root, then `AID_SKILLS_PATH`, then the global dirs, then each resolved plugin's `skills/`; `AID_SKILLS_ONLY` (spec `env`)
  replaces them all: a session over untrusted files (a PR checkout) takes skills from those dirs alone. Lists nothing when
  `InstructionsContext.tools` (the offered names after the ceiling; None unknown) lacks `skill`.
- `plugins/forks/` — short-lived forks, bundled, `autostart` (read, prompt, message, manage, supervise). Tool
  `fork(instructions)`: `Coding.snapshot` writes the conversation inside the call (history.json lacks the running
  turn) to `state_dir/forks/`; the plugin creates `<parent[:52]>.fork-<6hex>` from the parent's `NativeSpec` with
  `seed_history` (a seeded session skips instruction composing: same cache prefix) and `parent`, prompts it, sends
  the answer to the parent as the fork with its turn `Usage` (`agent="fork <name>"`; `SendMessage.usage`, kept
  only from control and `supervise` plugins, recorded after the message), deletes it. A session with a `parent`
  can't fork. At plugin start, leftover forks answer from their recorded Output/TurnError (else "lost") and are
  deleted. Spec `parent` (also on `SessionInfo`/`SessionStatus`): chat plugins skip such sessions (no Discord
  channel, no settled-turn notice, not in session lists). The parent must exist at create (`unknown_parent`);
  `DeleteSession` takes its descendants (`_delete_orphans`), and a start deletes sessions whose parent's dir is
  gone (a parent whose spec fails to load keeps its children).
- `plugins/spawn/` — persistent children, bundled, `autostart` (read, message, manage, supervise). Tool
  `spawn(label, instructions, tools, model?, task?)` → `<parent[:47]>.<label>`, an instructions spec from
  `aid.spawn.child_spec`: model = parent's or one `NativeSpec.spawn_models` (person-set, inherited) fullmatches;
  `tools` = the parent's offered names (`SessionStatus.tools`, post-ceiling) the patterns match, stored
  `re.escape`d, a pattern matching none refused; modes, sandbox, hooks, supervisor, env inherited as is;
  `MAX_DEPTH` 3 ancestors, `MAX_CHILDREN` 8 live per parent. `task` goes to the child as a message from the parent.
  Each child's `Output`/`TurnError` goes to the parent as a message from the child with its `Usage`
  (`agent="spawned <name>"`); `children.json` in the plugin dir keeps each child's parent and last relayed seq,
  saved after the send (a crash between repeats one). A relay checks presence after `PRESENCE_CHECK` quiet.
  `dismiss(session)`: the parent only.
- `plugins/findings/` — reported issues, bundled, `autostart` (supervise: `spec`). Tool `report_finding` writes one
  row of `findings.db` (plugin dir, 0600: findings may quote secrets); `repo` is the caller's resolved `cwd`, never
  an argument; path confined to it (absolute allowed inside), lines within the file, `evidence` must occur in it
  (whitespace squeezed) else refused. Duplicates kept, grouped by `dedup`. `record_verdict` writes `verdicts` (pass
  `ai`, status confirmed/rejected/duplicate/unsure, note, severity): only for a finding in the caller's own cwd,
  never by its reporter, a duplicate naming another finding of that repo; the operator's (caller None, `aid findings
  verdict`) is pass `human`, by `operator`, on any finding. `aid findings shortlist [--all]`: latest verdict per pass,
  severity human > ai > reported, rejected and duplicates left out. `query`
  (`aid findings query`) operator only. Plan: `docs/audit-campaigns.md`.
- `plugins/campaign/` — audit campaigns, bundled, `autostart` (read, prompt, manage, private; operator calls only:
  `start`/`status`/`pause`/`resume`, `aid campaign`). `CampaignConfig` (name, root, repos or every `.git` dir, model +
  settings, `hosts` → every session private, env, python_path, `max_context`, `Limits`, concurrency, attempts,
  supervise, backoff). `resume` may take a revised config, same name and root, stored in place: sessions made after
  follow it, existing sessions keep their specs and planned units their files. Root session `<name>`: agent `supervisor` on the campaign model, `fresh_turns`, ceiling `SUPERVISOR_TOOLS` (no
  man/tldr: they run programs); it supervises only with `supervise` (default off: the plugin drives a clear
  directive). Outages (`aid.drive`) cost no attempt. Per repository `<name>.<slug>` (`session_names`): instructions spec, ceiling `AUDITOR_TOOLS`,
  `fresh_turns`, `instruction_providers=[]` (nothing from the audited tree composes), parent root, supervisor root if
  `supervise`. `units.py` (pure): `git ls-files`, skip excluded/links/oversized/binary, chunk by file and byte caps;
  `unit_prompt` carries each file whole in `<file path lines>` blocks, numbered as `aid.coding.numbered` (mirrored,
  tested equal): a unit is done when its turn ends with `end_turn` (failed or cut off at max_tokens: again, until
  `attempts`; brief included: turns are fresh); failed turns back off; a busy refusal or an outage costs no attempt.
  `store.py` (`campaign.db`, migrations): units keep `covered` (files a turn that ended carried; older rows: what
  reads covered) and only the rest is prompted; `incomplete` only in older rows. Calls wait for `_ready`.
  Splitting (`subsystems.py`, pure): a briefed repository with more than `split_units` units, none started, gets a map
  turn (`overview` capped at `OVERVIEW_LINES`); `parse_map` takes 2–12 subsystems, a bare dir or one-level glob
  covers its tree, first match wins, the rest is `OTHER`; more than `OTHER_SHARE` unmatched is refused with a sample
  and asked again, no map after `attempts` leaves it whole. Units re-plan per subsystem (`store.split`, rows in
  `subsystems`); each subsystem runs in its own child session (`subsystem_session`: campaign, slug, path hash,
  index; never model text), parent the repository session, `subsystems_at_once` per repository, prompts carrying
  the brief and `subsystem_context`. Unit answers are stored; an integration turn on the repository session reads
  them (clipped) for issues across subsystems. States: briefed → mapped → integrated → done. The brief and map turns
  run in a `.survey` child session without `report_finding` (`survey_spec`; a ceiling holds per session, and the
  pilot's brief turn filed the brief as a finding), deleted once they are done. Review (`review.py`, `review`): after
  the audit a `.review` child session (`REVIEWER_TOOLS`: read tools + `record_verdict`) judges the repository's
  findings of `review_severities` (default medium and worse) in batches of `review_batch`; the findings database is the record (`pending_sql`, read-only `ask` on
  `findings.db`): a finding with an `ai` verdict is reviewed, so a resume keeps no state; `attempts` turns each.
- `plugins/prreview/` — nixpkgs PR review, bundled, `autostart` (read, prompt, manage, private); plan
  `docs/pr-review.md`. `aid prreview start|status|pause|resume|query|approve|reject` (operator only; approve/reject
  RUN PR [--head] [--note] → `reviews.decision`/`decided_by`/`decided_at`/`note`, default latest reviewed head;
  `status` `pending` = undecided). `PrReviewConfig` (name, model,
  optional `hosts` → private, `query` = `gh search prs` filters, default open + green checks + not draft,
  `sources` (`picking.py`, pure: sort/order/weight per search, `search_limit` 100 each; a source by weight,
  then one of its first `HEAD_START` unreviewed hits; reviewed last), `max_prs`, `max_derivations` 1000, `wall`
  3600, `kill_after` 5400, `reference`, `builds_limit`, `angles` name → instructions, `angles_at_once` 2, `commands` =
  gh/git/pynix_review argv prefixes, tests point them at `tests/prreview_fakes.py`; `RETIRED` keys and
  `commands.nix` dropped before validation, as stored configs revalidate at start). One PR at a time (`_one`),
  across runs: `commands.py`
  fetches `refs/pull/N/head` `--depth 1` into the plugin's bare repo (head moved → skipped), detached worktree
  `worktrees/<run>`; `gh` finds the head's `PR` workflow run and its `comparison` artifact, `review.rebuilds` reads
  `rebuildsByPlatform.x86_64-linux` (missing → skipped; the list also feeds `search_terms`), read before the
  fetch: an old PR's artifact has expired. Duplicates
  (`duplicates.py`, pure; before any build): `search_terms` (title's `pkg:` + rebuilds, `TERMS`), open and merged in
  `merged_days` PRs by title, kept if they touch one of its files (`max_candidates`); with any, a `.duplicates`
  session (read tools) answers a JSON block, refused → asked again; `beaten_by`: merged duplicate wins, else the
  model's winner, "equal" → latest `updatedAt`. Beaten → `duplicate` (`duplicate_of`), unbuilt; every check in
  `duplicate_checks`. Builds (`_build`, only when CI lists rebuilds): `pynix-review pr N --out TMP --wall
  --kill-after --max-derivations [--reference]`, `GITHUB_TOKEN` from the daemon env else `gh auth token`; stdout
  JSON (`_PynixReview`), `skipped` → PR skipped, `pr.head` ≠ picked head → `head_moved` → skipped; `built/built.json`
  + `built.md` → `BuildReport` → `build_reports`. Prompts' `<builds>` = `built.md` via `review.for_reviewers` (drops
  links ≥200 chars: the graph's carries the DOT), clipped `builds_limit` (`Limits`); `build_summary` for notes. Outputs
  stay (pynixd collects). Sessions
  `<run>.<number>.<angle|judge|duplicates>`, parent the PR's holder `<run>.<number>` (`holder_spec`), whose parent
  is root `<run>` (both instructions, `tools=[]`, never prompted, stopped once made; the root keeps chat plugins
  off). Notes (#57, `AppendNote`, failures logged only): the holder gets start, builds, the review, the end; the root
  one line per PR's end. A PR's end hides its holder (#59), reason `PR <state>: why`; a failed one stays. Work turns (#61): the root
  per search + review, each step as live text; the holder per PR, with `git fetch --progress` and pynix-review's
  stderr streamed (`commands.streamed`, `SAY_EVERY`; `env` replaces the environment whole). A search with nothing to review notes the
  root once per idle stretch ("No pull request left to review …"): no session works while it waits. `fresh_turns`, `instruction_providers=["skills"]` with `AID_SKILLS_ONLY` = `review-skills/` (not
  `skills/`: the skills plugin lists that to every session), `review.skill_hints` names a diff's guides in the
  prompt, ceiling `READ_TOOLS` (+ `skill`), the judge's plus `submit_review`
  (`@aid.mcptool`, so offered everywhere past a ceiling: the plugin takes it only from the judge of the PR under
  review, `_judging`). Comments checked against `review.diff_lines` (hunk counts, not prefixes: a removed `-- `
  line reads `--- `); refused → the model's retry. No review after a judge turn → again, prompt whole plus
  `NO_REVIEW`, `attempts`. `store.py` (`prreview.db`, schema 3, `MIGRATIONS`; `SCHEMA` runs after them): runs, prs (`step`: what the PR under review does now, `status` `current`), build_reports, angle_reviews (answer, last `Usage`),
  reviews (+ decision columns), each keyed by (run, number, head); `builds` only holds pre-pynix-review rows. An
  interrupted PR redoes all but its stored angles. The `finally` (shielded) stops the PR's sessions (kept: their
  transcripts are the record; their cwd, the worktree, is gone), deletes the worktree, then `git gc --prune=now`.
- `plugins/reverse/` — reverse-engineering investigations, bundled, `autostart` (read, prompt, manage, supervise,
  private); plan `docs/reverse-engineering.md`. `aid investigation start|status|query` (operator only):
  `InvestigationConfig` (name, workspace, goal, model, `machines` name → SSH destination, `private` hosts, supervise)
  → supervisor `<name>` (`SUPERVISOR_TOOLS`) and `<name>.lead` (`lead_spec`: instructions spec, `LEAD_PATTERNS`
  ceiling, `Sandbox(network=False)` so its shell/python write only the workspace, `WORKSPACE_TOOLS` allowed,
  `remote_command` ask, PATH led by `AID_REVERSE_TOOLS/bin`); the goal is the lead's first turn. Evidence
  (`store.py`, `reverse.db` 0600): `record_evidence` kinds observation / inference (needs `supports`) / hypothesis /
  question; artifact = workspace file + sha256, checked by the plugin; `settle_evidence` statuses per kind
  (`SETTLES`); the investigation comes from the caller's `investigation` tag, never from the model. Probes
  (`probes.py`): SSH from the worker (`AID_REVERSE_SSH`, tests fake it), saved to `machines/<machine>/` in the
  workspace; `machine_probe` fixed read commands (`PROBES`), `machine_read`/`machine_list` a `READABLE` path under
  /sys or /proc, `remote_command` anything, asked each time by the spec's mode; machines from the plugin's `machines`
  call, by the caller's investigation. Ghidra (`ghidra_tools.py`): `ghidra_*` tools ask one helper per worker
  (`ghidra_helper.py`, JSON lines; run as `aid-ghidra-python -I -c SOURCE`, so the sandbox's private /tmp and the
  workspace never shadow or hide it), started on first use under `Coding.confine`, project and Ghidra's settings in
  `<workspace>/ghidra/` (Ghidra refuses dot-prefixed project path elements); a program is `<file>-<sha12>`, so the
  same bytes reuse the analysis. Raw images: `language` + `base_address` (`-loader-baseAddr`; "Base Address" is
  ignored silently), `entry` seeded at the lowest address. `nix/reverse-tools.nix` → `AID_REVERSE_TOOLS` (wrapper,
  shell, tests); the helper is outside pyright/pyrefly (pyghidra's own Python).
- `src/aid/slots.py` — model slots: `aid daemon --model-slots HOST=N` caps requests in flight to a model host across
  every session (a self-hosted server's best batch load). The table reaches a worker at launch (`WorkerArgs.model_slots`
  → `AID_MODEL_SLOTS`; none outside a worker); `open_native` wraps a limited host's model in `Slotted`, calling
  `host()` only when the table names hosts: each request (stream, request, compaction)
  holds a slot (`AcquireModelSlot`, FIFO) and releases it in a shielded `finally`, a cancelled wait too. The daemon's
  `ModelSlots` frees a session's slots when its worker exits (waits first, else its own next waiter inherits) and
  refuses a late acquire whose release overtook it (separate connections). Pricing asks the transport
  (`Transport.cache_reads_in_prompt`), never its class: wrappers hide classes.
- `src/aid/backends/` — `acp.py`, `native.py`, `claude_sdk.py`; each implements `base.Backend`. `open_backend` imports the
  one a session runs, and native imports `mcp_client` only with `mcp_servers`: a plain native worker loads neither `acp`
  nor `mcp` (#105, `tests/test_worker_imports.py`; 2.0 → 1.0 s, 142 → 101 MB). Import neither from a shared module.
- `agent/src/aid_agent/attachments.py` — what native requests carry beside text (#66 images, #72 PDFs): `AttachmentPart(media_type,
  sha256, tool_call_id)` follows the UserPromptPart (or the ToolReturnPart) it goes with; `AttachmentStore` =
  `<session dir>/attachments/<sha256>`, format by magic bytes (PNG/JPEG/GIF/WebP, PDF `%PDF-`), caps 5 MB an image,
  `MAX_PDF_BYTES` 20 MB a PDF, `MAX_PROMPT_BYTES` a prompt (`bad_attachment`); `kind_of` → models.dev's kind (`image`,
  `pdf`); `file_name` = sha256 + extension (`EXTENSIONS`). `ModelInfo.attachments` → transports read base64 off the loop
  (`encoded`); no bytes → `attachment_missing`. Wire shapes, all measured (2026-11-13 images, 2026-11-14 PDFs): Chat
  Completions `image_url` / `file` (data URL, filename) in user content, a tool's in a user message after the last tool
  message; Responses `input_image` / `input_file`, a tool's inside its `function_call_output`; Anthropic `image` /
  `document` block, a tool's inside its `tool_result`; Gemini `inlineData` by media type, a tool's in its
  `functionResponse.parts` (beside it as a user part: junk-led answers). `Backend.prompt(text, emit, attachments)`:
  native stores and sends; claude-sdk (#84) stores them too and writes them as `image` / `document` blocks in its
  stream-json user line (`claude_sdk.user_content`, no model gate); ACP `attachments_unsupported`. A fork copies its parent's (`AttachmentStore.take`).
  `Prompt.attachments` (base64; `Session.run/stream(attachments=)`, `aid prompt --attach`): the daemon checks them
  (`attachments.refs`) and records `PromptEntry.attachments` (`AttachmentRef`), the worker decodes them to the backend.
  Before #72 the names said image: stored `part_kind: image` (kept as stored: the resent prefix keeps its bytes),
  transcripts' `images`, the `images/` dir and its upload tables (read, never written), `--image` all still read.
  Gate (`aid_agent.loop.takes(model, inputs, kind)`): a model models.dev lists without the kind in `modalities.input` →
  `attachments_unsupported` before any request; one it does not describe is asked; `Transport.pdfs_as_images`
  (Responses: OpenAI reads PDFs on every image model, models.dev lists none for gpt-5-nano) takes PDFs on image models.
  OpenRouter parses a PDF to text even for a text-only model ($0.002 a page on DeepSeek, measured): left refused.
  Tools: `ToolAttachment(data, text)` (`read` on an image or PDF; a PDF can be ASCII, so checked before decoding) is
  stored after the ToolReturnPart, or the text goes alone with a note ("this model takes no PDFs") where the gate
  refuses. `ToolCall.attachments` on the completed event carries them to the transcript. Live-tested per route
  (`test_an_image_*`, `test_a_pdf`). Web: `GET /api/sessions/{name}/attachments/{sha}` (aid web reads
  `Paths.session_dir` after the daemon answers for the session; content type from the bytes; immutable cache);
  `Attachments.svelte` draws images, links a PDF; Attach or a paste adds files to the next prompt; the CSP has no
  `data:`, so an unsent one shows by name. Limit: the context gauge counts an attachment as its part's few bytes.
  Files APIs (#69, `model.held_files`/`drop_files`; `ModelInfo.inline` / `run(inline=)`: none, base64 always): Anthropic's, Google AI Studio's and OpenAI's own routes (no
  `Provider`; OpenAI: no `api_base` either) upload each attachment once per `upload_scope` (base URL + key), keep sha256
  → `Upload(id, expires)` in `attachments/uploads/<scope>.json` and send the id (Anthropic `FileSource`; Gemini
  `fileData`; Gemini's expire after 48 h, so one within `UPLOAD_MARGIN` goes again; OpenAI `file_id`, purpose `vision`
  an image, `user_data` a PDF, the file name's extension names the format: none → 400). A failed upload goes as base64
  that request; a gone file (Anthropic 404 "File `…` not found", Gemini 403 "access the File … or it may not exist",
  OpenAI 404 "Files [file-…] were not found") drops those ids, uploads again, resends once. aid never deletes uploaded
  files. Chat Completions: base64 always (images by id: refused; aid sends no PDF by id there).
- `models/src/aid_models/wire.py` — aid's own model clients' HTTP (#65): `open_stream` (POST, 2xx or `StatusError` with the body),
  `events` (SSE data), `client` (tests patch it, called `timeout=` by keyword). No model SDK at runtime; each is a
  test dependency for differential tests (`…parse_as_…` in test_model.py and test_google_model.py). Protocol
  modules: `aid_models.gemini`, `aid_models.anthropic_api`, `aid_models.chat_api` (Chat Completions + embeddings: request TypedDicts,
  response models keep unknown fields as `model_extra`), `aid_models.responses_api` (#70). `aid_models.transport.open_model_stream`: open + `max_retries` + naming,
  shared by every client.
- `agent/src/aid_agent/model.py` — the native backend's transports: `AnthropicModel` (Messages API over aid's own client, `aid_models.anthropic_api`: typed core, other
  settings pass through as body fields; native blocks, an `error` event overloaded/api/rate → `ModelUnavailable`,
  `extra_headers` carry betas, automatic caching on; structured output's schema through `anthropic_api.output_schema`,
  the SDK's `transform_schema`: an open object is a 400, #71), `OpenAIChatModel` (Chat Completions, `aid_models.chat_api`; an `error` event after a 200, as OpenRouter sends,
  5xx/429/overload → `ModelUnavailable`, else `model_error`), `OpenAIResponsesModel` (#70, OpenAI's Responses API:
  `store: false`, reasoning replayed sealed as `ThinkingPart` extra `encrypted_content` (`ENCRYPTED`; not `signature`,
  which other wires replay and `prune_history` strips) with an empty summary and no id, a sealed item nothing follows
  dropped; tools `strict: false` (unset = strict, measured); defaults `include` encrypted reasoning and
  `reasoning.summary: auto`, the session's `reasoning` merged over; `error`/`response.failed` codes in
  `responses_api.TRANSIENT` → `ModelUnavailable`; measured facts in the module docstring) and `GoogleModel`
  (Gemini `streamGenerateContent` over aid's own client, no SDK (#65): `aid_models.gemini` types the wire, settings are
  its field names in either spelling, unknown → `bad_model_settings`; `thought_signature` kept as the API's base64
  on the Text/ToolCall part that carried it, Gemini's call id as `google_id` beside aid's; prompt counts include
  cache reads), each taking a
  `Provider` (base URL, key variable, default request settings, headers). A provider's quirks subclass
  `OpenAIChatModel` (`request_settings`, `reasoning`, `usage`, `wire`), never branch in it. `OPENAI_COMPATIBLE`:
  prefixes models.dev gives no URL for, and local servers. `model_settings` (JSON): `ClientSettings`
  (`api_key`, `api_base`/`base_url`, `max_retries`; mistyped → `bad_model_settings`) build the client, the rest goes
  into each request as body fields (`extra_headers`/`extra_body` as the SDKs meant them). `model_for(name, settings)`: the table alone, for direct use.
  `responses_route`: `openai/` (or a bare name) without an `api_base` is the Responses API; with one, Chat Completions
  (another server speaking OpenAI's API, as litellm-style configs name it). A refused key (`rejected_key`: 401;
  Gemini 400 with `API_KEY_INVALID`/`API_KEY_EXPIRED`) → `bad_credentials`, never replayed (#64).
- `src/aid/providers.py` — `resolve(name, catalog.model_providers, session, settings)`, in `open_native`: an
  `aid.ModelProvider` plugin claiming the prefix (async `transport(model)`), else `anthropic/`, else `google/` (`GEMINI_API_KEY`;
  models.dev's id, so prices and lists need no mapping; `gemini/` stays the Chat Completions route, unpriced;
  measured 2026-10-24 on `gemini-3.1-flash-lite`, the cheapest a new key may use (2.5-flash-lite: 404 "no longer
  available to new users", still in models.dev's list): tool loop with signed calls replayed, thinking tokens
  counted, no thought text even with `include_thoughts`), else `responses_route`, else
  `OPENAI_COMPATIBLE`, else a
  models.dev `@ai-sdk/openai-compatible` provider by its `api` and first `env`. `ModelProvider.catalog_id` names a
  plugin's models.dev id where its prefix differs: that id then resolves to an error naming the plugin's prefix, is
  left out of listings, and prices and backfills the plugin's models (`catalog_model`, `price_as`). Providers are
  stateless and built per use in workers; the transport is the backend's to close and price.
- `models/src/aid_models/models_dev.py` — models.dev's catalog (`~/.cache/aid/models.dev.json`, refetched daily, stale kept on
  failure; `AID_MODEL_PRICES` = URL, file or `off`, tests set `off`), typed per provider and model. `prices.py`
  prices from it: the native backend prices each request of a model it resolved from a name (context tiers
  included) into `Usage.cost`, a per-turn amount that summaries add; `session_cost` stays the agent's own total.
- `src/aid/model_lists.py` — `ListModels` (`aid models [PROVIDER]`, page, plugin `read`, agents) answered by
  `python -m aid.model_lists` in a subprocess: providers (plugin, builtin, catalog; whether the key variable is set
  in the daemon's environment) and one provider's models: `ModelProvider.fetch_models` cached a day
  (`~/.cache/aid/models/<provider>.json`, stale kept on failure with `problem`), backfilled from models.dev, else
  models.dev's list. `AID_MODEL_LISTS=off` fetches nothing (tests; they also isolate `XDG_CACHE_HOME`).
- `plugins/deepseek/`, `plugins/openrouter/`, `plugins/opencode/` — bundled model providers. DeepSeek: output-limit
  default, `prompt_cache_hit_tokens`, its keyed `/models`. OpenRouter: `usage.include`, its `reasoning` field, no
  reasoning replay (needs `reasoning_details`), public `/models` priced per token. OpenCode: two gateways, two prefixes and
  keys: Zen `opencode-zen/` (models.dev's `opencode`; `OPENCODE_API_KEY`, public `/zen/v1/models`) and Go
  `opencode-go/` (`OPENCODE_GO_API_KEY`, public `/zen/go/v1/models`); per-model protocol from models.dev's `provider.npm`/`api` (Anthropic Messages, Chat
  Completions; Responses and Gemini models listed `unsupported`, and Zen's free models: Zen serves them to OpenCode
  alone, 403 FreeTierError; aid does not pose as OpenCode). Both send `User-Agent: aid/<version>` and
  `x-opencode-session` (uuid5 of the aid session, `ModelProvider.session`), as Go asks of other agents; Go answers
  400 MissingSessionID without it. A list's `unsupported` marks are fetched with it: a plugin change shows after
  the day's cache. Measured 2026-10-24: Zen answers over both routes (Anthropic Messages with `x-api-key`, Chat
  Completions), priced through models.dev's `opencode`. Live tests (#64): OpenRouter passes (2026-11-13), Go passes
  (2026-11-18; deepseek-v4.1-flash reads images, no PDFs). A plugin
  named like a bundled one in an earlier tier shadows it: the example agent is `examples/deepseek_agent`.
- `NativeSpec.model` (`provider/model`) runs the agent on another model (`session_agent`); the agent's
  `model_settings` follow only within one provider, `NativeSpec.model_settings` go over them. `aid new-py --model`,
  the create form's picker. `SetModel` (op `set_model`; control, page Permissions tab, `aid model`, plugin
  `manage`; never agents, #85) changes a native or claude-sdk spec's model later and records `Lifecycle(model)`:
  a worker whose Hello says `sets_model` (claude-sdk: `set_model` control request before its next turn's user
  line, measured 2.1.346) takes it live; a native worker restarts as for `SetSandbox`; ACP `unsupported`.
- `src/aid/mcp.py` — a spec's `mcp_servers` as ACP `session/new` params and as Claude Code `--mcp-config` JSON,
  plus the built-in `aid` server (`session_servers`). claude-agent-acp restarts its query when `session/load` gets
  servers other than `session/new` did.
- `src/aid/tools.py` — `@aid.mcptool`, a marker attribute; `discovery.discover` collects the marked functions.
  Keep it free of `mcp` imports: every worker and the daemon import it.
- `src/aid/mcp_server.py` — `python -m aid.mcp_server`, the tools as a stdio MCP server. The agent starts it; it
  imports user code, so never the daemon. Native sessions get the same functions in-process as a toolset.
- `src/aid/builtin_tools.py` — aid's own tools, in every session: `send_message`, `list_sessions`.
- Request ids route replies across all clients: the daemon refuses an id in flight (`duplicate_id`); relays and
  plugins never pass a caller's id through unchecked.
- Messages: `SendMessage` → recipient's history + inbox. `Delivery`: `interrupt` (default) or `wait_for_turn`.
  A native turn takes waiting interrupts before each model request after its first (`ReceiveMessages`, wait 0;
  `ARRIVED`, skipped by `open_turn`). A backend that steers (`SteerBackend`, `Hello.steers`: claude-sdk) gets
  them pushed: `_steer` claims under `_Session.dispatch` (one open claim; wakes take it too), sends `Steer`, and
  finishes on Done, releases otherwise; claude-sdk writes them as uuid-stamped `user` lines and reads the prompt
  until every one is terminal (`docs/sdk-backend.md`, 2.1.346). Engine-started turns (#81, `WakingBackend`:
  claude-sdk, when a background task ends): one reader owns stdout per process; a `system init` outside any turn
  makes the worker send `Woke(turn)` (now, or when its turn ends, unless a prompt claimed it first: that prompt
  reads it) and run it as a prompt; the daemon routes it as a wake turn, first entry `Lifecycle(woke)`; a turn
  the daemon holds keeps its place (`_Session.woke` follows it); a `busy` refusal releases its claim. The rest,
  and ACP, get a daemon-started wake turn
  after the running turn; `wait_for_turn` messages always wait for it. A busy session's `ReceiveMessages` claims interrupts only;
  the inbox checkpoint keeps `delivered` seqs past `through`, so out-of-order claims survive a restart. A wake turn has no client (`_Route.client` None).
  `aid.messaging.render_message`: a person's and background reports plain; another session's or a plugin's in
  `<aid-message from kind>` with an untrusted note (never `<system-reminder>`, which Claude reads as its harness).
- Directory moves: `ChangeDirectory` (control, page `/cd`, `aid cd`, plugin `manage`) saves `spec.cwd`, restarts a
  running worker there, records `Lifecycle(moved)`; refused while `busy`. Agents only `RequestDirectory` their own
  session (`change_directory` tool); a person answers (`AnswerDirectory`: page card, `aid cd --approve/--decline`,
  plugin `permissions`) under every permission mode, allow-all included, until the permissions rework. Approved
  mid-turn → applied at turn end, then aid tells the agent (`aid:` sender,
  plain). Continuity measured: Claude Code 2.1.310 resumes across directories (the transcript stays under the old
  project); claude-agent-acp 0.88.0 `session/load`s the same agent session
  in the new cwd and knows it moved; native history is aid's; native turns name `cwd` in metadata. opencode 1.19.4
  keeps the conversation but its tools stay in the session's first directory (unsupported; not worked around).
- Tags: `spec.tags` (`TagKey`/`TagValue`), labels aid never acts on. `SetTags` (control, page, `aid tag`, plugin
  `manage`; never agents) merges, None removes; `SessionInfo.tags`; `aid list` terms (`--tag` too), the page's list filter (a bare
  word also matches part of a name, any case; while set it searches the left-out sessions too, #58).
- Notes: `AppendNote` (op `note`; control, plugin `manage`; never agents) appends `Note(text, by)` to a history: no
  turn, no worker; `by` = the plugin's name, stamped. For drivers to show progress on sessions they never prompt.
- Work turns (#61): `OpenWork(session, title)` → a daemon turn id (`session.turn`, `work_until`); the session lists
  working, `WorkOutput(turn, text)` renews and streams as live output (`_live`, never recorded), prompts get busy,
  `CloseWork` ends it through `_end_turn`; `_expire_work` ends one unrenewed for `WORK_TTL`. Plugin `manage`; not
  page, not agents. Client `Session.work(title)`: renews every `WORK_TTL/4` (never raises), closes bounded.
- Web list (`links.ts`): left out are supervisors, their helpers, and a child with no children (a tab of its
  parent); a child with children of its own is listed, never a tab of its parent.
- User's rule, no exceptions: a working session (`SessionInfo.working`) is never hidden and lists above every idle
  one: daemon (`annotate` gives it no reason, `ordered` sorts it first) and page (`linkedOnly`, `listed`), filter
  or not. A PR's angle sessions at work must be in view.
- Hiding and finding (#59, `session_query.py`, pure): `SessionInfo.hidden` = why lists leave it out: its own reason
  (`SetHidden`, op `hide`: control, page, `aid hide|unhide`, plugin `manage`, an agent its own session only; saved
  as `hidden.txt` in the session dir; cleared by a prompt, compact, start or a message to it), else derived over the
  viewer's set: `linked`, `tab of <parent>`, `stale: unused N days` (stopped, `active_at` older than the daemon's
  `stale_after`, 7 days). `active_at` = newest history entry (notes too; file mtime at load), to the minute: the list
  republishes on each change. `ListSessions` = all, newest activity first, hidden included. `FindSessions` (op
  `find_sessions`; `aid list TERMS`): terms word / `key=value` / `is:hidden|running|working|stopped`; hidden left
  out and counted (`SessionPage.hidden`), shown by `is:hidden` or a word naming one whole; working sessions on
  every first page, matched or not; `limit` + cursor `next`. The page still reads `ListSessions` (next: #59).
- `src/aid/transcript.py` — Claude Code transcript entries → aid events.
- Recording: each turn ends with `Usage` (tokens, models, context, the agent's session cost) before `Output`; each
  worker start records `Started` (agent session id, agent, model) under a turn id of its own. What a turn's tokens
  cover differs per agent: `Usage`'s docstring says how, measured. The web UI must render every `HistoryItem` type:
  an unknown one breaks Chat.
- `usertee` (`aid/usertee.py`, a file run as is, zmq only: no aid import): agents pipe output through it so a person sees what
  `tail` hides. `launcher.install_usertee` writes a shim to `runtime_dir/bin`, first on every worker's PATH (not the
  venv's bin: its `python` would shadow the project's). Frames go to the worker's own socket (`serve_usertee`, `usertee_text`), on
  to the daemon as `Live`, out on the live topic as `LiveChunk`; the daemon keeps `LIVE_LIMIT` of the current turn
  for `GetLive`. Never recorded; fails open (cat). Agents learn of it from `instructions.USERTEE`;
  a native session only when offered an `execute`-kind tool (`environment(runs_programs=)`, from `session_tools`).
- `src/aid/agents.py` — `aid.AgentDefinition` and `aid.InstructionsProvider`, interfaces plugins implement. Never
  import agent plugins in the daemon itself: it asks `aid.catalog` in a subprocess. `AgentDefinition.
  instruction_providers` picks the providers composed for its sessions (the supervisor: none); a spec's overrides.
  Auto-compaction: a native turn whose opening request reaches the gauge (`max_context`) compacts first
  (`AUTO_COMPACT`, recorded `Lifecycle(compacted, auto)` through `CompactionBackend.compacted`); a failed one is
  logged and the turn goes on. Not covered: a single turn that outgrows the window, a context-length 400 from a
  gauge set above the model's window, and a session already past the window (the compaction request overflows too).
  `fresh_turns`: each native turn starts from the instructions alone (engine history cut back before the prompt;
  the transcript keeps every turn), one cached prefix for all.
- `src/aid/env.py` — agent environments, minus the markers of the Claude session that started us.
- `src/aid/client.py` — public API: `aid.connect()`, `Client`, `Session.run/stream`.
- `src/aid/client.py:daemon_call` — what hosted loops await daemon calls through: silence past
  `DAEMON_CALL_TIMEOUT` raises `LoopExit`, so the supervisor restarts into a fresh baseline (`aid plugin run`
  exits with it). Never `SystemExit` in code a hosted plugin runs: asyncio re-raises it out of the event loop and
  the daemon ends.
- `src/aid/drive.py` — for plugins that drive sessions turn by turn (campaign, PR review): `idle`, `ended` (a turn
  that ended on its own), `turn`, `Pacing`. An outage (`OUTAGE` codes) costs no attempt and backs off doubling to
  `outage_max`.
- `src/aid/settle.py` — settled turn ends, platform-agnostic: `Tracker` fed by turn and supervision events,
  `settled_turns` calling back per settled episode. Both chat plugins share it.
- `plugins/supervision/` — supervision, bundled, `autostart` (read, message, prompt, permissions, supervise). Follows each
  supervised session's history (gap-filled), from the last entry before it started: turn ends (`Output`,
  `TurnError`, once per turn) message the supervisor as the supervised session with tail/goals/loop score;
  `loops.py` exact tool-call/cycle suspicions (never cancels); permission routes; stuck episode → attention;
  nudge budget via the `message` hook. Goals in its plugin dir (`goals/<session>.json`, legacy session-dir
  `goals.json` read). `aid.supervisor_tools` (core) call it via `CallPlugin`; it authorizes by `caller`.
  `interrupt` = `Cancel(turn=…)`, the worker rechecks the turn. Daemon keeps only `spec.supervisor` links and
  their validation (`supervision_cycle`); `SetSupervisor` (control, page, `aid supervise`, plugin `manage`; never
  agents) changes one later, and the plugin refollows that session from its newest entry (`SessionInfo.supervisor`).
  State is in memory: a restart starts a fresh episode.
  Permission routes (`ROUTES`): modes `supervisor` (supervisor → person → supervisor) and `ask_supervisor`
  (person → supervisor → person); engines treat both as `ask` (`PermissionMode.waits`) and know no routing; a
  request carries its `mode` (none: the plugin reads the spec). A holder hands on by
  `forward_permission` or silence (`SUPERVISOR_WINDOW`; a person: `supervisor_permission_timeout` / absent); the
  last decides; a handover to a person raises attention, the decision clears it; the worker's
  `permission_timeout` bounds the route (`_worker_bound`). The supervisor answers only routed requests
  (`person_only`). Stored `supervisor_permissions` (gone): the spec's before-validator maps listed `ask` tools to
  `ask_supervisor`, and the daemon writes each spec file back as the model reads it.
  A routed request `aid.readonly` calls a plain read (and offering `allow_once`) gets the single holder `rules`:
  the plugin allows it at once, no model asked (`PermissionDecision.by` plugin `supervision`). Else, with
  `spec.supervisor_classifier` (agent name or `module:attr`; default the bundled `classifier`, `classifier.py`,
  `fresh_turns`, structured `ClassifierVerdict`), allow/reject options and a tool outside `TASK_JUDGED` (`remove`:
  a plan's soundness depends on the task; measured, the classifier allowed one it was told to escalate), holder
  `classifier` comes first: the
  supervisor's session `<supervisor[:52]>.classifier` (parent = supervisor, made on use, remade for another
  classifier, deleted with the supervisor; one request at a time) gets one turn per request. allow/deny answer as
  the plugin (a deny's reason reaches the agent as `aid's supervision check said:`); escalate forwards with the
  reason as note; failure or `CLASSIFIER_WINDOW` hands on silently. Tests' `py_spec` sets it None.
  `decision_classifier` (#104, opt-in: a second host reads each request) = Jev 1.16 on the same instructions; allow needs
  verdict, cause `harmless` and `ALLOW_FROM` to agree (`DecisionVerdict.settled`), `REASONS` words the cause; numbers in
  `classifier.py`: on recorded requests it hands on half of the fine ones, so not the default. Re-measure before changing its
  model, on recorded requests: made-up ones were too easy.
  Rulings (`rulings.py`, `plugin_dir/rulings.db`): every routed request (`rulings`: session, turn, seq, mode, input,
  remove's `plan`, end, allowed, decided_by, said) and its holders (`ruling_steps`: forwarded with note, silent,
  decided, gone); a failed write is logged, never fatal. `query` (`aid.sql.ask`): one read-only statement over
  `rulings` and, with a session, its `removals.db`; a supervisor names only its own sessions and must supervise one,
  and reads `rulings`/`ruling_steps` as temp tables of its own sessions' rows, copied before the question with the
  file detached (`aid.sql.Excerpt`; not views: SQLite flattens a view and names it as reader of a joined raw table,
  so an authorizer leaks); the operator (`aid supervision query`, JSON) any, unscoped.
  Bundled agent `supervisor` (`agent.py`, `deepseek/deepseek-flash`): supervisor tools plus `reference.py`'s
  read-only `man_page` (`man -P cat`, fixed argv, command-shaped names only) and `tldr_page`
  (`AID_TLDR_PAGES`, `nix/tldr-pages.nix`, pinned tldr-pages main); no shell, files or editor by design (User).
- `src/aid/mutes.py` — runtime mutes per chat plugin, on disk beside the registration.
- `src/aid/events.py` — the daemon's PUB socket (`Paths.events`): `[topic, JSON]` for the session list, each
  status, each history entry. The daemon compares state with what it last published after every request,
  worker reply and worker exit (`_publish_changes`); history publishes from `HistoryLog.on_append`. Readers use
  `Client.follow_sessions` / `Session.follow_status` / `Session.follow_history`: subscribe, then fetch the
  baseline, then follow; a jump in seq is fetched. `idle=` yields None on quiet spells (never cancel the
  generator's receive). One SUB socket per follower, closed with it.
- `src/aid/web/` — `aid web`: Starlette on hypercorn, OIDC login (`auth.py`), HTTP for what aid web answers itself
  (`app.py`: files, speech).
- `src/aid/web/zws.py` — the daemon for the page, as ZWS 2.0 (flags byte + body per WebSocket message; bare
  `ZWS2.0`, no mechanism): `/api/zws/control` a DEALER per WebSocket, `/api/zws/events` a SUB (`\x01`/`\x00` + topic).
  Login + Origin gate both. Control admits only `PageRequest` (the allowlist; never `Steer`, `SendMessage`,
  `ReceiveMessages`) and swaps in its own request ids: the daemon routes and names turns by id across
  clients. Page side: `web/src/lib/zws.ts` (socket, PING heartbeat, backoff) and `api.ts` (`call`, `follow*`:
  subscribe, then fetch the baseline, changes that beat it applied after; a dropped request fails, never resent).
- `src/aid/schema.py` — `python -m aid.schema`: JSON Schema of what the page reads (serialization mode: defaults
  required) and sends (validation mode). Committed as `web/src/lib/protocol.schema.json`; `npm run types` in web/
  generates `protocol.ts` from it, which `api.ts` re-exports. Never hand-edit either: `tests/test_schema.py` and the
  web build's `types:check` fail on drift. After changing a model: regenerate both.
- `web/` — the Svelte 5 UI (runes, TypeScript, Vite). `web/default.nix` builds it; `aid web` serves the result
  from `AID_WEB_ASSETS`, which the installed `aid` wrapper sets. Linked sessions (`links.ts`): supervisors and
  sessions under one leave the list (a toggle shows them) and show as tabs in Chat's head of each session they
  watch, badged from `SessionStatus` (cost, `context_used`); the picked tab drives every session tab. Each picked
  session's Chat stays mounted, so several `chat-input`s exist: browser tests select `:visible`.
- `src/aid/sql.py` — apsw (`nix/apsw.nix`, its own SQLite): `Database`, one owner's writes in a worker thread, WAL;
  `ask`, one statement over files attached `mode=ro` under a read-only authorizer (ATTACH/PRAGMA still work on ro
  files), capped in rows, cell size and time (progress handler). `QueryResult` in protocol. `Database.open(setup=)`
  runs on the connection before the schema.
- `src/aid/vectors.py` — vector store (#60): sqlite-vec `vec0` tables in an owner's `Database` (`setup=vectors.load`;
  `AID_SQLITE_VEC` = nixpkgs `sqlite-vec`'s `lib/vec0`: wrapper, shell, tests). Loaded through the C API only: SQL
  `load_extension()` stays off. `VectorTable` (name, dimensions, model, metric, equality-filter `columns`, each
  required on `add`: vec0 refuses NULL) recorded in `vector_tables`; another model or shape → `vector_table_changed`
  until `drop`. `add` = delete + insert (vec0 refuses a known rowid, OR REPLACE too); `nearest` k ≤ `K_LIMIT` 4096,
  brute force (0.1.9 has no ANN index). `ask` attaches such files, but reading a vec0 table there fails (no module).
- `models/src/aid_models/embedding.py` — embedders for it: `Embedder` (`model_name`, `dimensions`, `embed(texts)` → `Embedded`
  vectors/tokens/cost, `host`, `aclose`); `OpenAIEmbedder` = `/v1/embeddings` over aid's own client
  (`encoding_format` float: base64 is not universal; `BATCH` texts a request; 5xx/429/no connection →
  `model_unavailable`; count, length or non-finite mismatch → `bad_embedding`). `providers.embedder(name, providers,
  dimensions=, settings=)`: plugin `ModelProvider.embedder` (default `no_embeddings`), else `google/` →
  `GoogleEmbedder` (Gemini `batchEmbedContents`, `GOOGLE_BATCH` 100, `outputDimensionality`; #68), else
  `OpenAIEmbedder` by an `OPENAI_COMPATIBLE` prefix or `api_base`. Runs in plugins/workers, never the daemon; private
  callers `check_host`. Cost: the provider's (OpenRouter `usage.cost`), else tokens × models.dev input price
  (`prices.input_cost`: OpenAI); `gemini-embedding-001` reports no tokens → None. Live-tested 2026-11-13 (#68):
  OpenRouter, `openai/text-embedding-3-small`, `google/gemini-embedding-2` and `-001`. Current pick (vLLM hosts have
  no memory to spare): `openrouter/qwen/qwen3-embedding-8b`, $0.01/M tokens, 40k context, `dimensions` honoured (1024
  measured, default 4096). No consumer yet (#28).
- `models/src/aid_models/rerank.py` — rerankers (#68): `Reranker.rerank(query, documents, top_n)` → `Reranked` (`Ranked(index,
  score)` best first, tokens, cost). `RerankClient` = `POST <base>/rerank` (Cohere's shape, as OpenRouter serves Voyage
  AI and Cohere); index/count/finite checks → `bad_rerank`. `providers.reranker(name, providers, settings=)`: plugin
  `ModelProvider.reranker` only (default `no_reranker`); OpenRouter's. `model.model_answer`: a whole (non-stream)
  answer with the stream's error sorting, shared with the embedders.
- `models/src/aid_models/decisions.py` — decision models (#101; TypeSafe's Jev, 55 more on OpenRouter): no text, no chat.
  `Decider.decide(state, questions)` → `Decided` (answers by key, tokens, cost); questions `YesNo`, `Choice`, `Score`,
  `Extract` → `Probability`, `Chosen`, `Scored`, `Value`, else `Unanswered` (refused, missing, not one of the options:
  never a no, a gate stays shut). `DecisionsClient` = `POST <base>/decisions`. `providers.decider(name, providers,
  settings=)`: plugin `ModelProvider.decider` only (default `no_decider`); OpenRouter's. Question types differ per host
  (400 → `decision_failed`). OpenRouter's SDK is not used: 228k generated lines, +27 MiB, asyncio (measured).
  Agents on one (#102, `aid_agent.decision.DecisionModel`, a transport over a `Decider`): each field of `output_type` is a
  question (`bool`; `float` 0 to 1 = the probability; `Literal`/enum, option meanings by a union of described
  `Literal`s), its description the text; state = the chat messages. Text output, other fields, tools → `not_decidable`
  unsent, so a session needs `tools=[]` (an instructions spec `fresh_turns` too: `compact`); `Unanswered` → `undecided`, no
  retry. Probabilities stream as a thought. Cost: the provider's (`RequestUsage.cost`), as models.dev lists none. The
  OpenRouter plugin tells them apart by its day-cached list (`ModelEntry.decides`).
- `src/aid/decide.py` — `aid.decision_tools` (#103), opt-in, native only: `decide(questions, paths, glob, texts)` asks
  `AID_DECISION_MODEL` (default Jev; the operator's, never an argument: role model limits do not reach a tool) the same
  yes-or-no or choice questions per item, `AT_ONCE` at a time. `asks`: one permission per call, naming items and model
  (contents go to a second provider). `Coding.decider` (`open_native`; a private session's host checked), `Coding.spend`
  → the turn's `Usage.cost` as each answer lands, so budgets count it. An item that fails is an `error` in its row.
- `src/aid/removals.py` — `remove`'s plans: paths, globs (`glob.translate`, hidden included), regexes (searched),
  excludes and filters (kind, age, git tracked/ignored from two `git ls-files`) → every entry that goes, before
  anyone is asked. A matched directory goes whole (rmtree at execution, whatever it then holds); one holding a kept
  entry stays and its other entries go one by one; patterns never match `.git`. Execution removes the plan's top
  rows only, rechecking kind and parents. Rows in the session dir's `removals.db` (apsw, the worker writes:
  `removal_plans` with the permission `request_id`, `removal_entries` with `top`/`within`/`tracked`/`outcome`,
  `removal_kept`); the request's input is a `RemovalPreview` naming the plan. `preview=True` plans without asking.
- `src/aid/coding.py` — `aid.coding_tools`, a toolset native agents opt into: list, read and `search` (`re` per
  line in the edit thread, no program run: skips `.git`, gitignored paths, binaries, >4 MiB files, long lines;
  stops at `limit` or `SEARCH_SECONDS`), pyedit edits through its
  library (`EditSession`, staged until `apply_edits`; no agent code runs in the worker), and `python` (pyrun
  `run_script` in a child, each command asked under `python`; file reads and writes outside the cwd under
  `python:read` / `python:write` via pyrun's audit-hook guard, `pyrun/src/pyrun/files.py`: async mode only, not
  `sync`/`xonsh`/`in-loop`; quiet for the run store and reads of interpreter paths, /proc, /dev, /sys).
  `NativeSpec.sandbox` runs what the tools start under bwrap (`src/aid/sandbox.py`, `Coding.confine`: the shell's
  bash, `background`, `python` scripts with their run store bound; root read-only, cwd and `writable` bound,
  private /tmp, optional `--unshare-net`); `in-loop` is refused; no working bwrap → the worker refuses to start.
  Unix sockets still connect (nix daemon, aid's sockets). `SetSandbox` (control, page, `aid sandbox`, plugin
  `manage`; never agents) checks bwrap in the daemon, saves the spec, records `Lifecycle(sandboxed)` and restarts a
  running worker, at once when idle, else at turn end (`restart_pending`, `_settle_restart`).
  Results over `SPILL_LIMIT`
  spill to content-addressed files under the session, sent as a stable head plus the path. `compact`
  summarizes the history into a digest through a direct model call. One `Coding` per session, set per
  turn in the `CODING` contextvar; tool errors go back to the model as `ModelRetry`. pyedit is built into the
  set from Lillecarl/pyedit (`nix/pyedit.nix`); its grammars come from `tree-sitter-grammars` (`grammarsByName`).
- `pyrun/` — async process library, a project of its own (own pyproject, `pyrun/default.nix`, tests) to be
  extractable; contract in `pyrun/README.md`. Kills by the PYRUN_SCOPE/PYRUN_ID env marks found in /proc (no
  subreaper, no process-wide state). Check: `cd pyrun && ruff check src tests && pyright && python -m pytest`;
  sandbox: `nix build --file . pyrun-tests`.
- `models/` — `aid-models` (`aid_models`): the model clients as a library: `transport` (provider prefixes, keys,
  `model_answer`/`open_model_stream`, `check_host`), `wire`, `chat_api`, `gemini`, `embedding`, `rerank`, `decisions`, `prices`,
  `models_dev`, `errors.AidError`, and the wire types `anthropic_api`, `responses_api`. Never imports aid; aid and
  pyedit (its index) depend on it. `models/default.nix` for aid's set, `models/package.nix` for a nixpkgs package set.
  Its tests live in `tests/` (test_embedding, test_rerank, test_prices).
- `agent/` — `aid-agent` (`aid_agent`, #75): the agent loop as a library, on aid-models: `loop` (`run`: one turn
  of requests, tool calls, continuations, output and stream retries; the caller owns history, the `Turn`, the cancel
  scope, persistence and compaction; hooks `emit`, `permit` (non-`asks` tools: None runs, text refuses), `receive`;
  `prune_history`, `join_continued`, `interrupted_messages`, `add_cost`, `takes`), `agent` (Agent, Tool, Toolset),
  `model` (transports), `messages`, `attachments`, `events` (TextDelta, ThoughtDelta, ToolCall, Usage, Output, …;
  `aid.protocol` re-exports the same classes). `NativeBackend` wraps `run` with aid's state: `CODING`,
  `Coding.permit`, turn metadata, the gauge, auto-compaction, history.json. Never imports aid (`tests/test_aid_models.py`); pymux-ai
  depends on it. `nix/python-overlay.nix` names aid-models and aid-agent for a nixpkgs Python set (`package.nix`).
  Typed answers (#99, `output.py`): always asked as an object (`Answer`; else wrapped in `output`), validated and
  retried whatever the API does. A schema setting beside tools makes many servers drop the tools and invent the answer
  (measured; vLLM and SGLang issues), so `Transport.native_output(schema, tools)` says where it is safe (Claude, OpenAI's
  Responses, both through OpenRouter; any API without tools; not Gemini 3, which repeats its calls); elsewhere the loop offers `final_answer`
  with `ModelInfo.must_call` (`tool_choice: required`): in the history with its result, never an event, refused beside
  other calls. OpenAI's `strict` form: `aid_models.strict` (measured limits in its docstring), `strict: false` said for
  what it cannot express. OpenRouter: `provider.require_parameters` with a schema.
- `default.nix` — a pyproject.nix set from pyterm's builders (`mkPythonSet`, `mkProject`, its `overlay`);
  `aid/default.nix` — the aid project in it; `nix/` — NixOS and home-manager modules.

## Commands

```sh
nix develop --file . shell --command sh -c 'ruff format src tests plugins && ruff check src tests plugins && pyright'
nix develop --file . shell --command python -m pytest -p no:cacheprovider -n auto  # ~2 min; serial ~10
nix build --file . tests      # the same suite in the sandbox
nix develop --file . shell --command env AID_LIVE_TESTS=1 python -m pytest -p no:cacheprovider -m live tests/test_live.py -n 4
# ^ real servers, paid (~1 cent): a two-turn tool loop per provider route on its cheapest model, priced; a route
#   without its key skips (#64). Run after touching a transport or a provider plugin.
nix run --file . pyrefly -- check   # project mode: files and import roots come from pyrefly.toml
```

The dev shell puts `src/` ahead of the aid its venv carries. Dependencies go in `pyproject.toml`; the set
reads them. Test-only ones go in the `test` extra.

For a focused change, run its test module first, not the entire suite on every edit. Before finishing, expand
coverage to the affected daemon/client/backends. A generated schema change also needs `tests/test_schema.py`
and `npm run types:check` in `web/`. Run code generators in an initialized environment: outer-shell `>` can
truncate an input file before `nix develop` evaluates the repository. Stage generated output outside the repo
or perform generation inside the already initialized shell, then regenerate its dependent types.

UI: `cd web && npm run check && npm run dev` (proxies the API to `aid web` on `AID_WEB_BACKEND`, default
127.0.0.1:8080). After changing `package-lock.json`, update `npmDepsHash` in `web/default.nix`.

## Rules

- Architecture beats velocity. When the quick fix and the right fix diverge, build the right one: a shortcut
  taken once becomes permanent tax at the scale of every session on the daemon, and scale is the whole point.
  Precedents, all slower than the alternative: per-session worker commands ship behind `--allow-worker-command`
  because the command receives worker credentials; history filtering is store-full plus a deterministic send
  policy (monotonic sends keep the prefix cache) instead of mutating stored history or sliding windows; user
  compaction is one daemon op behind CLI, page and tool instead of a web-only hack; schema and web types
  regenerate through the project's own commands, never by hand.
- anyio only. ruff bans `asyncio` and `subprocess` (TID251). The asyncio seam lives inside the `acp` library.
- Worker isolation is a process per session, forked from a forkserver that preloads only the transport
  (`launcher.PRELOAD`, default `zmq.asyncio`). Everything else — aid itself, `acp` — imports fresh
  in each worker, so restarting a worker picks up new code. `NativeSpec.python_path` is prepended per worker,
  but a preloaded module and its dependencies win over it. `aid daemon --preload-module` shares more pages
  copy-on-write, `--no-preload` starts bare.
- Keep workers subinterpreter-ready, for when pydantic-core and pyzmq load in more than one interpreter
  (measured 2026-09 on 3.14.7: both refuse isolated subinterpreters; PyO3 allows one interpreter per process):
  - `worker.main` takes only `str` arguments and mutates no process-wide state (cwd, `os.environ`, signals).
  - Process-wide setup (chdir, environ) lives in `launcher.process_main`.
  - The daemon depends on `Launcher`/`WorkerHandle`, never on multiprocessing.
- ACP `session/update` must be read through the connection observer (`AcpBackend.observe`). The library runs
  `Client.session_update` as separate tasks, which can land after `prompt()` returns.
- Native: an unset `max_requests` explicitly disables the engine's default request cap. Turn cleanup
  persists available new messages and usage on success, failure and cancellation. Compaction owns the old
  history prefix; finalization appends only the run's new messages, never overwrites that prefix. Unanswered
  tool calls are closed as interrupted, not replayed: their effects may already have happened. A model request is
  replayed: a transport's `StreamBroken` (a dropped connection mid-response, `model.BROKEN`) or `ModelUnavailable`
  (refused before answering: no connection, 5xx, 408/409/429, `model.unavailable`) sends it again, `STREAM_RETRIES`
  in a row with backoff (`aid_agent.loop`), its partial response gone from the engine history, kept in the transcript; then the turn
  fails `model_unavailable`. The worker passes an `AidError`'s code through; any other exception is `agent_error`.
- multiprocessing re-imports the parent's `__main__` in each worker: every entry script needs a
  `if __name__ == "__main__":` guard.
- Daemon shutdown: `_stop_all` runs inside the task group; worker watchers are shielded and must see every exit.
- Permission modes: `allow`, `deny`, `ask`, `supervisor`, `ask_supervisor` (the last two route through the
  supervision plugin, above; without a supervisor they are `ask`). Engines branch on `PermissionMode.waits`, never
  on `ask` alone; Claude's rules ask for every waiting mode (`claude_rules`).
- Private sessions (`NativeSpec.private`, `Private.hosts`; docs/audit-campaigns.md): a viewer is cleared if it is the
  operator (control, no agent key), a plugin with `private`, or a private session's agent. `_dispatch` hides private
  sessions from the rest: `ListSessions` filtered, any request naming one (`session`, `to`, `sender`, `supervisor`,
  spec `parent`/`supervisor`, a supervision event's session) → `not_found` (never `forbidden`: names leak repos); a
  private `CreateSession` → `forbidden`. Always: a private sender messages only private recipients; a private caller
  calls only `private` plugins; message hooks of other plugins are skipped for private traffic; parent and child match
  in privacy (`_create`); a private session's supervisor is private (`_check_supervisor`). Events: `_publish` sends a
  session topic to the open plugin PUBs only if the session is known and open (unknown = private); the full list on
  operator + private PUBs, `OPEN_SESSIONS` (the open list) on the open PUBs as `sessions/`. A plugin client follows one
  events socket, chosen by its grants (`plugin.json`, or the hosted class's); the private ZAP domain wants `read` +
  `private`. Worker: `open_native` refuses to start unless `check_host` finds the model's client host
  (`Hosted.host(settings)`: OpenAI/Anthropic `base_url`, google-genai's `_http_options`) in `hosts`; a model naming no
  host is refused (test models say `model.test`). Not covered: a same-user process (a non-private session with a
  shell) can open control.sock or read the state dir (Lillecarl/aid#4, #44). `aid new-py --private HOST`.
- Tenants (aid#90, `aid/tenancy.py` pure, docs/multitenancy.md): `Principal(user, groups)` arrives only on control.sock
  as an extra frame `[principal, request]` (never a request field: the page cannot claim one); aid web sends it for
  every relayed request (`Client.acting_for`). No frame = operator. `spec.owner` stamped in `_owned`: parent's owner
  for a child (any sender), else the principal's, else as the operator/plugin sent it. `aid daemon --policy TOML`
  (roles: `grants` own, `others`, `limits`; bindings by user/group); no policy = every principal is the operator.
  `_dispatch`: `_access` (person by roles, agent as its session's owner, plugins/operator unrestricted),
  `_tenant_check` (`tenancy.refusal` by `OPS` scope + `PERSON_NEEDS`; any named session not readable → `not_found`),
  lists filtered, `GetAccess` (op `access`). Limits (`spec_problems`): engines, models, `confined` (native, sandbox,
  cwd/writable in roots, `CONFINED_FIELDS` allowlist on a person's create), `max_sessions`; rechecked by `_keep_limits`
  on SetSandbox/SetModel/cd/approved cd from restricted senders; `monthly_budget` (USD): `spend.json` per owner and
  month from each owned session's `Usage.cost` (`agent` None only: relays are counted where they ran), prompts
  refused `budget_spent`, wakes wait; `Access.budget/spent`, page header. `SetOwner` (op `owner`, `aid owner`,
  operator only) moves a session tree. `Invocation.owner` / `plugins.CALL_OWNER`: who a plugin call acts for.
  A principal clears no private session. aid web:
  events relay `Visible` filters output (list + session topics), HTTP via `acting_for`, `/api/dirs` inside roots.
  Not a wall: a confined session's bwrap shell reads every session dir, connects control.sock (= operator) and
  inherits the worker env with model keys (measured 2026-12-16; #93, deferred by User for VMs/pods per agent).
  Open: #95 names, #96 chat bridges per tenant, #97 identity.
- Tool ceiling (Lillecarl/aid#50): `NativeSpec.tools`, regexes fullmatched against tool names
  (`offers`); the backend never offers a tool none matches, aid's and plugins' included, so a call to one is an
  unknown tool. Above modes, not one of them: `deny` still offers. Set at creation (`aid new-py --tool`, the create
  form's Tools, one regex per line); forks inherit it; agents never set it. Native only: other engines lack the
  field until each enforces it (Claude: `--tools` needs its built-in names; ACP: refuse).
  Spec as the agent: `NativeSpec.instructions`, a third source beside `agent`/`target`, requires `model` and
  `tools`; `open_native` builds `Agent(model, instructions, [coding_tools, decision_tools, supervisor_tools])` plus aid's toolset, so the ceiling
  picks from every named tool and `tools=[]` offers none but `SELF_TOOLS` (`compact`, User's rule: it may always
  compact itself before the gauge forces it; not with `fresh_turns`, which keeps no history). `spec.runs` names it "instructions" (`Started.agent`,
  `SessionStatus.runs`). `aid new-py NAME --instructions[-file] … --model … --tool …`; the form's agent choice
  "none". Agents spawn such specs through `plugins/spawn/`, attenuated by `aid.spawn.child_spec` (pure).
- Native tool permissions: a mode per tool name. `NativeSpec.tool_permissions` overrides; unset, a `Tool.asks`
  tool (python, shell, background, monitor, apply_edits, remove, ask_user: they permit inside, with their own titles;
  `remove` deletes at once from a plan, below)
  follows `permission`, any other is allowed. The loop gates every non-`asks` call through `Coding.permit`, so
  `*` hooks cover all tools. The worker lists its tools in `Hello` (`SessionTool`: name, group by module,
  asks); the daemon keeps them in `tools.json` and shows `SessionStatus.tools` with the spec's modes.
  `SetPermissions` (control, page, `aid permissions`, plugin `permissions`; never agents) writes the spec under
  `spec_lock`, then the running worker applies it to its next permit. claude-sdk: `ClaudeSdkSpec.tool_permissions`
  become Claude Code's own rules per prompt: deny as `--disallowedTools` (drops the tool from the model's list; a
  change restarts the process), allow and ask as `live_rules` sent by `apply_flag_settings` before the turn's user
  line, no restart (#85; refused → `sdk_failed`, unsent; a rule in argv cannot be taken back live, so none goes
  there). An unset tool follows Claude's defaults (`ToolMode.mode` None), and what Claude asks comes as `can_use_tool` only with `--permission-prompt-tool stdio` (2.1.310).
  AskUserQuestion (#82) is a form: `PermissionRequest.questions`, no options, answered by `AnswerPermission.answers`
  (question text → `QuestionAnswer` picks + words; `answers_problem` checks it in daemon and worker; page form,
  `aid answer --answer N=VALUE`, supervisor `answers`) → allow + `updatedInput.answers`; else a deny saying why
  (`docs/sdk-backend.md`). Usage (#83): a turn's spend = growth of `result.modelUsage` session totals (subagents
  in; `--resume` keeps them), baseline `claude-usage.json`; no baseline → tokens/cost None. Rewind (#86, op `rewind`;
  control, page "Rewind here" on a turn end, `aid rewind`, plugin `manage`; never agents; refused while busy): the
  daemon takes the turn's `Output.anchor` (claude-sdk: its last main-thread assistant uuid; other engines None →
  `unsupported`), the worker's `RewindBackend.rewind` writes `claude-resume-at` and ends the process, the next
  resumes the same Claude session with `--resume-session-at` (removed at its first `system init`); then the daemon
  appends `Lifecycle(rewound, detail=turn)`. History only grows: the page dims the rows between that turn and the
  mark. Plan mode (#87, `ClaudeSdkSpec.plan`; `SetPlan` op `plan`: control, page "Plan first", `aid plan`, plugin
  `manage`; never agents; `Lifecycle(planning)`, `SessionStatus.plan`): `set_permission_mode` before a turn's user
  line while `_Claude.mode` differs (None after an approved plan: Claude left plan mode itself); `ExitPlanMode` →
  `PermissionRequest.plan` card (`PLAN_OPTIONS`) that waits even under `allow` unless `tool_permissions` names it;
  refused → deny carrying the person's `text`, Claude keeps planning. MCP (#88, `McpBackend`): `GetMcpStatus` (op
  `mcp_status`, plugin `read`) and `ReconnectMcp` (op `mcp_reconnect`, plugin `manage`; page Status tab, `aid mcp`)
  go to the worker as a task; claude-sdk asks only a running process (else `McpServers(running=False)`, never
  starts one) and keeps name/status/error/tool names, never `config` (commands, headers); refused → `mcp_failed`.
  Leftover processes (`&`/`setsid`/`nohup` children outlive Claude) are measured, not cleaned (User 2026-12-14;
  `docs/sdk-backend.md`). Native MCP client (#91, `aid/mcp_client.py`, worker only: imports `mcp`):
  `NativeSpec.mcp_servers` (private specs refuse them), `open_native` connects each before the tool set
  forms (one task per server, `CONNECT_TIMEOUT`; failed/hung → session runs, server `failed`), tools
  `mcp__<server>__<tool>` (`Tool.parameters` = raw schema, unchecked; non-`[A-Za-z0-9_-]` → `_`), fixed
  at start; unnamed ones follow `permission` (in `Coding.asking`, gated by the loop; User 2026-12-15);
  `tool_permissions` key `mcp__<server>` covers a server (`spec.named_mode`, all engines). stdio under
  `bwrap_argv` when sandboxed, `mode="legacy"`; http via httpx2 headers; SSE `unsupported`. Closed
  connection (`CONNECTION_CLOSED`) on a call or status (status relists tools) → `failed` until
  `mcp_reconnect`. `McpServer.channel` (`--channel`): `notifications/claude/channel` from a server that
  declares `claude/channel` → `ChannelMessage` → message from `channel:<server>` (`<channel>` block as
  Claude wraps it). Native only: ACP/claude-sdk specs refuse `channel` (`EngineMcpServers`; Claude `-p`
  hears no server aid names, 2.1.347 measured, `docs/channels.md`). Its tools come from each
  prompt's `system init`; the worker sends `ToolsReported` before the prompt's reply when
  they change. ACP lists no tools: the daemon learns each name from a `PermissionRequest`
  (`_learn_tool`, `tool_group` in spec.py, no `acp` import in the daemon) and `AcpSpec.mode_for` answers it,
  changed live through the worker. aid answers only what the agent asks.
  The page's Permissions tab is the only place a person sets modes; the create form sends `ask`.
- ACP permission requests: `AcpSpec.permission` allow/deny answers at once; `ask` waits for `AnswerPermission` (web
  card, `aid answer`), refused after `permission_timeout`. The worker's `_Client` emits `PermissionRequest` and
  `PermissionDecision` into the running prompt's events, whatever the mode; the daemon keeps the pending ones in
  `SessionStatus.permissions`. Turn cancel/end answers pending ones `cancelled` (ACP requires it). Requests only
  come mid-prompt; outside one, `ask` falls back to deny.
- claude-sdk depends on Claude Code's stream-json, which is not a stable API. `claude_sdk.py`, `transcript.py` and
  `docs/sdk-backend.md` say what was measured, on which version; re-measure before changing them.
- Turn text and thinking reach every watcher on `session/<name>/stream/` (`StreamChunk`), published after the
  recorder took the delta, so a block's history entry precedes the next block's first delta; Chat shows chunks of
  turns it did not send as unrecorded rows and drops them on each recorded entry (one events socket keeps order).
- Web live views stream only while their tab is mounted: status, list and history by `api.follow*` (the events
  WebSocket stays open on a hidden browser tab, User 2026-11-22: the window title, `links.windowTitle` set by App
  alone, shows a waiting session there). The CSP stays `default-src 'self'`: do not add inline allowances.
- Web: a session runs commands on the host, so login needs a verified email on the allowlist; every WebSocket checks
  the Origin (it carries no CSRF header), and a mutating HTTP request (logout) needs the CSRF header. The CSP forbids inline script; agent output is text, never HTML.
  Markdown goes through marked's lexer into Svelte elements (`Markdown.svelte`), never `{@html}`.
- CodeMirror (`CodeView.svelte`) must live in a shadow root: on a document style-mod adds a style element,
  which the CSP refuses; in a shadow root it adopts a constructed stylesheet.
- Colours: `aid web --theme pygments:<name>|base16:<name>`, pymux's spelling, served as `/theme.css`
  (`web/theme.py`): page variables from pymux's roles, code as Pygments short token classes under `.hl`.
  Components use the variables (`--bad`, `--muted`, …), never literal colours.
- Highlighting: `/file` carries `highlights`, tree-sitter spans (`web/highlight.py`) as UTF-16 offsets and Pygments
  classes. Grammars: `nix/tree-sitter-grammars.nix` → `AID_TREE_SITTER_GRAMMARS` (wrapper, shell, tests). Same node:
  the later pattern wins, as tree-sitter-highlight does. Unknown capture names fall back by prefix (`CLASSES`).
  A grammar's `injections.scm` (packaged where upstream ships one; js's for ts/tsx) adds layers drawn over the host,
  their plain text keeping its class: language by `#set!` or the captured text (a Nix `/* bash */` comment),
  `injection.combined` one parse per pattern, `INJECTION_DEPTH` deep; unknown languages skipped.
  Measured 2026-10-25: 0.7 MiB of Python 0.6 s; 1 MiB of Nix 4.4 s, 3.3 s of it the injections query (upstream's
  builder patterns, their structure, not `#match?`). The chat's code (`Code.svelte`: fenced blocks by tag, shell
  commands as bash, tool arguments by key or by the call's `path`, a numbered output of a one-path call as that file
  with the numbers in a gutter: `tools.numbered`) POSTs to `/api/highlight` (CSRF header, 256 Ki
  chars): a grammar by name or file type, else Pygments' lexer (`highlight.highlight`), else plain. The page caches
  answers and waits for a streaming block to settle.
- `/api/sessions/{name}/files` and `/file` (`web/files.py`) read the session cwd in aid web itself; every path
  must resolve inside it.
