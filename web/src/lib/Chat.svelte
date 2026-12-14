<script lang="ts">
  import { onMount, type Snippet, tick } from "svelte";
  import { SvelteSet } from "svelte/reactivity";
  import * as api from "./api";
  import type {
    AttachmentRef,
    DirectoryRequest,
    HistoryEntry,
    HistoryItem,
    Lifecycle,
    LiveChunk,
    PermissionDecision,
    PermissionRequest,
    QueuedMessage,
    SessionEvent,
  } from "./api";
  import Attachments from "./Attachments.svelte";
  import { Dictation } from "./dictation";
  import { editLine } from "./lineedit";
  import Markdown from "./Markdown.svelte";
  import PermissionCard from "./PermissionCard.svelte";
  import ToolCard from "./ToolCard.svelte";
  import { merge, type Tool, toolOf } from "./tools";
  import { startedLine, usageLine } from "./usage";

  interface Props {
    name: string;
    onchange: () => void | Promise<void>;
    ondeleted: () => void | Promise<void>;
    /** Tabs for the sessions linked to this one, at the start of the head row. */
    linked?: Snippet;
    /** A fork of this session was made (/fork, /btw): show it. */
    onfork?: (name: string) => void;
  }

  type Kind = "user" | "message" | "assistant" | "thought" | "summary" | "tool" | "permission" | "meta" | "error" | "help";
  const LIFECYCLE: Record<Lifecycle["event"], string> = {
    compacted: "Context compacted",
    cleared: "Context cleared: a new session follows",
    ended: "Claude exited",
    model: "Model changed",
    moved: "Working directory changed",
    planning: "Plan mode",
    rewound: "Went back to an earlier turn: the dimmed turns above no longer count",
    sandboxed: "Sandbox changed",
    supervised: "Supervisor changed",
    woke: "Claude started a turn by itself",
  };
  type Permission = { request: PermissionRequest; decision: PermissionDecision | null };
  /** One entry of the log. `seq` is set for rows read from history; rows of a turn still streaming lack it. A
   * tool call is one row, which later updates of the same call change; so is a permission request and its
   * decision. `local` marks rows the page synthesized that history will never contain (slash output, errors):
   * reconcile keeps those and swaps the rest for what history recorded. */
  type Row = {
    key: string;
    seq?: number;
    kind: Kind;
    text: string;
    tool?: Tool;
    permission?: Permission;
    local?: boolean;
    /** A prompt's attachments, served by aid web from the session's store by sha256. */
    attachments?: AttachmentRef[];
    /** The history turn the row belongs to; rows of a turn still streaming lack it. */
    turn?: string;
    /** On a turn's end: the engine can go back there (`Output.anchor`), so the row offers a rewind. */
    rewindable?: boolean;
    /** On a rewind's mark: the turn it went back to. The rows between that turn and the mark no longer count. */
    rewoundTo?: string;
  };

  const PAGE = 100;
  const EDGE_PX = 200;
  /** Lines of `usertee` output the live block keeps; the daemon holds its own newest 64K characters. */
  const LIVE_LINES = 2000;
  const WINDOW_KEY = "aid.historyWindow";
  const THINKING_KEY = "aid.thinking";
  const MIDTURN_KEY = "aid.midturn";
  const TOOLS_KEY = "aid.tools";

  let { name, onchange, ondeleted, linked, onfork }: Props = $props();

  // How many rows the page keeps; the rest stay on the server and come back on scroll.
  let windowSize = $state(Number(localStorage.getItem(WINDOW_KEY)) || 300);
  $effect(() => localStorage.setItem(WINDOW_KEY, String(windowSize)));

  // Thinking visibility: live stays open while a thought streams and collapses when the turn records it;
  // collapsed keeps every thought shut.
  let thinking = $state(localStorage.getItem(THINKING_KEY) ?? "live");
  /** Text rows a person folded to their first line, by row key: survives the window loading and dropping rows. */
  const folded = new SvelteSet<string>();
  const FOLDABLE: ReadonlySet<Kind> = new Set(["assistant", "user", "message", "error"]);

  function toggleFold(key: string): void {
    if (!folded.delete(key)) folded.add(key);
  }

  /** Every text row to its first line and every box shut; boxes open again one at a time. */
  function foldAll(): void {
    for (const row of rows) if (FOLDABLE.has(row.kind)) folded.add(row.key);
    log?.querySelectorAll("details[open]").forEach((d) => ((d as HTMLDetailsElement).open = false));
  }
  $effect(() => localStorage.setItem(THINKING_KEY, thinking));

  /** What Enter does with text while a turn runs; Ctrl/Cmd+Enter does the other. */
  let midturnDefault = $state<"queue" | "steer">(localStorage.getItem(MIDTURN_KEY) === "queue" ? "queue" : "steer");
  $effect(() => localStorage.setItem(MIDTURN_KEY, midturnDefault));
  /** Tool calls: a run of them folded into one summary line, or each on its own. */
  let toolView = $state<"grouped" | "each">(localStorage.getItem(TOOLS_KEY) === "each" ? "each" : "grouped");
  $effect(() => localStorage.setItem(TOOLS_KEY, toolView));

  let rows: Row[] = $state([]);
  let hasOlder = $state(false);
  let hasNewer = $state(false);
  let loading = $state(false);
  let text = $state("");
  let busy = $state(false);
  // From this page's prompt until its rows are swapped for history (Lillecarl/aid#53): the turn's own stream
  // chunks, arriving late on the events socket after its reply ended `busy`, would show its answer twice.
  let settling = false;
  let log: HTMLDivElement | undefined = $state();
  let liveCount = 0;
  // What the agent pipes through `usertee` while a turn runs: shown live, never recorded, gone when the turn ends.
  let live = $state<LiveChunk | null>(null);
  let livePre: HTMLPreElement | undefined = $state();
  /** A turn runs, whoever started it: the status's `busy` or `working`. */
  let running = $state(false);
  const turnRuns = $derived(busy || running);
  /** Messages the session has not read yet, from its status: shown below the log, not where history put them. */
  let queued = $state<QueuedMessage[]>([]);
  const queuedSeqs = $derived(new Set(queued.map((q) => q.seq)));
  /** Seqs of messages their sender took back (`withdrawn` history entries). */
  const withdrawn = new SvelteSet<number>();
  /** Whether a running turn takes a message between its steps: native and interactive Claude do; claude-sdk and
   * ACP read it only after the turn, so Steer would be Queue under another name. */
  let steers = $state(false);
  /** The session this one was forked from or works for: Add to chat sends there. */
  let parent = $state<string | null>(null);

  async function teed(chunk: LiveChunk): Promise<void> {
    if (!chunk.text) return;
    // Each box follows its own bottom: the log, and the live block's own scroll area, kept at the end while it is
    // there and left alone once the person scrolls up in it.
    if (live === null || live.turn !== chunk.turn) livePinned = true; // Each turn's block starts at its end.
    const followPre = livePinned;
    const text = live !== null && live.turn === chunk.turn ? live.text + chunk.text : chunk.text;
    const lines = text.split("\n");
    live = { turn: chunk.turn, text: lines.length > LIVE_LINES ? lines.slice(-LIVE_LINES).join("\n") : text };
    await tick();
    if (followPre && livePre) {
      livePre.scrollTop = livePre.scrollHeight;
      liveLastTop = livePre.scrollTop;
    }
    void follow();
  }

  // Pinned: the log keeps to its end as rows arrive. Any scroll up unpins it at once, however small: a distance
  // threshold pulled a slow scroll back on every chunk. Reaching the end again, or the jump button, pins it.
  let pinned = $state(true);
  let lastTop = 0;
  let livePinned = true;
  let liveLastTop = 0;
  const PIN_PX = 4;
  const atEnd = (el: HTMLElement): boolean => el.scrollHeight - el.scrollTop - el.clientHeight <= PIN_PX;

  function onlivescroll(): void {
    if (!livePre) return;
    if (atEnd(livePre)) livePinned = true;
    else if (livePre.scrollTop < liveLastTop) livePinned = false;
    liveLastTop = livePre.scrollTop;
  }

  /** A wheel turned up unpins before its scroll event lands: a row arriving between the two would pull it back. */
  function onwheel(event: WheelEvent): void {
    if (event.deltaY < 0) pinned = false;
  }

  /** The end, with `lastTop` noted now: a person's scroll in the same frame coalesces into one scroll event, which
   * must still read as a move up. */
  function toEnd(): void {
    if (!log) return;
    log.scrollTo({ top: log.scrollHeight });
    lastTop = log.scrollTop;
  }

  async function follow(): Promise<void> {
    if (!pinned) return;
    await tick();
    if (pinned) toEnd();
  }

  async function jumpToEnd(): Promise<void> {
    if (hasNewer) await loadLatest();
    else await toBottom();
  }

  function rowsOf(item: HistoryItem, key: string, seq?: number, turn?: string): Row[] {
    const row = (kind: Kind, text: string): Row => ({ key, seq, kind, text, turn });
    switch (item.type) {
      case "prompt":
        return [{ ...row("user", item.text), attachments: item.attachments }];
      case "message":
        return [row("message", `From ${item.sender ?? "a person"}: ${item.text}`)];
      case "text":
        return [row("assistant", item.text)];
      case "thought":
        return [row("thought", item.text)];
      case "tool_call":
        return [{ ...row("tool", ""), tool: toolOf(item) }];
      case "output": {
        const typed = item.output !== null && typeof item.output !== "string";
        const meta = { ...row("meta", `[${item.stop_reason}]`), rewindable: !!item.anchor && turn !== undefined };
        return typed ? [row("assistant", JSON.stringify(item.output, null, 2)), { ...meta, key: `${key}m` }] : [meta];
      }
      case "error":
        return [row("error", `${item.code}: ${item.message}`)];
      case "usage":
        return [row("meta", usageLine(item))];
      case "started":
        return [row("meta", startedLine(item))];
      case "permission_request":
        return [{ ...row("permission", ""), permission: { request: item, decision: null } }];
      case "permission_decision":
        // Its request is outside the rows loaded.
        return [row("meta", `permission ${item.option_id ?? "cancelled"} (${item.plugin ?? item.by})`)];
      case "lifecycle": {
        if (item.event === "rewound") return [{ ...row("meta", LIFECYCLE.rewound), rewoundTo: item.detail ?? undefined }];
        const line = row("meta", LIFECYCLE[item.event] + (item.detail ? ` (${item.detail})` : ""));
        return item.summary ? [line, { ...row("summary", item.summary), key: `${key}s` }] : [line];
      }
      case "remote_control":
        return [row("assistant", `[Open remote session](${item.session_url})`)];
      case "note":
        return [row("message", `Note from ${item.by ?? "the operator"}: ${item.text}`)];
      case "withdrawn":
        return []; // `append` marks its message.
    }
  }

  /** Add an item's rows to `into`: text and thought deltas join the row before them, and a tool call's update
   * changes the row of its call. */
  function append(into: Row[], item: HistoryItem, key: string, seq?: number, turn?: string): void {
    const last = into.at(-1);
    if ((item.type === "text" || item.type === "thought") && seq === undefined && last?.seq === undefined) {
      const kind = item.type === "text" ? "assistant" : "thought";
      if (last?.kind === kind) {
        last.text += item.text;
        return;
      }
    }
    if (item.type === "tool_call") {
      const call = into.findLast((r) => r.tool?.id === item.tool_call_id)?.tool;
      if (call) {
        merge(call, item);
        return;
      }
    }
    if (item.type === "withdrawn") {
      withdrawn.add(item.seq);
      return;
    }
    if (item.type === "permission_decision") {
      const asked = into.findLast((r) => r.permission?.request.request_id === item.request_id)?.permission;
      if (asked) {
        asked.decision = item;
        return;
      }
    }
    into.push(...rowsOf(item, key, seq, turn));
  }

  /** Turns history shows ended: a stream chunk of one arrives late on the events socket, after its turn's rows. */
  const endedTurns = new Set<string>();

  function fromHistory(entries: HistoryEntry[]): Row[] {
    const out: Row[] = [];
    for (const e of entries) {
      if (e.item.type === "output" || e.item.type === "error") endedTurns.add(e.turn);
      append(out, e.item, `h${e.seq}`, e.seq, e.turn);
    }
    return out;
  }

  const firstSeq = (): number | undefined => rows.find((r) => r.seq !== undefined)?.seq;
  const nearBottom = (): boolean => !log || log.scrollHeight - log.scrollTop - log.clientHeight < EDGE_PX;

  /** Box rows share a flex row: tool cards, summaries and permission cards. Text and thought rows break the
   * run: an agent message and its thinking each start a fresh row. */
  function flows(row: Row): boolean {
    return row.tool !== undefined || row.permission !== undefined || row.kind === "summary";
  }

  type FlowGroup = { flow: true; rows: Row[] } | { flow: false; row: Row };

  /** Consecutive box rows grouped for one flex row each; every text row stands alone and breaks the run. */
  const groups = $derived.by((): FlowGroup[] => {
    const out: FlowGroup[] = [];
    for (const row of rows) {
      if (row.seq !== undefined && queuedSeqs.has(row.seq)) continue;
      const last = out.at(-1);
      if (flows(row) && last?.flow === true) last.rows.push(row);
      else if (flows(row)) out.push({ flow: true, rows: [row] });
      else out.push({ flow: false, row });
    }
    return out;
  });

  const TOOL_VERBS: Record<string, [string, string]> = {
    execute: ["ran a command", "ran N commands"],
    read: ["read a file", "read N files"],
    edit: ["edited a file", "edited N files"],
    delete: ["deleted a file", "deleted N files"],
    move: ["moved a file", "moved N files"],
    search: ["searched once", "searched N times"],
    fetch: ["fetched a page", "fetched N pages"],
  };

  /** One line for a run of tool calls, as "Ran 2 commands, read 3 files". */
  function toolSummary(group: Row[]): string {
    const counts = new Map<string, number>();
    for (const row of group) {
      if (!row.tool) continue;
      const kind = row.tool.kind !== null && row.tool.kind in TOOL_VERBS ? row.tool.kind : "other";
      counts.set(kind, (counts.get(kind) ?? 0) + 1);
    }
    const parts = [...counts].map(([kind, n]) => {
      const [one, many] = TOOL_VERBS[kind] ?? ["made another call", "made N other calls"];
      return n === 1 ? one : many.replace("N", String(n));
    });
    const line = parts.join(", ");
    return line.charAt(0).toUpperCase() + line.slice(1);
  }

  /** A run folds when it has two calls or more, all completed, and no request waits on a person: a running call,
   * a failure and a question stay in view. */
  function folds(group: Row[]): boolean {
    if (toolView !== "grouped" || group.filter((r) => r.tool).length < 2) return false;
    return !group.some(
      (r) =>
        (r.permission !== undefined && r.permission.decision === null) ||
        (r.tool !== undefined && r.tool.status !== "completed"),
    );
  }

  /** Keep the view where it is while rows are added or removed above it. */
  async function keepingPosition(change: () => void): Promise<void> {
    const before = log ? log.scrollHeight - log.scrollTop : 0;
    change();
    await tick();
    if (log) log.scrollTop = log.scrollHeight - before;
  }

  async function toBottom(): Promise<void> {
    pinned = true;
    await tick();
    toEnd();
  }

  function trimTop(): void {
    if (rows.length > windowSize) {
      rows = rows.slice(rows.length - windowSize);
      hasOlder = true;
    }
  }

  async function guard(load: () => Promise<void>): Promise<void> {
    if (loading) return;
    loading = true;
    try {
      await load();
    } catch (e) {
      rows.push({ key: `e${Date.now()}`, kind: "error", local: true, text: e instanceof Error ? e.message : String(e) });
    } finally {
      loading = false;
    }
    if (behind && !busy && !hasNewer) await reconcile().catch(() => undefined);
  }

  /** The newest history entry the rows hold. Not the last row's seq: a tool call's updates join its first row. */
  let newest = -1;
  /** An entry arrived while the rows could not take it: fetch it once they can. */
  let behind = false;
  let catchingUp = false;

  const loadLatest = () =>
    guard(async () => {
      const page = await api.history(name, { limit: Math.min(PAGE, windowSize) });
      // Keep what the page made meanwhile (slash output typed before the page arrived): history never holds it.
      // Nor yet the rows of this page's own turn, if one runs: its `reconcile` swaps them for their entries.
      rows = [...fromHistory(page.entries), ...rows.filter((r) => r.local || (settling && r.seq === undefined))];
      newest = page.entries.at(-1)?.seq ?? -1;
      hasOlder = page.has_older;
      hasNewer = false;
      await toBottom();
    });

  const loadOlder = () =>
    guard(async () => {
      const before = firstSeq();
      if (before === undefined) return;
      const page = await api.history(name, { before, limit: PAGE });
      await keepingPosition(() => {
        rows = [...fromHistory(page.entries), ...rows];
        hasOlder = page.has_older;
      });
      if (rows.length > windowSize) {
        rows = rows.slice(0, windowSize);
        hasNewer = true;
      }
    });

  const loadNewer = () =>
    guard(async () => {
      const page = await api.history(name, { after: newest, limit: PAGE });
      rows = [...rows, ...fromHistory(page.entries.filter((e) => e.seq > newest))];
      newest = Math.max(newest, page.entries.at(-1)?.seq ?? newest);
      hasNewer = page.has_newer;
      await keepingPosition(trimTop);
    });

  /** An entry the history stream sent: a turn this page did not send, such as a wake. */
  function arrived(entry: HistoryEntry): void {
    if (entry.seq <= newest || hasNewer) return; // Seen already, or the rows end before it: scrolling fetches it.
    if (busy || loading || catchingUp || entry.seq !== newest + 1) {
      // This page's own turn is streaming, a page is loading, or entries before this one are not here yet: fetch
      // what is missing in order, never skip ahead of it.
      behind = true;
      if (!busy && !loading) void reconcile().catch(() => undefined);
      return;
    }
    newest = entry.seq;
    if (entry.item.type === "output" || entry.item.type === "error") endedTurns.add(entry.turn);
    // A recorded entry ends the block the stream topic was showing: history has it joined, or the next event closed
    // it. Both arrive on one socket, in the order the daemon published them.
    rows = rows.filter((r) => r.seq !== undefined || r.local);
    append(rows, entry.item, `h${entry.seq}`, entry.seq, entry.turn);
    trimTop();
    void follow();
  }

  function onscroll(): void {
    if (!log) return;
    if (atEnd(log)) pinned = !hasNewer;
    else if (log.scrollTop < lastTop) pinned = false;
    lastTop = log.scrollTop;
    if (loading) return;
    if (log.scrollTop < EDGE_PX && hasOlder) void loadOlder();
    else if (nearBottom() && hasNewer) void loadNewer();
  }

  function apply(event: SessionEvent): void {
    append(rows, event, `l${liveCount++}`);
    trimTop();
    void follow();
  }

  /** Swap the streamed rows for the entries history recorded, which carry their seq, and fetch any the history
   * stream sent while the rows could not take them. Rows the page synthesized stay: history will never contain
   * them. One runs at a time; `arrived` waits for it. */
  async function reconcile(): Promise<void> {
    if (catchingUp) {
      behind = true;
      return;
    }
    catchingUp = true;
    try {
      do {
        behind = false;
        const page = await api.history(name, { after: newest, limit: 1000 });
        // Only what the rows lack now: a load that ended while this fetch was out may hold its first entries.
        const fresh = page.entries.filter((e) => e.seq > newest);
        rows = [...rows.filter((r) => r.seq !== undefined || r.local), ...fromHistory(fresh)];
        newest = Math.max(newest, page.entries.at(-1)?.seq ?? newest);
        behind ||= page.has_newer;
      } while (behind);
    } finally {
      catchingUp = false;
    }
    await keepingPosition(trimTop);
    await follow();
  }

  function attachmentUrl(sha: string): string {
    return `/api/sessions/${encodeURIComponent(name)}/attachments/${sha}`;
  }

  /** What the next prompt carries: picked with the button or pasted into the prompt box (#66, #72). */
  let attached: File[] = $state([]);
  const ATTACHMENT_TYPES = ["image/png", "image/jpeg", "image/gif", "image/webp", "application/pdf"];

  function attach(files: Iterable<File>): void {
    attached = [...attached, ...[...files].filter((file) => ATTACHMENT_TYPES.includes(file.type))];
  }

  function pasted(event: ClipboardEvent): void {
    const files = [...(event.clipboardData?.files ?? [])].filter((file) => ATTACHMENT_TYPES.includes(file.type));
    if (files.length === 0) return;
    event.preventDefault();
    attach(files);
  }

  async function base64(file: File): Promise<string> {
    const bytes = new Uint8Array(await file.arrayBuffer());
    let binary = "";
    for (let i = 0; i < bytes.length; i += 0x8000) binary += String.fromCharCode(...bytes.subarray(i, i + 0x8000));
    return btoa(binary);
  }

  /** What text typed during a turn does: waits for its end (`queue`), or goes into it between its steps (`steer`). */
  type Midturn = "queue" | "steer";
  const other = (mode: Midturn): Midturn => (mode === "queue" ? "steer" : "queue");
  /** What the send button does with text now, or with the opposite modifier held. */
  const midturnAction = (opposite: boolean): Midturn =>
    steers ? (opposite ? other(midturnDefault) : midturnDefault) : "queue";

  function failed(e: unknown): void {
    rows.push({ key: `l${liveCount++}`, kind: "error", local: true, text: e instanceof Error ? e.message : String(e) });
  }

  /** Rows a rewind left behind: those between each rewind's mark and the turn it went back to. */
  const rewound = $derived.by(() => {
    const out = new Set<string>();
    rows.forEach((row, i) => {
      if (row.rewoundTo === undefined) return;
      for (const before of rows.slice(0, i).reverse()) {
        if (before.turn === row.rewoundTo) break;
        out.add(before.key);
      }
    });
    return out;
  });

  async function rewindTo(turn: string): Promise<void> {
    if (!confirm("Go back to the end of this turn? The agent forgets the turns after it; the log keeps them, dimmed."))
      return;
    try {
      await api.rewind(name, turn);
    } catch (e) {
      failed(e);
    }
  }

  async function midturn(mode: Midturn): Promise<void> {
    const said = text.trim();
    if (said === "" || attached.length > 0) return;
    text = "";
    try {
      await api.message(name, said, mode === "steer" ? "interrupt" : "wait_for_turn");
      await toBottom();
    } catch (e) {
      if (text === "") text = said;
      failed(e);
    }
  }

  async function withdraw(message: QueuedMessage): Promise<boolean> {
    try {
      await api.withdraw(name, message.seq);
      return true;
    } catch (e) {
      failed(e); // Most often read in the meantime.
      return false;
    }
  }

  /** Back into the composer, ahead of whatever is typed there; sent again from there. */
  async function editQueued(message: QueuedMessage): Promise<void> {
    if (await withdraw(message)) text = text.trim() ? `${message.text}\n\n${text}` : message.text;
  }

  /** Into the running turn now, rather than after it. */
  async function steerQueued(message: QueuedMessage): Promise<void> {
    if (!(await withdraw(message))) return;
    try {
      await api.message(name, message.text, "interrupt");
    } catch (e) {
      failed(e);
    }
  }

  async function stopTurn(): Promise<void> {
    try {
      await api.control(name, "cancel");
    } catch (e) {
      failed(e);
    }
  }

  // Arrow Up in an empty prompt box walks back through the prompts in the log, Arrow Down forward; an edit ends it.
  let recalled = $state<{ index: number; text: string } | null>(null);

  function recall(event: KeyboardEvent, area: HTMLTextAreaElement): boolean {
    if (event.key !== "ArrowUp" && event.key !== "ArrowDown") return false;
    if (event.shiftKey || event.altKey || event.ctrlKey || event.metaKey) return false;
    const walking = recalled !== null && recalled.text === text;
    if (!walking && text !== "") return false;
    const firstLine = !area.value.slice(0, area.selectionStart).includes("\n");
    const lastLine = !area.value.slice(area.selectionEnd).includes("\n");
    if ((event.key === "ArrowUp" && !firstLine) || (event.key === "ArrowDown" && (!walking || !lastLine))) return false;
    const prompts = rows.filter((r) => r.kind === "user").map((r) => r.text);
    const index = (walking ? recalled!.index : prompts.length) + (event.key === "ArrowUp" ? -1 : 1);
    if (index < 0) return true;
    event.preventDefault();
    if (index >= prompts.length) {
      recalled = null;
      text = "";
      return true;
    }
    const prompt = prompts[index] ?? "";
    recalled = { index, text: prompt };
    text = prompt;
    return true;
  }

  async function send(event?: SubmitEvent, opposite = false): Promise<void> {
    event?.preventDefault();
    const prompt = text.trim();
    recalled = null;
    if (prompt.startsWith("/")) {
      text = "";
      await slash(prompt);
      return;
    }
    if (turnRuns) {
      await midturn(midturnAction(opposite));
      return;
    }
    if (prompt === "" && attached.length === 0) return;
    const files = attached;
    text = "";
    attached = [];
    busy = true;
    settling = true;
    if (hasNewer) await loadLatest();
    const shown = files.length ? `${prompt}\n[${files.map((file) => file.name).join(", ")}]` : prompt;
    rows.push({ key: `l${liveCount++}`, kind: "user", text: shown });
    await toBottom();
    try {
      await api.prompt(name, prompt, apply, await Promise.all(files.map(base64)));
    } catch (e) {
      rows.push({ key: `l${liveCount++}`, kind: "error", local: true, text: e instanceof Error ? e.message : String(e) });
    } finally {
      busy = false;
      try {
        await reconcile().catch(() => undefined);
      } finally {
        settling = false;
      }
      await onchange();
    }
  }

  async function control(verb: "cancel" | "stop" | "delete"): Promise<void> {
    if (verb === "delete" && !confirm(`Delete session ${name} and its history?`)) return;
    try {
      await api.control(name, verb);
      if (verb === "delete") await ondeleted();
      else await onchange();
    } catch (e) {
      rows.push({ key: `l${liveCount++}`, kind: "error", local: true, text: e instanceof Error ? e.message : String(e) });
    }
  }

  // The agent's request to move (`change_directory`): every permission mode leaves it to a person.
  let moveRequest = $state<DirectoryRequest | null>(null);
  let answering = $state(false);
  async function answerMove(approve: boolean): Promise<void> {
    answering = true;
    try {
      await api.answerDirectory(name, approve);
    } catch (e) {
      rows.push({ key: `l${liveCount++}`, kind: "error", local: true, text: e instanceof Error ? e.message : String(e) });
    } finally {
      answering = false;
    }
  }

  /** Slash commands: parsed here, run against the daemon; the digest a command returns arrives through history. */
  type Slash = {
    name: string;
    usage: string;
    description: string;
    run: (args: string) => Promise<void>;
  };
  const slashes: Slash[] = [
    {
      name: "help",
      usage: "/help",
      description: "List these commands",
      run: async () => {
        // One open box, never history: the command answers from this array and calls nothing, so the agent
        // session never sees it.
        rows.push({
          key: `l${liveCount++}`,
          kind: "help",
          local: true,
          text: slashes.map((s) => `${s.usage} — ${s.description}`).join("\n"),
        });
      },
    },
    {
      name: "cd",
      usage: "/cd <path>",
      description: "Move the session to another working directory; it restarts there",
      run: async (args: string) => {
        if (args === "") throw new Error("/cd needs a path");
        await api.changeDirectory(name, args);
      },
    },
    {
      name: "compact",
      usage: "/compact [focus]",
      description: "Summarize history into a digest outside a turn",
      run: async (args: string) => {
        await api.compact(name, args === "" ? undefined : args);
      },
    },
    {
      name: "fork",
      usage: "/fork [prompt]",
      description: "A copy of this session in a tab of its own, with every tool; the prompt is its first",
      run: async (args: string) => forkWith("fork", args),
    },
    {
      name: "btw",
      usage: "/btw <question>",
      description: "Ask a copy of this session on the side: it only reads, and this session goes on",
      run: async (args: string) => {
        if (args === "") throw new Error("/btw needs a question");
        await forkWith("btw", args);
      },
    },
  ];

  /** Fork this session, send the fork its first prompt (its own tab streams the answer) and show it. */
  async function forkWith(mode: "fork" | "btw", prompt: string): Promise<void> {
    const fork = await api.fork(name, mode);
    if (prompt !== "") void api.prompt(fork, prompt, () => undefined).catch(failed);
    await onchange();
    onfork?.(fork);
  }

  /** Send this fork's last answer to the session it was forked from, as your message. */
  async function addToChat(): Promise<void> {
    const answer = rows.findLast((r) => r.kind === "assistant")?.text;
    if (parent === null || answer === undefined) return;
    try {
      await api.message(parent, `From ${name}:\n\n${answer}`, "interrupt");
    } catch (e) {
      failed(e);
    }
  }

  async function slash(line: string): Promise<void> {
    const [head = "", ...rest] = line.split(/\s+/);
    const command = slashes.find((s) => s.name === head.slice(1));
    rows.push({ key: `l${liveCount++}`, kind: "user", text: line });
    await toBottom();
    if (command === undefined) {
      rows.push({ key: `l${liveCount++}`, kind: "error", local: true, text: `unknown slash command ${head} (try /help)` });
      return;
    }
    // A command may run during this page's own prompt (/btw asks while it works): that prompt owns `busy`.
    const owns = !busy;
    if (owns) busy = true;
    try {
      await command.run(rest.join(" "));
    } catch (e) {
      failed(e);
    } finally {
      if (owns) {
        busy = false;
        await reconcile().catch(() => undefined);
      }
      await onchange();
    }
  }

  // Slash completion: a prompt box holding only "/prefix" offers the commands it starts, from the same array
  // /help lists. Tab completes the selected one; Enter completes a prefix, but a complete command runs at
  // once, or fast typing would only ever complete and never send. Escape closes until the text changes again.
  let slashSel = $state(0);
  let slashOff = $state(false);
  const slashQuery = $derived(/^\s*\/([A-Za-z]*)$/.exec(text)?.[1] ?? null);
  const slashMatches = $derived(slashes.filter((s) => slashQuery !== null && s.name.startsWith(slashQuery)));
  const slashOpen = $derived(slashQuery !== null && slashMatches.length > 0 && !slashOff);
  $effect(() => {
    slashQuery;
    slashSel = 0;
    slashOff = false;
  });

  function slashAccept(command: Slash): void {
    text = `/${command.name} `;
    slashOff = true;
  }

  // A touch keyboard has no Shift+Enter, so there Enter is a newline and the button sends.
  const touchOnly = matchMedia("(pointer: coarse) and (not (any-pointer: fine))").matches;

  function newline(area: HTMLTextAreaElement): void {
    area.setRangeText("\n", area.selectionStart, area.selectionEnd, "end");
    area.dispatchEvent(new Event("input", { bubbles: true }));
  }

  function keydown(event: KeyboardEvent): void {
    // keyCode 229: Safari ends an IME composition with an Enter whose isComposing is already false.
    if (event.isComposing || event.keyCode === 229) return;
    const area = event.currentTarget as HTMLTextAreaElement;
    if (editLine(event, area)) return;
    if (recall(event, area)) return;
    if (slashOpen) {
      const selected = slashMatches[Math.min(slashSel, slashMatches.length - 1)];
      if (selected === undefined) return;
      if (event.key === "Escape") {
        event.preventDefault();
        slashOff = true;
        return;
      }
      if (event.key === "ArrowDown" || event.key === "ArrowUp") {
        event.preventDefault();
        const n = slashMatches.length;
        slashSel = (slashSel + (event.key === "ArrowDown" ? 1 : n - 1)) % n;
        return;
      }
      if (event.key === "Tab") {
        event.preventDefault();
        slashAccept(selected);
        return;
      }
      if (event.key === "Enter" && !event.ctrlKey && !event.metaKey && !event.altKey && !event.shiftKey) {
        // A complete command runs: completing it would only add a space and swallow the send.
        if (!slashMatches.some((s) => `/${s.name}` === text)) {
          event.preventDefault();
          slashAccept(selected);
          return;
        }
      }
    }
    if (event.ctrlKey && !event.altKey && !event.metaKey && event.key.toLowerCase() === "j") {
      event.preventDefault(); // Chromium opens its downloads page otherwise.
      newline(area);
      return;
    }
    if (event.key !== "Enter") return;
    if (event.ctrlKey || event.metaKey) {
      event.preventDefault();
      void send(undefined, true);
    } else if (event.altKey) {
      event.preventDefault();
      newline(area);
    } else if (!event.shiftKey && !touchOnly) {
      event.preventDefault();
      void send();
    }
  }

  // Speech to text: what is heard goes into the prompt box, to edit before sending.
  let canDictate = $state(false);
  let dictation: Dictation | null = $state(null);
  let stopping = $state(false);

  async function toggleDictation(): Promise<void> {
    if (dictation !== null) {
      stopping = true;
      try {
        await dictation.stop();
      } finally {
        dictation = null;
        stopping = false;
      }
      return;
    }
    // Finished utterances join what was typed; the latest guess follows them until it is final.
    const before = text.trimEnd();
    let heard = "";
    const show = (guess: string): void => {
      text = [before, heard, guess].filter((part) => part !== "").join(" ");
    };
    const started = new Dictation((h) => {
      if (h.final) {
        heard = [heard, h.text].filter((part) => part !== "").join(" ");
        show("");
      } else {
        show(h.text);
      }
    });
    try {
      await started.start();
      dictation = started;
    } catch (e) {
      rows.push({ key: `l${liveCount++}`, kind: "error", local: true, text: e instanceof Error ? e.message : String(e) });
      await started.stop().catch(() => undefined);
    }
  }

  onMount(() => {
    let unwatch: (() => void) | null = null;
    let mounted = true;
    // Streams while this tab is mounted. Each subscription fetches what was recorded
    // since the rows end, as a jump in seq does.
    void loadLatest().then(() => {
      if (!mounted) return;
      unwatch = api.followHistory(name, arrived, () => {
        if (hasNewer) return; // The rows end before the newest entries: scrolling fetches them.
        behind = true;
        if (!busy && !loading) void reconcile().catch(() => undefined);
      });
    });
    // Text and thinking of turns this page did not send stream here; its own turn streams on its prompt.
    const unwatchStream = api.followStream(name, (chunk) => {
      if (!settling && !hasNewer && !endedTurns.has(chunk.turn)) apply(chunk.event);
    });
    const unwatchStatus = api.followStatus(
      name,
      (status) => {
        const now = status.busy || status.working;
        if (running && !now) live = null;
        running = now;
        queued = status.queued;
        parent = status.parent ?? null;
        steers = status.kind === "native" || status.kind === "claude-sdk";
        moveRequest = status.directory_request;
      },
      () => undefined,
    );
    // A page opened mid-command fetches what the daemon holds, but only while a turn runs: the rest is a finished
    // turn's.
    const unwatchLive = api.followLive(name, (chunk) => void teed(chunk), () => {
      api.live(name).then(
        (chunk) => {
          if (running) void teed(chunk);
        },
        () => undefined,
      );
    });
    api.speechEnabled().then(
      (enabled) => (canDictate = enabled),
      () => (canDictate = false),
    );
    return () => {
      mounted = false;
      unwatch?.();
      unwatchStatus();
      unwatchLive();
      unwatchStream();
      void dictation?.stop();
    };
  });
</script>

<div class="head">
  {#if linked}<div class="linked" role="tablist" aria-label="Linked sessions">{@render linked()}</div>{/if}
  <label title="How many entries this page keeps; older ones load again when you scroll up.">
    Keep <input type="number" min="50" max="5000" step="50" bind:value={windowSize} /> entries
  </label>
  <label title="Thinking boxes stay open while a thought streams, then collapse; collapsed keeps them shut.">
    Thinking
    <select bind:value={thinking}>
      <option value="live">Live</option>
      <option value="collapsed">Collapsed</option>
    </select>
  </label>
  <label title="A run of finished tool calls folds into one line that opens to show them.">
    Tools
    <select data-testid="tool-view" bind:value={toolView}>
      <option value="grouped">Grouped</option>
      <option value="each">Each</option>
    </select>
  </label>
  {#if steers}
    <label title="What Enter does with text while a turn runs; Ctrl+Enter (⌘+Enter) does the other.">
      While working, Enter
      <select data-testid="midturn-default" bind:value={midturnDefault}>
        <option value="steer">steers</option>
        <option value="queue">queues</option>
      </select>
    </label>
  {/if}
  <button type="button" data-testid="fold-all" onclick={foldAll}>Fold all</button>
  <button type="button" data-testid="unfold-all" onclick={() => folded.clear()}>Unfold all</button>
</div>
{#snippet rowview(row: Row)}
  {#if rewound.has(row.key)}
    <div class="rewound" title="Left behind by a rewind: the agent no longer knows this">{@render rowinner(row)}</div>
  {:else}
    {@render rowinner(row)}
  {/if}
{/snippet}
{#snippet rowinner(row: Row)}
  {#if FOLDABLE.has(row.kind)}
    <div
      class="{row.kind} foldable"
      class:folded={folded.has(row.key)}
      class:withdrawn={row.seq !== undefined && withdrawn.has(row.seq)}
      title={row.seq !== undefined && withdrawn.has(row.seq) ? "Withdrawn before the session read it" : undefined}
      data-testid="chat-row"
      ><button
        type="button"
        class="fold"
        data-testid="fold"
        aria-expanded={!folded.has(row.key)}
        title={folded.has(row.key) ? "Unfold" : "Fold to the first line"}
        onclick={() => toggleFold(row.key)}>{folded.has(row.key) ? "▸" : "▾"}</button
      >{#if row.kind === "assistant"}<Markdown text={row.text} />{:else}{row.text}{/if}{#if row.attachments?.length}<Attachments
          attachments={row.attachments}
          url={attachmentUrl}
          origin="Sent with the prompt"
          testid="chat-attachments"
        />{/if}</div
    >
    {:else if row.kind === "thought"}
      <details class="thought" data-testid="chat-row" open={thinking === "live" && row.seq === undefined}>
        <summary>Thinking <span class="gist">{row.text.trim().split("\n", 1)[0]}</span></summary>
        <Markdown text={row.text} />
      </details>
  {:else if row.kind === "summary"}
      <details class="thought" data-testid="chat-row">
        <summary>What Claude kept of the conversation</summary>
        <Markdown text={row.text} />
      </details>
    {:else if row.kind === "help"}
      <details class="help" data-testid="chat-row" open>
        <summary>Slash commands</summary>
        <Markdown text={row.text} />
      </details>
  {:else if row.tool}
    <ToolCard tool={row.tool} {attachmentUrl} />
  {:else if row.permission}
    <PermissionCard session={name} request={row.permission.request} decision={row.permission.decision} />
  {:else}
    <div class={row.kind} data-testid="chat-row">
      {#if row.rewindable && row.turn !== undefined && !turnRuns && !rewound.has(row.key)}<button
          type="button"
          class="rewind"
          data-testid="rewind"
          title="Go back to the end of this turn: the agent forgets the turns after it"
          onclick={() => row.turn !== undefined && rewindTo(row.turn)}>Rewind here</button
        >{/if}{row.text}
    </div>
  {/if}
{/snippet}

<div class="logbox">
<div class="log" data-testid="chat-log" bind:this={log} {onscroll} {onwheel}>
  {#if hasOlder}<div class="more">{loading ? "Loading…" : "Scroll up for older entries"}</div>{/if}
  {#each groups as group (group.flow ? group.rows[0]?.key : group.row.key)}
    {#if group.flow && folds(group.rows)}
      <details class="toolgroup" data-testid="tool-group">
        <summary>{toolSummary(group.rows)}</summary>
        <div class="flow" data-testid="flow-row">
          {#each group.rows as row (row.key)}{@render rowview(row)}{/each}
        </div>
      </details>
    {:else if group.flow}
      <div class="flow" data-testid="flow-row">
        {#each group.rows as row (row.key)}{@render rowview(row)}{/each}
      </div>
    {:else}
      {@render rowview(group.row)}
    {/if}
  {:else}
    {#if !loading}<div class="more">No history yet.</div>{/if}
  {/each}
  {#if hasNewer}<div class="more">{loading ? "Loading…" : "Scroll down for newer entries"}</div>{/if}
  {#if queued.length && !hasNewer}
    <div class="queue" data-testid="queue">
      {#each queued as message (message.seq)}
        <div class="queued" data-testid="queued-message">
          <span class="how"
            >{message.sender === null ? "You" : message.sender} ({message.delivery === "interrupt" && steers
              ? "steering"
              : "queued"}):</span
          >
          <span class="text">{message.text}</span>
          {#if message.sender === null}
            <span class="actions">
              {#if steers && message.delivery !== "interrupt" && turnRuns}
                <button type="button" title="Send it into the running turn now" onclick={() => steerQueued(message)}
                  >Steer now</button
                >
              {/if}
              <button type="button" title="Take it back into the prompt box" onclick={() => editQueued(message)}
                >Edit</button
              >
              <button type="button" data-testid="withdraw" title="Take it back unsent" onclick={() => withdraw(message)}
                >Withdraw</button
              >
            </span>
          {/if}
        </div>
      {/each}
      {#if turnRuns}
        <button type="button" data-testid="stop-and-send" title="Stop the running turn; these go next" onclick={stopTurn}
          >Stop turn and send these</button
        >
      {/if}
    </div>
  {/if}
  {#if live !== null && !hasNewer}
    <details class="live" data-testid="live-output" open>
      <summary>Live output <span class="gist">{live.text.trimEnd().split("\n").at(-1)}</span></summary>
      <pre bind:this={livePre} onscroll={onlivescroll}>{live.text}</pre>
    </details>
  {/if}
</div>
{#if !pinned}
  <button type="button" class="jump" data-testid="jump-to-end" title="Go to the newest entry and follow it" onclick={jumpToEnd}>
    ↓ Newest
  </button>
{/if}
</div>
{#if moveRequest !== null}
  <div class="move" data-testid="move-request">
    {#if moveRequest.approved}
      Moves to <code>{moveRequest.cwd}</code> when the turn ends.
    {:else}
      <p>The agent asks to move to <code>{moveRequest.cwd}</code>: {moveRequest.reason}</p>
      <button type="button" class="allow" disabled={answering} onclick={() => answerMove(true)}>Approve</button>
      <button type="button" class="reject" disabled={answering} onclick={() => answerMove(false)}>Decline</button>
    {/if}
  </div>
{/if}
<form onsubmit={send}>
  {#if slashOpen}
    <div class="slashmenu" role="listbox" aria-label="Slash commands" data-testid="slash-menu">
      {#each slashMatches as s, i}
        <button
          type="button"
          role="option"
          aria-selected={i === slashSel}
          class:selected={i === slashSel}
          data-testid="slash-item"
          onmousedown={(e) => e.preventDefault()}
          onmouseover={() => (slashSel = i)}
          onfocus={() => (slashSel = i)}
          onclick={() => slashAccept(s)}
          ><b>{s.usage}</b><span>{s.description}</span></button
        >
      {/each}
    </div>
  {/if}
  {#if attached.length}
    <div class="attached" data-testid="chat-attached">
      {#each attached as file, i (i)}
        <button type="button" title="Leave this attachment out" onclick={() => (attached = attached.filter((_, j) => j !== i))}
          >{file.name} ✕</button
        >
      {/each}
    </div>
  {/if}
  <textarea data-testid="chat-input" bind:value={text} onkeydown={keydown} onpaste={pasted} rows="4" placeholder={touchOnly ? "Prompt" : "Prompt (Enter sends, Shift+Enter or Ctrl+J for a new line, /help for commands)"}></textarea>
  <div class="buttons">
    <div class="group">
      {#if turnRuns && text.trim() === "" && attached.length === 0}
        <button type="button" class="stop" data-testid="chat-stop" onclick={stopTurn} title="Stop the running turn"
          >Stop turn</button
        >
      {:else if turnRuns}
        <button
          type="button"
          data-testid="chat-midturn"
          disabled={attached.length > 0}
          onclick={(e) => midturn(midturnAction(e.ctrlKey || e.metaKey))}
          title={attached.length > 0
            ? "Attachments go with a prompt: send once the turn ends"
            : !steers
              ? "This engine reads messages after its turn: it waits below the log until then"
              : midturnAction(false) === "steer"
                ? "Into the running turn, between its steps (Enter). Ctrl+click or Ctrl+Enter queues it instead."
                : "After the running turn, as the next thing it reads (Enter). Ctrl+click or Ctrl+Enter steers it in now."}
          >{midturnAction(false) === "steer" ? "Steer" : "Queue"}</button
        >
      {:else}
        <button type="submit" data-testid="chat-send">Send</button>
      {/if}
      <label
        class="attach"
        aria-label="Attach files"
        title={turnRuns
          ? "Attach files: PNG, JPEG, GIF, WebP or PDF. Attachments go with a prompt, after the turn ends."
          : "Attach files: PNG, JPEG, GIF, WebP or PDF. Pasting one works too."}
        >📎<input
          type="file"
          data-testid="chat-attach"
          accept={ATTACHMENT_TYPES.join(",")}
          multiple
          onchange={(e) => {
            attach(e.currentTarget.files ?? []);
            e.currentTarget.value = "";
          }}
        /></label
      >
      {#if canDictate}
        <button
          type="button"
          class:listening={dictation !== null}
          onclick={toggleDictation}
          disabled={stopping}
          title="Speech to text: what you say goes into the prompt, to edit before sending"
          >{stopping ? "Finishing…" : dictation !== null ? "Stop listening" : "Dictate"}</button
        >
      {/if}
      {#if parent !== null}
        <button
          type="button"
          data-testid="add-to-chat"
          onclick={addToChat}
          disabled={!rows.some((r) => r.kind === "assistant")}
          title={`Send this session's last answer to ${parent}, as your message`}>Add to {parent}</button
        >
      {/if}
    </div>
    <div class="group session" aria-label="Session">
      <button type="button" onclick={() => control("stop")} title="Stop the session's agent process">Stop</button>
      <button type="button" class="danger" onclick={() => control("delete")} title="Delete the session and its history"
        >Delete</button
      >
    </div>
  </div>
</form>

<style>
  .queue {
    display: flex;
    flex-direction: column;
    align-items: flex-start;
    gap: 0.3rem;
    margin: 0.4rem 0;
  }
  .queued {
    align-self: stretch;
    border: 1px dashed var(--line);
    border-radius: 0.3rem;
    padding: 0.4rem 0.6rem;
    white-space: pre-wrap;
    overflow-wrap: anywhere;
  }
  .queued .how {
    color: var(--muted);
    margin-right: 0.4em;
  }
  .queued .actions {
    display: inline-flex;
    gap: 0.3rem;
    margin-left: 0.6em;
  }
  .withdrawn {
    text-decoration: line-through;
    opacity: 0.6;
  }
  .toolgroup > summary {
    cursor: pointer;
    color: var(--muted);
    padding: 0.2rem 0;
  }
  .stop {
    border-color: var(--bad);
  }
  .attached {
    display: flex;
    flex-wrap: wrap;
    gap: 0.25em;
  }
  .attach input {
    display: none;
  }
  .move {
    font-size: 0.9em;
    border: 1px solid var(--line);
    border-radius: 0.3rem;
    padding: 0.4rem 0.6rem;
    margin: 0.3rem 0;
  }
  .move p {
    margin: 0 0 0.4rem;
  }
  .move .allow {
    border-color: var(--ok);
  }
  .move .reject {
    border-color: var(--bad);
  }
  .head {
    display: flex;
    flex-wrap: wrap;
    align-items: baseline;
    justify-content: flex-end;
    gap: 0.25rem 1rem;
    margin-bottom: 0.5rem;
  }
  .linked {
    display: flex;
    flex-wrap: wrap;
    gap: 0.3rem;
    margin-right: auto;
    max-height: 5.5rem;
    overflow-y: auto;
  }
  /* app.css makes controls fill their container; beside a label's text that runs past the page edge. */
  .head select,
  .head > button {
    width: auto;
  }
  .head > button {
    font-size: 0.85em;
  }
  .head label {
    color: var(--muted);
    font-size: 0.85em;
    white-space: nowrap;
  }
  .head input {
    width: 5rem;
    display: inline;
  }
  .logbox {
    flex: 1;
    min-height: 0;
    position: relative;
    display: flex;
    flex-direction: column;
    margin-bottom: 0.5rem;
  }
  .log {
    flex: 1;
    min-height: 0;
    overflow: auto;
    border: 1px solid var(--line);
    border-radius: 0.3rem;
    padding: 0.5rem;
  }
  .jump {
    position: absolute;
    right: 1.2rem;
    bottom: 0.8rem;
    padding: 0.3rem 0.8rem;
    border-radius: 1rem;
    box-shadow: 0 0.1rem 0.4rem rgb(0 0 0 / 30%);
  }
  .log > * {
    margin: 0.4rem 0;
  }
  /* Consecutive box rows share one row and wrap by width; a text row always stands alone. */
  .flow {
    display: flex;
    flex-wrap: wrap;
    gap: 0.4rem;
  }
  .flow > * {
    flex: 1 1 16rem;
    min-width: 0;
  }
  /* The help readout: a tool-like card, open, outside the flow and outside history. */
  .help {
    font-size: 0.85em;
    border: 1px solid var(--line);
    border-radius: 0.3rem;
  }
  .help summary {
    padding: 0.15rem 0.5rem;
    cursor: pointer;
  }
  .more {
    text-align: center;
    color: var(--muted);
    font-size: 0.85em;
  }
  /* div.: outranks .user's padding shorthand, which comes later. */
  div.foldable {
    position: relative;
    padding-right: 1.8rem;
  }
  .fold {
    position: absolute;
    top: 0.2rem;
    right: 0.2rem;
    padding: 0 0.3rem;
    line-height: 1.2;
    font-size: 0.8em;
    color: var(--muted);
    background: none;
    border: none;
    cursor: pointer;
  }
  .folded {
    max-height: 1.6em;
    overflow: hidden;
    padding-bottom: 0;
  }
  .folded.user,
  .folded.message {
    max-height: calc(1.6em + 0.4rem);
  }
  .folded :global(p) {
    margin-top: 0;
  }
  .user,
  .message {
    white-space: pre-wrap;
    overflow-wrap: anywhere;
    background: var(--code-bg);
    border-left: 3px solid var(--accent);
    padding: 0.4rem 0.6rem;
    border-radius: 0 0.3rem 0.3rem 0;
    margin-top: 1rem;
  }
  .message {
    border-left-color: var(--muted);
  }
  .thought {
    color: var(--muted);
    font-size: 0.9em;
  }
  .live summary {
    cursor: pointer;
    color: var(--muted);
    font-size: 0.9em;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }
  .live[open] .gist {
    display: none;
  }
  .live pre {
    margin: 0.3rem 0 0;
    max-height: 24em;
    overflow: auto;
    background: var(--code-bg);
    padding: 0.4rem 0.6rem;
    font-size: 0.85em;
    white-space: pre-wrap;
  }
  .thought summary {
    cursor: pointer;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }
  .thought[open] .gist {
    display: none;
  }
  .gist {
    font-style: italic;
    margin-left: 0.4em;
  }
  .thought[open] {
    border-left: 2px solid var(--line);
    padding-left: 0.6rem;
  }
  .meta {
    overflow-wrap: anywhere;
    color: var(--muted);
    font-size: 0.8em;
    text-align: right;
  }
  .rewound {
    opacity: 0.45;
  }
  .rewind {
    margin-right: 0.5rem;
    font-size: inherit;
  }
  .error {
    white-space: pre-wrap;
    overflow-wrap: anywhere;
    color: var(--bad);
  }
  .listening {
    color: var(--bad);
    border-color: var(--bad);
  }
  .buttons {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    gap: 0.5rem;
    margin-top: 0.5rem;
  }
  .group {
    display: flex;
    flex-wrap: wrap;
    gap: 0.5rem;
  }
  .attach {
    padding: 0.3rem 0.6rem;
    border-radius: 0.3rem;
    border: 1px solid var(--line);
    cursor: pointer;
    background: var(--surface-raised);
  }
  .attach:hover {
    border-color: var(--accent);
  }
  .danger {
    border-color: var(--bad);
  }
  form {
    display: flex;
    flex-direction: column;
    position: relative;
  }
  .slashmenu {
    position: absolute;
    bottom: 100%;
    left: 0;
    margin-bottom: 0.25rem;
    min-width: 22rem;
    background: var(--code-bg);
    border: 1px solid var(--line);
    border-radius: 0.3rem;
    padding: 0.25rem;
  }
  .slashmenu button {
    display: flex;
    gap: 0.75rem;
    width: 100%;
    text-align: left;
    background: none;
    border: none;
    border-radius: 0.2rem;
    padding: 0.3rem 0.5rem;
    cursor: pointer;
  }
  .slashmenu button.selected {
    background: var(--accent);
  }
  .slashmenu button span {
    color: var(--muted);
  }
</style>
