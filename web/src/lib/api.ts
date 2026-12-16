// The aid web API. Its types are generated from the Python models: protocol.ts (npm run types).
//
// What the daemon answers goes over aid web's ZWS relays (zws.ts): requests on /api/zws/control, published changes
// on /api/zws/events. What aid web answers itself (the login, files, speech) stays plain HTTP.

import type {
  Access,
  AgentCatalog,
  AgentSpec,
  Delivery,
  DirCompletions,
  Entry,
  FileView,
  HistoryEntry,
  HistoryPage,
  LiveChunk,
  McpServers,
  StreamChunk,
  ModelListing,
  PageReply,
  PageRequest,
  PermissionMode,
  QuestionAnswer,
  Sandbox,
  SessionEvent,
  SessionInfo,
  SessionStatus,
  SessionSummary,
} from "./protocol";
import { ZwsSocket } from "./zws";

export type * from "./protocol";

export class ApiError extends Error {}

const encoder = new TextEncoder();
const decoder = new TextDecoder();

// The daemon's requests. -----------------------------------------------------------------------------------------

type Exchange = {
  onevent?: (event: SessionEvent) => void;
  resolve: (data: unknown) => void;
  reject: (error: Error) => void;
};

const exchanges = new Map<string, Exchange>();
let waiting: { resolve: () => void; reject: (error: Error) => void }[] = [];
let lastId = 0;

const requests = new ZwsSocket("/api/zws/control", {
  message([payload]) {
    const reply = JSON.parse(decoder.decode(payload)) as PageReply;
    const exchange = exchanges.get(reply.id);
    if (exchange === undefined) return;
    if (reply.reply === "event") {
      exchange.onevent?.(reply.event);
      return;
    }
    exchanges.delete(reply.id);
    if (reply.reply === "done") exchange.resolve(reply.data);
    else exchange.reject(new ApiError(reply.message));
  },
  open() {
    for (const w of waiting) w.resolve();
    waiting = [];
  },
  close(opened) {
    // A request in flight is lost with its WebSocket; never sent again, because a prompt must not run twice.
    for (const exchange of exchanges.values())
      exchange.reject(new ApiError("the connection to aid web dropped"));
    exchanges.clear();
    if (opened) return;
    for (const w of waiting) w.reject(new ApiError("cannot reach aid web"));
    waiting = [];
    void me().catch(() => undefined); // Sends the page to /login when the login is what is gone.
  },
});

/** Send a request to the daemon; resolve with its Done's data. `onevent` takes a prompt's events as they come. */
async function call(
  request: PageRequest,
  onevent?: (event: SessionEvent) => void,
): Promise<unknown> {
  requests.start();
  if (!requests.isOpen)
    await new Promise<void>((resolve, reject) =>
      waiting.push({ resolve, reject }),
    );
  // Unique on this WebSocket is enough: the relay gives the daemon an id of its own.
  const id = String(++lastId);
  return new Promise((resolve, reject) => {
    exchanges.set(id, { onevent, resolve, reject });
    requests.send([encoder.encode(JSON.stringify({ ...request, id }))]);
  });
}

// The daemon's published changes. ---------------------------------------------------------------------------------

type Subscriber = {
  /** A message published under the topic. */
  message: (payload: Uint8Array) => void;
  /** The subscription is (re)made: fetch what may have changed while there was none. */
  open: () => void;
};

const subscribers = new Map<string, Set<Subscriber>>();
const subscribe = (topic: string): Uint8Array => encoder.encode(`\x01${topic}`);

const published = new ZwsSocket("/api/zws/events", {
  message([topic, payload]) {
    if (topic === undefined || payload === undefined) return;
    const name = decoder.decode(topic);
    // A subscription is a prefix; the page subscribes only to whole topics.
    for (const s of subscribers.get(name) ?? []) s.message(payload);
  },
  open() {
    if (subscribers.size)
      published.send([...subscribers.keys()].map(subscribe));
    for (const set of subscribers.values()) for (const s of set) s.open();
  },
  close() {},
});

// Open while anything listens, the browser tab hidden or not: the window title tells a person in another tab that a
// session works or waits on them (User, 2026-11-22). A reconnect fetches what changed in between.
function followSubscribers(): void {
  if (subscribers.size) published.start();
  else published.stop();
}

/** Take each message published under `topic` (aid.events) while the page shows. Returns the function that stops. */
function listen(topic: string, subscriber: Subscriber): () => void {
  let set = subscribers.get(topic);
  if (set === undefined) {
    set = new Set();
    subscribers.set(topic, set);
    if (published.isOpen) published.send([subscribe(topic)]);
  }
  set.add(subscriber);
  if (published.isOpen) subscriber.open();
  else followSubscribers();
  return () => {
    set.delete(subscriber);
    if (set.size) return;
    subscribers.delete(topic);
    if (published.isOpen) published.send([encoder.encode(`\x00${topic}`)]);
    followSubscribers();
  };
}

/** Follow a value the daemon publishes whole on each change: `fetch` it on each subscription, then take each change.
 * Changes that arrive before the fetched value answers are applied after it: they are newer. */
function follow<T>(
  topic: string,
  fetch: () => Promise<T>,
  ondata: (data: T) => void,
  onproblem: (problem: string) => void,
): () => void {
  let held: T[] | null = null;
  return listen(topic, {
    message(payload) {
      const data = JSON.parse(decoder.decode(payload)) as T;
      if (held !== null) held.push(data);
      else ondata(data);
    },
    open() {
      const mine: T[] = [];
      held = mine;
      fetch().then(
        (data) => {
          if (held !== mine) return; // A newer subscription fetches again.
          held = null;
          for (const d of [data, ...mine]) ondata(d);
          onproblem("");
        },
        (error: unknown) => {
          if (held === mine) held = null;
          onproblem(error instanceof Error ? error.message : String(error));
        },
      );
    },
  });
}

/** The session list now and on each change. */
export const followSessions = (
  ondata: (list: SessionInfo[]) => void,
  onproblem: (problem: string) => void,
) => follow("sessions/", sessions, ondata, onproblem);

/** A session's status now and on each change. */
export const followStatus = (
  name: string,
  ondata: (status: SessionStatus) => void,
  onproblem: (problem: string) => void,
) => follow(`session/${name}/status/`, () => status(name), ondata, onproblem);

/** Each history entry as the daemon records it, whoever started its turn. `onopen` runs on each subscription: fetch
 * what was recorded while there was none. An entry the relay dropped shows as a jump in seq. */
export const followHistory = (
  name: string,
  onentry: (entry: HistoryEntry) => void,
  onopen: () => void,
) =>
  listen(`session/${name}/history/`, {
    message: (payload) =>
      onentry(JSON.parse(decoder.decode(payload)) as HistoryEntry),
    open: onopen,
  });

/** Each text and thinking delta of the session's running turn, whoever prompted it. Never recorded as such: history
 * takes the joined block, so a chunk the relay dropped shows late, when the block lands. */
export const followStream = (name: string, onchunk: (chunk: StreamChunk) => void) =>
  listen(`session/${name}/stream/`, {
    message: (payload) => onchunk(JSON.parse(decoder.decode(payload)) as StreamChunk),
    open: () => undefined,
  });

/** Output the session's agent pipes through `usertee`, as it comes. `onopen` runs on each subscription: fetch what the
 * daemon holds. Never recorded, so a chunk the relay dropped is gone. */
export const followLive = (
  name: string,
  onchunk: (chunk: LiveChunk) => void,
  onopen: () => void,
) =>
  listen(`session/${name}/live/`, {
    message: (payload) => onchunk(JSON.parse(decoder.decode(payload)) as LiveChunk),
    open: onopen,
  });

// Plain HTTP: what aid web answers itself. ------------------------------------------------------------------------

let csrf = "";

async function request(
  method: string,
  path: string,
  body?: unknown,
): Promise<Response> {
  const response = await fetch(path, {
    method,
    headers: { "Content-Type": "application/json", "X-CSRF-Token": csrf },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  if (response.status === 401) {
    location.href = "/login";
    throw new ApiError("login required");
  }
  if (!response.ok) {
    const data: { error?: unknown } = await response.json().catch(() => ({}));
    throw new ApiError(
      typeof data.error === "string"
        ? data.error
        : JSON.stringify(data.error ?? response.statusText),
    );
  }
  return response;
}

/** UTF-16 start, end and Pygments class: what aid web's highlighter answers. */
export type Span = [number, number, string];

/** Spans for code by its language or its file's path; null when aid web knows neither. */
export async function highlight(text: string, language: string | null, path: string | null): Promise<Span[] | null> {
  const response = await request("POST", "/api/highlight", { text, language, path });
  return ((await response.json()) as { highlights: Span[] | null }).highlights;
}

export async function me(): Promise<{ email: string }> {
  const data: { email: string; csrf: string } = await (
    await request("GET", "/api/me")
  ).json();
  csrf = data.csrf;
  return { email: data.email };
}

export async function logout(): Promise<void> {
  await request("POST", "/logout");
}

/** Whether aid web has a speech model, so the page can offer the microphone. */
export async function speechEnabled(): Promise<boolean> {
  const data: { enabled: boolean } = await (
    await request("GET", "/api/speech")
  ).json();
  return data.enabled;
}

const fileUrl = (name: string, what: "files" | "file", path: string): string =>
  `/api/sessions/${encodeURIComponent(name)}/${what}?${new URLSearchParams({ path })}`;

/** A directory of the session's working directory; `path` is relative to it. */
export async function listFiles(name: string, path: string): Promise<Entry[]> {
  return (await request("GET", fileUrl(name, "files", path))).json();
}

/** Where a new session's working directory starts, and the directories `typed` can go on to. */
export async function dirs(typed: string): Promise<DirCompletions> {
  return (await request("GET", `/api/dirs?${new URLSearchParams({ path: typed })}`)).json();
}

export async function readFile(name: string, path: string): Promise<FileView> {
  return (await request("GET", fileUrl(name, "file", path))).json();
}

// The daemon's answers, typed. -------------------------------------------------------------------------------------

/** The agents on the daemon's plugins path. Each call imports them afresh, so edits show up. */
export const agents = async (): Promise<AgentCatalog> =>
  (await call({ op: "agents" })) as AgentCatalog;

/** Model providers, and with `provider` the models it serves. Fetched afresh from a subprocess each call. */
export const models = async (provider?: string): Promise<ModelListing> =>
  (await call({ op: "models", provider: provider ?? null })) as ModelListing;

/** What the logged-in person may do, and their spend this month (aid#90). */
export const access = async (): Promise<Access> => (await call({ op: "access" })) as Access;

export const sessions = async (): Promise<SessionInfo[]> =>
  (await call({ op: "list" })) as SessionInfo[];

export const status = async (name: string): Promise<SessionStatus> =>
  (await call({ op: "status", session: name })) as SessionStatus;

export async function create(name: string, spec: AgentSpec): Promise<void> {
  await call({ op: "create", name, spec });
}

/** A page of a session's history: the newest before `before`, the oldest after `after`, or the newest. */
export const history = async (
  name: string,
  page: { before?: number; after?: number; limit: number },
): Promise<HistoryPage> =>
  (await call({ op: "history", session: name, ...page })) as HistoryPage;

export const summary = async (name: string): Promise<SessionSummary> =>
  (await call({ op: "summary", session: name })) as SessionSummary;

/** The `usertee` output the daemon still holds for a session: the newest of its latest turn's. */
export const live = async (name: string): Promise<LiveChunk> =>
  (await call({ op: "live", session: name })) as LiveChunk;

export async function control(
  name: string,
  verb: "start" | "cancel" | "stop" | "delete",
): Promise<void> {
  await call({ op: verb, session: name });
}

/** Answer a permission request the session waits on: one of its options, or null to cancel it. `text` is
 * your own words: with an option, alongside the pick; alone, the whole answer to an `ask_user` question.
 * A form (`questions`) takes `answers` by question text, with a null option. */
export async function answerPermission(
  name: string,
  requestId: string,
  optionId: string | null,
  text?: string | null,
  answers?: Record<string, QuestionAnswer> | null,
): Promise<void> {
  await call({
    op: "answer_permission",
    session: name,
    request_id: requestId,
    option_id: optionId,
    ...(text == null ? {} : { text }),
    ...(answers == null ? {} : { answers }),
  });
}

/** Change a session's permission modes: `tools` by name, null returning one to its default (native only), and
 * `permission`, the mode of native tools that ask for themselves or of every request of other kinds. */
export async function setPermissions(
  name: string,
  tools: Record<string, PermissionMode | null>,
  permission?: PermissionMode,
): Promise<void> {
  await call({
    op: "set_permissions",
    session: name,
    tools,
    ...(permission === undefined ? {} : { default: permission }),
  });
}

/** Change a native session's sandbox; null turns it off. A running worker restarts under it, when its turn ends
 * if one runs. */
export async function setSandbox(name: string, sandbox: Sandbox | null): Promise<void> {
  await call({ op: "sandbox", session: name, sandbox });
}

/** Change a session's model: claude-sdk takes it at its next turn, a running native worker restarts on it. */
export async function setModel(name: string, model: string): Promise<void> {
  await call({ op: "set_model", session: name, model });
}

/** Turn a claude-sdk session's plan mode on or off, from its next turn on. */
export async function setPlan(name: string, plan: boolean): Promise<void> {
  await call({ op: "plan", session: name, plan });
}

/** Take a session back to the end of an earlier turn; the history keeps the turns after it, marked. */
export async function rewind(name: string, turn: string): Promise<void> {
  await call({ op: "rewind", session: name, turn });
}

/** A claude-sdk session's MCP servers as its running Claude process reports them. */
export const mcpStatus = async (name: string): Promise<McpServers> =>
  (await call({ op: "mcp_status", session: name })) as McpServers;

/** Have the running Claude process connect one MCP server again. */
export async function reconnectMcp(name: string, server: string): Promise<void> {
  await call({ op: "mcp_reconnect", session: name, server });
}

/** Change the session supervising this one; null ends supervision. */
export async function setSupervisor(name: string, supervisor: string | null): Promise<void> {
  await call({ op: "supervisor", session: name, supervisor });
}

/** Set each tag to its value, or remove it when the value is null; tags not named stay. */
export async function setTags(name: string, tags: Record<string, string | null>): Promise<void> {
  await call({ op: "tags", session: name, tags });
}

/** Summarize the session's history into a digest, outside a turn; resolve with the digest. */
export const compact = async (name: string, instructions?: string): Promise<string> =>
  (await call({
    op: "compact",
    session: name,
    ...(instructions === undefined ? {} : { instructions }),
  })) as string;

/** Move a session to another working directory, relative to its current one; the absolute path it moved to. */
export const changeDirectory = async (name: string, cwd: string): Promise<string> =>
  ((await call({ op: "cd", session: name, cwd })) as { cwd: string }).cwd;

/** Approve or decline the agent's request to move (`SessionStatus.directory_request`). */
export async function answerDirectory(name: string, approve: boolean): Promise<void> {
  await call({ op: "cd_answer", session: name, approve });
}

/** A message from you to a session while its turn runs: `interrupt` reaches the turn between its steps where the
 * engine allows it, else right after; `wait_for_turn` waits for the turn to end. */
export async function message(name: string, text: string, delivery: Delivery): Promise<void> {
  await call({ op: "message", to: name, text, delivery });
}

/** A fork of the session as a tab of it: `fork` with every tool, `btw` reading only. Resolves to its name. */
export async function fork(name: string, mode: "fork" | "btw"): Promise<string> {
  return (await call({ op: "fork", session: name, mode })) as string;
}

/** Take back your message at history `seq` before the session reads it. */
export async function withdraw(name: string, seq: number): Promise<void> {
  await call({ op: "withdraw", session: name, seq });
}

/** Send a prompt and call `onEvent` for each event of the answer. */
export async function prompt(
  name: string,
  text: string,
  onEvent: (event: SessionEvent) => void,
  attachments: string[] = [],
): Promise<void> {
  await call({ op: "prompt", session: name, text, attachments }, onEvent);
}
