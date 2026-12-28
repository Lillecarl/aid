// Generated from protocol.schema.json (python -m aid.schema) by npm run types. Do not edit.

/**
 * This interface was referenced by `AidProtocol`'s JSON-Schema
 * via the `definition` "Grant".
 */
export type Grant = "read" | "prompt" | "message" | "permissions" | "manage" | "supervise" | "private";
/**
 * This interface was referenced by `AidProtocol`'s JSON-Schema
 * via the `definition` "HookMatch".
 */
export type HookMatch = string;
/**
 * This interface was referenced by `AidProtocol`'s JSON-Schema
 * via the `definition` "McpServer".
 */
export type McpServer = McpStdio | McpHttp | McpSse;
/**
 * This interface was referenced by `AidProtocol`'s JSON-Schema
 * via the `definition` "EngineMcpServers".
 *
 * This interface was referenced by `AidProtocol`'s JSON-Schema
 * via the `definition` "McpServers-Input".
 */
export type McpServersInput = McpServer[];
/**
 * How aid answers what an agent asks permission for: an ACP agent's requests, `aid.coding`'s commands.
 */
export type PermissionMode = "allow" | "deny" | "ask" | "supervisor" | "ask_supervisor";
/**
 * How aid answers what an agent asks permission for: an ACP agent's requests, `aid.coding`'s commands.
 *
 * This interface was referenced by `AidProtocol`'s JSON-Schema
 * via the `definition` "PermissionMode".
 */
export type PermissionMode1 = "allow" | "deny" | "ask" | "supervisor" | "ask_supervisor";
/**
 * This interface was referenced by `AidProtocol`'s JSON-Schema
 * via the `definition` "AgentKind".
 */
export type AgentKind = "acp" | "native" | "claude-sdk";
/**
 * This interface was referenced by `AidProtocol`'s JSON-Schema
 * via the `definition` "AgentSpec".
 */
export type AgentSpec = AcpSpec | NativeSpec | ClaudeSdkSpec;
/**
 * This interface was referenced by `AidProtocol`'s JSON-Schema
 * via the `definition` "JsonValue".
 */
export type JsonValue = unknown;
/**
 * How aid answers what an agent asks permission for: an ACP agent's requests, `aid.coding`'s commands.
 */
export type PermissionMode2 = "allow" | "deny" | "ask" | "supervisor" | "ask_supervisor";
/**
 * This interface was referenced by `AidProtocol`'s JSON-Schema
 * via the `definition` "ToolPattern".
 */
export type ToolPattern = string;
/**
 * How aid answers what an agent asks permission for: an ACP agent's requests, `aid.coding`'s commands.
 */
export type PermissionMode3 = "allow" | "deny" | "ask" | "supervisor" | "ask_supervisor";
/**
 * When a message reaches a session that is in a turn.
 *
 * This interface was referenced by `AidProtocol`'s JSON-Schema
 * via the `definition` "Delivery".
 */
export type Delivery = "interrupt" | "wait_for_turn";
/**
 * This interface was referenced by `AidProtocol`'s JSON-Schema
 * via the `definition` "SessionEvent".
 */
export type SessionEvent =
  TextDelta | ThoughtDelta | ToolCall | PermissionRequest | PermissionDecision | Usage | Output | RemoteControl;
/**
 * This interface was referenced by `AidProtocol`'s JSON-Schema
 * via the `definition` "PermissionDecider".
 */
export type PermissionDecider =
  "person" | "policy" | "timeout" | "auto" | "cancel" | "terminal" | "plugin" | "supervisor";
/**
 * This interface was referenced by `AidProtocol`'s JSON-Schema
 * via the `definition` "HistoryItem".
 */
export type HistoryItem =
  | PromptEntry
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
  | TurnError;
/**
 * When a message reaches a session that is in a turn.
 */
export type Delivery1 = "interrupt" | "wait_for_turn";
/**
 * This interface was referenced by `AidProtocol`'s JSON-Schema
 * via the `definition` "PageReply".
 */
export type PageReply = Event | Done | Failure;
/**
 * This interface was referenced by `AidProtocol`'s JSON-Schema
 * via the `definition` "PageRequest".
 */
export type PageRequest =
  | ListSessions
  | FindSessions
  | ListAgents
  | ListModels
  | GetAccess
  | CreateSession
  | GetStatus
  | GetHistory
  | GetSummary
  | GetLive
  | Prompt
  | PersonMessage
  | PersonFork
  | WithdrawMessage
  | Cancel
  | CompactSession
  | AnswerPermission
  | SetPermissions
  | SetModel
  | SetPlan
  | Rewind
  | GetMcpStatus
  | ReconnectMcp
  | SetSandbox
  | SetSupervisor
  | SetTags
  | SetHidden
  | StartSession
  | StopSession
  | DeleteSession
  | ChangeDirectory
  | AnswerDirectory;
/**
 * When a message reaches a session that is in a turn.
 */
export type Delivery2 = "interrupt" | "wait_for_turn";

export interface AidProtocol {
  [k: string]: unknown;
}
/**
 * What a principal may do (`aid.tenancy.access`): grants over their own sessions and over everyone else's.
 *
 * This interface was referenced by `AidProtocol`'s JSON-Schema
 * via the `definition` "Access".
 */
export interface Access {
  budget: number | null;
  others: Grant[];
  own: Grant[];
  roles: string[];
  roots: string[];
  spent: number;
  unrestricted: boolean;
  user: string | null;
}
/**
 * An external ACP agent, such as `claude-agent-acp` or `opencode acp`.
 *
 * This interface was referenced by `AidProtocol`'s JSON-Schema
 * via the `definition` "AcpSpec".
 */
export interface AcpSpec {
  aid_tools?: boolean;
  /**
   * @minItems 1
   */
  command: [string, ...string[]];
  cwd: string;
  env?: {
    [k: string]: string;
  };
  hooks?: Hook[];
  inherit_env?: boolean;
  kind: "acp";
  mcp_servers?: McpServersInput;
  owner?: string | null;
  parent?: string | null;
  permission?: PermissionMode;
  permission_timeout?: number;
  supervisor?: string | null;
  supervisor_classifier?: string | null;
  supervisor_nudge_budget?: number;
  supervisor_permission_absent_timeout?: number;
  supervisor_permission_timeout?: number;
  tags?: {
    /**
     * This interface was referenced by `undefined`'s JSON-Schema definition
     * via the `patternProperty` "^[A-Za-z0-9_.:/-]{1,64}$".
     */
    [k: string]: string;
  };
  tool_permissions?: {
    [k: string]: PermissionMode1;
  };
  worker_ca?: string | null;
  worker_command?: [string, ...string[]] | null;
  worker_endpoint?: string | null;
}
/**
 * A pre-tool gate: when `tool` runs with rendered text matching `match`, refuse it with `message`.
 *
 * This interface was referenced by `AidProtocol`'s JSON-Schema
 * via the `definition` "Hook".
 */
export interface Hook {
  match: HookMatch;
  message: string;
  tool: string;
}
/**
 * This interface was referenced by `AidProtocol`'s JSON-Schema
 * via the `definition` "McpStdio".
 */
export interface McpStdio {
  channel?: boolean;
  /**
   * @minItems 1
   */
  command: [string, ...string[]];
  env?: {
    [k: string]: string;
  };
  name: string;
  type: "stdio";
}
/**
 * This interface was referenced by `AidProtocol`'s JSON-Schema
 * via the `definition` "McpHttp".
 */
export interface McpHttp {
  channel?: boolean;
  headers?: {
    [k: string]: string;
  };
  name: string;
  type: "http";
  url: string;
}
/**
 * This interface was referenced by `AidProtocol`'s JSON-Schema
 * via the `definition` "McpSse".
 */
export interface McpSse {
  channel?: boolean;
  headers?: {
    [k: string]: string;
  };
  name: string;
  type: "sse";
  url: string;
}
/**
 * This interface was referenced by `AidProtocol`'s JSON-Schema
 * via the `definition` "AgentCatalog".
 */
export interface AgentCatalog {
  agents: AgentInfo[];
  model_providers: ProviderInfo[];
  plugins: PluginInfo[];
  problems: string[];
  providers: ProviderInfo[];
  tools: ToolInfo[];
}
/**
 * This interface was referenced by `AidProtocol`'s JSON-Schema
 * via the `definition` "AgentInfo".
 */
export interface AgentInfo {
  description: string;
  module: string;
  name: string;
}
/**
 * This interface was referenced by `AidProtocol`'s JSON-Schema
 * via the `definition` "ProviderInfo".
 */
export interface ProviderInfo {
  description: string;
  module: string;
  name: string;
}
/**
 * This interface was referenced by `AidProtocol`'s JSON-Schema
 * via the `definition` "PluginInfo".
 */
export interface PluginInfo {
  autostart: boolean;
  declined: string | null;
  description: string;
  grants: Grant[] | null;
  name: string;
  path: string;
  requires: string[];
  version: string;
}
/**
 * This interface was referenced by `AidProtocol`'s JSON-Schema
 * via the `definition` "ToolInfo".
 */
export interface ToolInfo {
  description: string;
  module: string;
  name: string;
}
/**
 * A native agent: `agent`, the name of an `aid.AgentDefinition` on the plugins path, `target`, a
 * `package.module:attribute` that is an agent itself, or `instructions`, which makes the spec the agent. Exactly
 * one of them.
 *
 * This interface was referenced by `AidProtocol`'s JSON-Schema
 * via the `definition` "NativeSpec".
 */
export interface NativeSpec {
  agent?: string | null;
  aid_tools?: boolean;
  ask_autoselect_after?: number;
  cwd: string;
  env?: {
    [k: string]: string;
  };
  fresh_turns?: boolean;
  hooks?: Hook[];
  instruction_providers?: string[] | null;
  instructions?: string | null;
  kind: "native";
  max_context?: number | null;
  max_requests?: number | null;
  mcp_servers?: McpServersInput;
  model?: string | null;
  model_settings?: {
    [k: string]: JsonValue;
  };
  owner?: string | null;
  parent?: string | null;
  permission?: PermissionMode2;
  permission_timeout?: number;
  private?: Private | null;
  python_path?: string[];
  sandbox?: Sandbox | null;
  seed_history?: string | null;
  skip_instructions?: string[];
  spawn_models?: ToolPattern[] | null;
  supervisor?: string | null;
  supervisor_classifier?: string | null;
  supervisor_nudge_budget?: number;
  supervisor_permission_absent_timeout?: number;
  supervisor_permission_timeout?: number;
  tags?: {
    /**
     * This interface was referenced by `undefined`'s JSON-Schema definition
     * via the `patternProperty` "^[A-Za-z0-9_.:/-]{1,64}$".
     */
    [k: string]: string;
  };
  target?: string | null;
  tool_permissions?: {
    [k: string]: PermissionMode1;
  };
  tools?: ToolPattern[] | null;
  worker_ca?: string | null;
  worker_command?: [string, ...string[]] | null;
  worker_endpoint?: string | null;
}
/**
 * What keeps a session's content on the operator's own machines (docs/audit-campaigns.md). The daemon shows it
 * only to the operator, to plugins holding the `private` grant and to other private sessions; it messages, is
 * supervised by and has as parent or child only private sessions; and its worker refuses a model whose requests go
 * to a host not listed.
 *
 * This interface was referenced by `AidProtocol`'s JSON-Schema
 * via the `definition` "Private".
 */
export interface Private {
  /**
   * @minItems 1
   */
  hosts: [string, ...string[]];
}
/**
 * bubblewrap around what a native session's tools start (`aid.sandbox`): the filesystem read-only but the
 * session's directory and `writable`, a private /tmp. A session that asks for one never runs without it: no bwrap,
 * or no user namespaces, and the worker refuses to start; `python`'s `in-loop` mode, which no sandbox can hold, is
 * refused.
 *
 * This interface was referenced by `AidProtocol`'s JSON-Schema
 * via the `definition` "Sandbox".
 */
export interface Sandbox {
  network?: boolean;
  writable?: string[];
}
/**
 * Claude Code driven directly over NDJSON (`claude -p`), so sessions get Remote Control.
 *
 * Skeleton slice A: one process per prompt, resumed by the persisted session id. Permissions, Remote Control,
 * and CLI wiring arrive in later slices.
 *
 * This interface was referenced by `AidProtocol`'s JSON-Schema
 * via the `definition` "ClaudeSdkSpec".
 */
export interface ClaudeSdkSpec {
  aid_tools?: boolean;
  /**
   * @minItems 1
   */
  command?: [string, ...string[]];
  cwd: string;
  env?: {
    [k: string]: string;
  };
  fork_from?: string | null;
  hooks?: Hook[];
  inherit_env?: boolean;
  kind: "claude-sdk";
  mcp_servers?: McpServersInput;
  model: string;
  owner?: string | null;
  parent?: string | null;
  permission?: PermissionMode3;
  permission_timeout?: number;
  plan?: boolean;
  supervisor?: string | null;
  supervisor_classifier?: string | null;
  supervisor_nudge_budget?: number;
  supervisor_permission_absent_timeout?: number;
  supervisor_permission_timeout?: number;
  tags?: {
    /**
     * This interface was referenced by `undefined`'s JSON-Schema definition
     * via the `patternProperty` "^[A-Za-z0-9_.:/-]{1,64}$".
     */
    [k: string]: string;
  };
  tool_permissions?: {
    [k: string]: PermissionMode1;
  };
  worker_ca?: string | null;
  worker_command?: [string, ...string[]] | null;
  worker_endpoint?: string | null;
}
/**
 * A person's answer to a session's `RequestDirectory`.
 *
 * This interface was referenced by `AidProtocol`'s JSON-Schema
 * via the `definition` "AnswerDirectory".
 */
export interface AnswerDirectory {
  approve: boolean;
  id?: string;
  op: "cd_answer";
  session: string;
}
/**
 * A person's answer to a pending PermissionRequest: one of its options, or None to cancel it. `text`
 * is the person's own words: with an option, alongside the pick; alone, the whole answer, which only a
 * session whose agent reads answer text (the `ask_user` tool) takes. A form (`PermissionRequest.questions`)
 * takes `answers` with no option instead.
 *
 * This interface was referenced by `AidProtocol`'s JSON-Schema
 * via the `definition` "AnswerPermission".
 */
export interface AnswerPermission {
  answers?: {
    [k: string]: QuestionAnswer;
  } | null;
  id?: string;
  op: "answer_permission";
  option_id: string | null;
  plugin?: string | null;
  request_id: string;
  session: string;
  supervisor?: string | null;
  text?: string | null;
}
/**
 * One question's answer: option labels picked, the answerer's own words, or both.
 *
 * This interface was referenced by `AidProtocol`'s JSON-Schema
 * via the `definition` "QuestionAnswer-Input".
 */
export interface QuestionAnswer {
  picks?: string[];
  text?: string | null;
}
/**
 * An attachment a prompt carried or a tool returned, its bytes in an `AttachmentStore` by `sha256`.
 *
 * This interface was referenced by `AidProtocol`'s JSON-Schema
 * via the `definition` "AttachmentRef".
 */
export interface AttachmentRef {
  media_type: string;
  sha256: string;
}
/**
 * This interface was referenced by `AidProtocol`'s JSON-Schema
 * via the `definition` "Cancel".
 */
export interface Cancel {
  id?: string;
  op: "cancel";
  session: string;
  turn?: string | null;
}
/**
 * Move a session to another working directory: saved in its spec, and its worker restarted there if it runs.
 * Refused while a turn runs. A relative `cwd` is taken from the session's current one.
 *
 * This interface was referenced by `AidProtocol`'s JSON-Schema
 * via the `definition` "ChangeDirectory".
 */
export interface ChangeDirectory {
  cwd: string;
  id?: string;
  op: "cd";
  session: string;
}
/**
 * Summarize the session's history into a digest, outside a turn; the worker records a `compacted` lifecycle.
 *
 * This interface was referenced by `AidProtocol`'s JSON-Schema
 * via the `definition` "CompactSession".
 */
export interface CompactSession {
  id?: string;
  instructions?: string;
  op: "compact";
  session: string;
}
/**
 * This interface was referenced by `AidProtocol`'s JSON-Schema
 * via the `definition` "Cost".
 */
export interface Cost {
  amount: number;
  currency: string;
}
/**
 * This interface was referenced by `AidProtocol`'s JSON-Schema
 * via the `definition` "CreateSession".
 */
export interface CreateSession {
  id?: string;
  name: string;
  op: "create";
  spec: AgentSpec;
}
/**
 * This interface was referenced by `AidProtocol`'s JSON-Schema
 * via the `definition` "DeleteSession".
 */
export interface DeleteSession {
  id?: string;
  op: "delete";
  session: string;
}
/**
 * This interface was referenced by `AidProtocol`'s JSON-Schema
 * via the `definition` "DirCompletions".
 */
export interface DirCompletions {
  dirs: string[];
  prefix: string;
}
/**
 * This interface was referenced by `AidProtocol`'s JSON-Schema
 * via the `definition` "DirectoryRequest".
 */
export interface DirectoryRequest {
  approved: boolean;
  cwd: string;
  reason: string;
}
/**
 * This interface was referenced by `AidProtocol`'s JSON-Schema
 * via the `definition` "Done".
 */
export interface Done {
  data: {
    [k: string]: unknown;
  };
  id: string;
  reply: "done";
}
/**
 * This interface was referenced by `AidProtocol`'s JSON-Schema
 * via the `definition` "Entry".
 */
export interface Entry {
  dir: boolean;
  name: string;
  size: number | null;
}
/**
 * This interface was referenced by `AidProtocol`'s JSON-Schema
 * via the `definition` "Event".
 */
export interface Event {
  event: SessionEvent;
  id: string;
  reply: "event";
}
/**
 * This interface was referenced by `AidProtocol`'s JSON-Schema
 * via the `definition` "TextDelta".
 */
export interface TextDelta {
  text: string;
  type: "text";
}
/**
 * This interface was referenced by `AidProtocol`'s JSON-Schema
 * via the `definition` "ThoughtDelta".
 */
export interface ThoughtDelta {
  text: string;
  type: "thought";
}
/**
 * A tool call starting, or an update to it: fields left empty keep what an earlier event of the call said.
 *
 * This interface was referenced by `AidProtocol`'s JSON-Schema
 * via the `definition` "ToolCall".
 */
export interface ToolCall {
  attachments: AttachmentRef[];
  diffs: ToolDiff[];
  input: {
    [k: string]: unknown;
  };
  kind: string | null;
  output: string | null;
  paths: string[];
  status: string | null;
  title: string | null;
  tool: string | null;
  tool_call_id: string;
  type: "tool_call";
}
/**
 * This interface was referenced by `AidProtocol`'s JSON-Schema
 * via the `definition` "ToolDiff".
 */
export interface ToolDiff {
  new: string;
  old: string | null;
  path: string;
}
/**
 * The agent asks before a tool call, and waits for a PermissionDecision. A session whose permission mode is
 * `ask` waits for a person to answer it (`AnswerPermission`). A question from the `ask_user` tool is the
 * same shape: `tool_name` is the tool, `title` the question, `options` its alternatives (possibly none).
 * A form (`questions`) offers no options: it is answered by `answers`, or cancelled.
 *
 * This interface was referenced by `AidProtocol`'s JSON-Schema
 * via the `definition` "PermissionRequest".
 */
export interface PermissionRequest {
  input: {
    [k: string]: unknown;
  };
  kind: string | null;
  mode: PermissionMode1 | null;
  options: PermissionChoice[];
  plan: string | null;
  questions: Question[] | null;
  request_id: string;
  title: string | null;
  tool_call_id: string;
  tool_name: string | null;
  type: "permission_request";
}
/**
 * This interface was referenced by `AidProtocol`'s JSON-Schema
 * via the `definition` "PermissionChoice".
 */
export interface PermissionChoice {
  kind: string;
  name: string;
  option_id: string;
  recommended: boolean;
}
/**
 * One question of a form an agent asks (Claude's AskUserQuestion).
 *
 * This interface was referenced by `AidProtocol`'s JSON-Schema
 * via the `definition` "Question".
 */
export interface Question {
  header: string | null;
  multi_select: boolean;
  options: QuestionOption[];
  question: string;
}
/**
 * This interface was referenced by `AidProtocol`'s JSON-Schema
 * via the `definition` "QuestionOption".
 */
export interface QuestionOption {
  description: string | null;
  label: string;
}
/**
 * This interface was referenced by `AidProtocol`'s JSON-Schema
 * via the `definition` "PermissionDecision".
 */
export interface PermissionDecision {
  answers: {
    [k: string]: QuestionAnswer1;
  } | null;
  by: PermissionDecider;
  option_id: string | null;
  plugin: string | null;
  request_id: string;
  supervisor: string | null;
  text: string | null;
  type: "permission_decision";
}
/**
 * One question's answer: option labels picked, the answerer's own words, or both.
 *
 * This interface was referenced by `AidProtocol`'s JSON-Schema
 * via the `definition` "QuestionAnswer-Output".
 */
export interface QuestionAnswer1 {
  picks: string[];
  text: string | null;
}
/**
 * Tokens a turn used, as its agent reports them; sent just before the turn's Output. None where the agent
 * says nothing.
 *
 * What "the turn" covers differs by agent (measured 2026-09):
 * - claude-agent-acp 0.75.1: every model call of the turn, subagents included.
 * - opencode 1.x: the turn's last model response only.
 * - Native: the run, every request. `input_tokens` follows the provider: Chat Completions counts cache reads
 *   in it, Anthropic's Messages API does not.
 * - claude-sdk (Claude Code 2.1.346, measured 2026-12-14): every model call of the turn, subagents included:
 *   what the session totals in `result.modelUsage` grew by. `requests` counts the main agent's alone
 *   (`num_turns`). Tokens and cost are None when the totals before are unknown (a fork's first turn, a resumed
 *   session from before aid kept them). `context_used` is the main agent's last request, output included;
 *   `context_size` its model's `contextWindow`.
 *
 * `context_used`/`context_size` come from the agent's own report for ACP. The native backend sets them
 * itself: `context_size` is the session's context gauge (`max_context`, half the model window by default) and
 * `context_used` is aid's rough estimate of the send view, since the engine reports no window of its own.
 *
 * This interface was referenced by `AidProtocol`'s JSON-Schema
 * via the `definition` "Usage".
 */
export interface Usage {
  agent: string | null;
  cache_read_tokens: number | null;
  cache_write_tokens: number | null;
  context_size: number | null;
  context_used: number | null;
  cost: Cost | null;
  input_tokens: number | null;
  models: string[];
  output_tokens: number | null;
  requests: number | null;
  session_cost: Cost | null;
  thought_tokens: number | null;
  type: "usage";
}
/**
 * Final event of a prompt. `output` is text for ACP and the agent's typed output for native.
 *
 * This interface was referenced by `AidProtocol`'s JSON-Schema
 * via the `definition` "Output".
 */
export interface Output {
  anchor: string | null;
  output: JsonValue;
  stop_reason: string;
  type: "output";
}
/**
 * Claude Code's Remote Control bridge for the turn: join it in a browser or over the connect URL.
 *
 * This interface was referenced by `AidProtocol`'s JSON-Schema
 * via the `definition` "RemoteControl".
 */
export interface RemoteControl {
  connect_url: string;
  session_url: string;
  type: "remote_control";
}
/**
 * This interface was referenced by `AidProtocol`'s JSON-Schema
 * via the `definition` "Failure".
 */
export interface Failure {
  code: string;
  id: string;
  message: string;
  reply: "failure";
}
/**
 * This interface was referenced by `AidProtocol`'s JSON-Schema
 * via the `definition` "FileActivity".
 */
export interface FileActivity {
  last_seq: number;
  path: string;
  reads: number;
  writes: number;
}
/**
 * This interface was referenced by `AidProtocol`'s JSON-Schema
 * via the `definition` "FileView".
 */
export interface FileView {
  highlights: [number, number, string][] | null;
  path: string;
  size: number;
  text: string | null;
  truncated: boolean;
}
/**
 * The sessions `query` matches, without hidden ones, a page at a time (`aid.session_query.find`). Terms:
 * a word (a tag key or a part of the name), `key=value`, `is:hidden|running|working|stopped`. A working session is
 * on every first page.
 *
 * This interface was referenced by `AidProtocol`'s JSON-Schema
 * via the `definition` "FindSessions".
 */
export interface FindSessions {
  after?: string | null;
  id?: string;
  limit?: number;
  op: "find_sessions";
  query?: string;
}
/**
 * The sender's `Access`.
 *
 * This interface was referenced by `AidProtocol`'s JSON-Schema
 * via the `definition` "GetAccess".
 */
export interface GetAccess {
  id?: string;
  op: "access";
}
/**
 * A page of a session's history: the newest entries before `before`, the oldest after `after`, or the
 * newest of all when neither is given.
 *
 * This interface was referenced by `AidProtocol`'s JSON-Schema
 * via the `definition` "GetHistory".
 */
export interface GetHistory {
  after?: number | null;
  before?: number | null;
  id?: string;
  limit?: number;
  op: "history";
  session: string;
  wait?: number;
}
/**
 * The `usertee` output the daemon still holds for a session, as a `LiveChunk`: the newest characters of the
 * turn it last came in. Never recorded, so gone with the daemon.
 *
 * This interface was referenced by `AidProtocol`'s JSON-Schema
 * via the `definition` "GetLive".
 */
export interface GetLive {
  id?: string;
  op: "live";
  session: string;
}
/**
 * A claude-sdk session's MCP servers as its running Claude process reports them (`McpServers` in `Done.data`).
 * Starts nothing: with no process running the answer says so.
 *
 * This interface was referenced by `AidProtocol`'s JSON-Schema
 * via the `definition` "GetMcpStatus".
 */
export interface GetMcpStatus {
  id?: string;
  op: "mcp_status";
  session: string;
}
/**
 * This interface was referenced by `AidProtocol`'s JSON-Schema
 * via the `definition` "GetStatus".
 */
export interface GetStatus {
  id?: string;
  op: "status";
  session: string;
}
/**
 * This interface was referenced by `AidProtocol`'s JSON-Schema
 * via the `definition` "GetSummary".
 */
export interface GetSummary {
  id?: string;
  op: "summary";
  session: string;
}
/**
 * This interface was referenced by `AidProtocol`'s JSON-Schema
 * via the `definition` "HistoryEntry".
 */
export interface HistoryEntry {
  at: number;
  item: HistoryItem;
  seq: number;
  turn: string;
}
/**
 * This interface was referenced by `AidProtocol`'s JSON-Schema
 * via the `definition` "PromptEntry".
 */
export interface PromptEntry {
  attachments: AttachmentRef[];
  text: string;
  type: "prompt";
}
/**
 * A message another session, or a person, sent to this one.
 *
 * This interface was referenced by `AidProtocol`'s JSON-Schema
 * via the `definition` "MessageEntry".
 */
export interface MessageEntry {
  delivery: Delivery1;
  sender: string | null;
  text: string;
  type: "message";
}
/**
 * A worker started, and what its backend said about itself. The daemon records one per start.
 *
 * This interface was referenced by `AidProtocol`'s JSON-Schema
 * via the `definition` "Started".
 */
export interface Started {
  agent: string | null;
  agent_session: string | null;
  model: string | null;
  pid: number;
  resumed: boolean;
  type: "started";
}
/**
 * Something happened to the agent's session outside a prompt: it compacted its context, the session moved
 * directory, it changed its sandbox or model, or the engine started a turn by itself (`woke`, that turn's first
 * entry).
 *
 * This interface was referenced by `AidProtocol`'s JSON-Schema
 * via the `definition` "Lifecycle".
 */
export interface Lifecycle {
  detail: string | null;
  event:
    | "compacted"
    | "cleared"
    | "ended"
    | "model"
    | "moved"
    | "planning"
    | "rewound"
    | "sandboxed"
    | "supervised"
    | "woke";
  summary: string | null;
  type: "lifecycle";
}
/**
 * A line a plugin or the operator wrote into the session's history, outside any turn: what a driver did for
 * the session (a review run's progress). The agent never sees it; no model runs for it.
 *
 * This interface was referenced by `AidProtocol`'s JSON-Schema
 * via the `definition` "Note".
 */
export interface Note {
  by: string | null;
  text: string;
  type: "note";
}
/**
 * A person took back their message at `seq` before the session read it.
 *
 * This interface was referenced by `AidProtocol`'s JSON-Schema
 * via the `definition` "Withdrawn".
 */
export interface Withdrawn {
  seq: number;
  type: "withdrawn";
}
/**
 * A prompt that ended in a Failure rather than an Output.
 *
 * This interface was referenced by `AidProtocol`'s JSON-Schema
 * via the `definition` "TurnError".
 */
export interface TurnError {
  code: string;
  message: string;
  type: "error";
}
/**
 * This interface was referenced by `AidProtocol`'s JSON-Schema
 * via the `definition` "HistoryPage".
 */
export interface HistoryPage {
  entries: HistoryEntry[];
  has_newer: boolean;
  has_older: boolean;
  total: number;
}
/**
 * The `aid.AgentDefinition`s on the daemon's plugins path.
 *
 * This interface was referenced by `AidProtocol`'s JSON-Schema
 * via the `definition` "ListAgents".
 */
export interface ListAgents {
  id?: string;
  op: "agents";
}
/**
 * Model providers (`aid.ModelProvider` plugins, aid's built-in ones, and models.dev's) and, for `provider`,
 * the models it serves. Answered from a subprocess (`python -m aid.model_lists`): the daemon imports no plugin.
 *
 * This interface was referenced by `AidProtocol`'s JSON-Schema
 * via the `definition` "ListModels".
 */
export interface ListModels {
  id?: string;
  op: "models";
  provider?: string | null;
}
/**
 * Every session the caller may see, the most recently active first, hidden ones too (`SessionInfo.hidden`).
 *
 * This interface was referenced by `AidProtocol`'s JSON-Schema
 * via the `definition` "ListSessions".
 */
export interface ListSessions {
  id?: string;
  op: "list";
}
/**
 * Output an agent piped through `usertee` (`aid/usertee.py`), for a person to watch: published on its
 * session's live topic, and the answer to `GetLive`. `turn` is the turn it came in, None outside one. Advisory
 * and never recorded: a dropped chunk is gone.
 *
 * This interface was referenced by `AidProtocol`'s JSON-Schema
 * via the `definition` "LiveChunk".
 */
export interface LiveChunk {
  text: string;
  turn: string | null;
}
/**
 * One MCP server as the engine reports it (claude-sdk: `mcp_status`, 2.1.346). Its configuration stays out:
 * it holds commands and can hold headers.
 *
 * This interface was referenced by `AidProtocol`'s JSON-Schema
 * via the `definition` "McpServerState".
 */
export interface McpServerState {
  error: string | null;
  name: string;
  status: string;
  tools: string[];
}
/**
 * `GetMcpStatus`'s answer. Lists every server the process has, those aid never configured included (a
 * `claude` wrapper's own).
 *
 * This interface was referenced by `AidProtocol`'s JSON-Schema
 * via the `definition` "McpServers-Output".
 */
export interface McpServers {
  running: boolean;
  servers: McpServerState[];
}
/**
 * USD per million tokens. A missing cache price bills those tokens as plain input.
 *
 * This interface was referenced by `AidProtocol`'s JSON-Schema
 * via the `definition` "ModelCost".
 */
export interface ModelCost {
  cache_read: number | null;
  cache_write: number | null;
  input: number;
  output: number;
}
/**
 * One model a provider serves, as its own list says, with models.dev filling what that list leaves out. None
 * is unknown.
 *
 * This interface was referenced by `AidProtocol`'s JSON-Schema
 * via the `definition` "ModelEntry".
 */
export interface ModelEntry {
  context: number | null;
  cost: ModelCost | null;
  decides: boolean | null;
  id: string;
  name: string | null;
  output: number | null;
  reasoning: boolean | null;
  tools: boolean | null;
  unsupported: string | null;
}
/**
 * This interface was referenced by `AidProtocol`'s JSON-Schema
 * via the `definition` "ModelListing".
 */
export interface ModelListing {
  providers: ProviderModels[];
}
/**
 * This interface was referenced by `AidProtocol`'s JSON-Schema
 * via the `definition` "ProviderModels".
 */
export interface ProviderModels {
  description: string;
  has_key: boolean;
  key_env: string | null;
  models: ModelEntry[] | null;
  name: string;
  problem: string | null;
  source: "plugin" | "builtin" | "catalog";
}
/**
 * This interface was referenced by `AidProtocol`'s JSON-Schema
 * via the `definition` "Prompt".
 */
export interface Prompt {
  attachments?: string[];
  id?: string;
  op: "prompt";
  session: string;
  text: string;
}
/**
 * A person's message to a session, from the page. aid web sends it on as a `SendMessage` with no sender: the
 * page cannot name one. Never on the daemon's sockets.
 *
 * This interface was referenced by `AidProtocol`'s JSON-Schema
 * via the `definition` "PersonMessage".
 */
export interface PersonMessage {
  delivery?: Delivery2;
  id?: string;
  op: "message";
  text: string;
  to: string;
}
/**
 * A person's fork of a session, from the page: aid web sends it on as a `CallPlugin` of the forks plugin's
 * `person_fork`, as the operator. `fork` keeps every tool; `btw` only reads. Done's data is the new name. Never on
 * the daemon's sockets.
 *
 * This interface was referenced by `AidProtocol`'s JSON-Schema
 * via the `definition` "PersonFork".
 */
export interface PersonFork {
  id?: string;
  mode: "fork" | "btw";
  op: "fork";
  session: string;
}
/**
 * Take back a person's message (sender None) the session has not read yet, by its history `seq`. Control
 * and the page only: an agent or plugin could otherwise drop another sender's relay.
 *
 * This interface was referenced by `AidProtocol`'s JSON-Schema
 * via the `definition` "WithdrawMessage".
 */
export interface WithdrawMessage {
  id?: string;
  op: "withdraw";
  seq: number;
  session: string;
}
/**
 * Change a session's permission modes: `default`, the spec's `permission`, and `tools` by name (None returns a
 * tool to its default). Saved in the spec; a running worker applies them to its next
 * request (claude-sdk: its next prompt), while a request already waiting keeps its own.
 *
 * This interface was referenced by `AidProtocol`'s JSON-Schema
 * via the `definition` "SetPermissions".
 */
export interface SetPermissions {
  default?: PermissionMode1 | null;
  id?: string;
  op: "set_permissions";
  session: string;
  tools?: {
    [k: string]: PermissionMode1 | null;
  };
}
/**
 * Change a session's model (`spec.model`): saved in its spec. A running worker whose backend changes it live
 * (`Hello.sets_model`: claude-sdk) takes it at its next turn; any other restarts, at once when idle, else when its
 * turn ends. Refused for ACP sessions, whose agent picks its own model.
 *
 * This interface was referenced by `AidProtocol`'s JSON-Schema
 * via the `definition` "SetModel".
 */
export interface SetModel {
  id?: string;
  model: string;
  op: "set_model";
  session: string;
}
/**
 * Turn a claude-sdk session's plan mode on or off (`ClaudeSdkSpec.plan`): saved in its spec; a running worker
 * applies it at its next turn, with no restart.
 *
 * This interface was referenced by `AidProtocol`'s JSON-Schema
 * via the `definition` "SetPlan".
 */
export interface SetPlan {
  id?: string;
  op: "plan";
  plan: boolean;
  session: string;
}
/**
 * Take a session back to the end of an earlier turn: the agent goes on from there, as if the turns after it never
 * ran. aid's history keeps them, and a `Lifecycle(rewound)` entry, detail that turn, marks the point. Needs the
 * turn's `Output.anchor` (claude-sdk); refused while a turn runs.
 *
 * This interface was referenced by `AidProtocol`'s JSON-Schema
 * via the `definition` "Rewind".
 */
export interface Rewind {
  anchor?: string | null;
  id?: string;
  op: "rewind";
  session: string;
  turn: string;
}
/**
 * Have a claude-sdk session's running Claude process connect one MCP server again; refused `mcp_failed` with
 * Claude's reason ("Connection closed").
 *
 * This interface was referenced by `AidProtocol`'s JSON-Schema
 * via the `definition` "ReconnectMcp".
 */
export interface ReconnectMcp {
  id?: string;
  op: "mcp_reconnect";
  server: string;
  session: string;
}
/**
 * Change a native session's sandbox (`NativeSpec.sandbox`; None turns it off): saved in its spec, and a
 * running worker restarts under it, at once when idle, else when its turn ends. Refused when bwrap cannot run
 * the new sandbox here.
 *
 * This interface was referenced by `AidProtocol`'s JSON-Schema
 * via the `definition` "SetSandbox".
 */
export interface SetSandbox {
  id?: string;
  op: "sandbox";
  sandbox: Sandbox | null;
  session: string;
}
/**
 * Change the session that supervises this one (`spec.supervisor`; None ends supervision): saved in its spec,
 * under the link's rules at creation (the supervisor exists, is not this session, closes no cycle). The worker
 * keeps running: the supervision plugin picks the change up from the session list.
 *
 * This interface was referenced by `AidProtocol`'s JSON-Schema
 * via the `definition` "SetSupervisor".
 */
export interface SetSupervisor {
  id?: string;
  op: "supervisor";
  session: string;
  supervisor: string | null;
}
/**
 * Change a session's tags (`spec.tags`): each key set to its value, or removed when the value is None; tags not
 * named stay. Saved in its spec; the worker keeps running.
 *
 * This interface was referenced by `AidProtocol`'s JSON-Schema
 * via the `definition` "SetTags".
 */
export interface SetTags {
  id?: string;
  op: "tags";
  session: string;
  tags: {
    /**
     * This interface was referenced by `undefined`'s JSON-Schema definition
     * via the `patternProperty` "^[A-Za-z0-9_.:/-]{1,64}$".
     */
    [k: string]: string | null;
  };
}
/**
 * Hide a session from lists, saying why, or show it again (None). A prompt, a message or a start shows it
 * again by itself.
 *
 * This interface was referenced by `AidProtocol`'s JSON-Schema
 * via the `definition` "SetHidden".
 */
export interface SetHidden {
  id?: string;
  op: "hide";
  reason?: string | null;
  session: string;
}
/**
 * Start a stopped session's worker without a turn. A running one is left be.
 *
 * This interface was referenced by `AidProtocol`'s JSON-Schema
 * via the `definition` "StartSession".
 */
export interface StartSession {
  id?: string;
  op: "start";
  session: string;
}
/**
 * Stop the worker and keep the session's state, so the next prompt starts it again.
 *
 * This interface was referenced by `AidProtocol`'s JSON-Schema
 * via the `definition` "StopSession".
 */
export interface StopSession {
  id?: string;
  op: "stop";
  session: string;
}
/**
 * A message in history the session has not read yet.
 *
 * This interface was referenced by `AidProtocol`'s JSON-Schema
 * via the `definition` "QueuedMessage".
 */
export interface QueuedMessage {
  delivery: Delivery;
  sender: string | null;
  seq: number;
  text: string;
}
/**
 * What aid web sends the page. Only the definitions matter; this model names them.
 *
 * This interface was referenced by `AidProtocol`'s JSON-Schema
 * via the `definition` "Received".
 */
export interface Received {
  access: Access;
  agent_catalog: AgentCatalog;
  dir_completions: DirCompletions;
  file_entry: Entry;
  file_view: FileView;
  history_entry: HistoryEntry;
  history_item: HistoryItem;
  history_page: HistoryPage;
  live_chunk: LiveChunk;
  mcp_servers: McpServers;
  model_listing: ModelListing;
  page_reply: PageReply;
  session_event: SessionEvent;
  session_info: SessionInfo;
  session_status: SessionStatus;
  session_summary: SessionSummary;
  stream_chunk: StreamChunk;
}
/**
 * This interface was referenced by `AidProtocol`'s JSON-Schema
 * via the `definition` "SessionInfo".
 */
export interface SessionInfo {
  active_at: number;
  attention: string | null;
  hidden: string | null;
  kind: AgentKind;
  name: string;
  owner: string | null;
  parent: string | null;
  permissions: number;
  private: boolean;
  running: boolean;
  supervisor: string | null;
  tags: {
    [k: string]: string;
  };
  working: boolean;
}
/**
 * What a session is doing now, and what it runs. Never env values or MCP headers: those hold credentials.
 *
 * This interface was referenced by `AidProtocol`'s JSON-Schema
 * via the `definition` "SessionStatus".
 */
export interface SessionStatus {
  agent: string | null;
  agent_session: string | null;
  aid_tools: boolean;
  attention: string | null;
  busy: boolean;
  context_size: number | null;
  context_used: number | null;
  cost: {
    [k: string]: number;
  };
  cwd: string;
  directory_request: DirectoryRequest | null;
  kind: AgentKind;
  mcp_servers: string[];
  model: string | null;
  name: string;
  owner: string | null;
  parent: string | null;
  pending: number;
  permission: PermissionMode1 | null;
  permissions: PermissionRequest[];
  pid: number | null;
  plan: boolean | null;
  private: boolean;
  queued: QueuedMessage[];
  running: boolean;
  runs: string;
  sandbox: Sandbox | null;
  supervisor: string | null;
  tools: ToolMode[];
  working: boolean;
}
/**
 * This interface was referenced by `AidProtocol`'s JSON-Schema
 * via the `definition` "ToolMode".
 */
export interface ToolMode {
  asks: boolean;
  group: string;
  mode: PermissionMode1 | null;
  name: string;
  set: boolean;
}
/**
 * A session's whole history, totalled. Token counts sum each turn's Usage, so they cover what the agents
 * reported and nothing more (see Usage).
 *
 * This interface was referenced by `AidProtocol`'s JSON-Schema
 * via the `definition` "SessionSummary".
 */
export interface SessionSummary {
  agent_sessions: string[];
  cache_read_tokens: number;
  cache_write_tokens: number;
  cost: {
    [k: string]: number;
  };
  files: FileActivity[];
  input_tokens: number;
  models: {
    [k: string]: number;
  };
  output_tokens: number;
  requests: number;
  starts: number;
  thought_tokens: number;
  turns: number;
}
/**
 * A text or thinking delta of a running turn, published on its session's stream topic for every watcher, not
 * only the client that prompted: a page with the chat open shows it until history records the joined block.
 * Advisory: a dropped chunk shows late, when the block lands in history.
 *
 * This interface was referenced by `AidProtocol`'s JSON-Schema
 * via the `definition` "StreamChunk".
 */
export interface StreamChunk {
  event: TextDelta | ThoughtDelta;
  turn: string;
}
/**
 * What the page sends aid web.
 *
 * This interface was referenced by `AidProtocol`'s JSON-Schema
 * via the `definition` "Sent".
 */
export interface Sent {
  agent_spec: AgentSpec;
  page_request: PageRequest;
}
