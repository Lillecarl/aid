<script lang="ts">
  import { onMount } from "svelte";
  import * as api from "./api";
  import type { McpServers, SessionStatus, SessionSummary } from "./api";
  import { costLine, tokens } from "./usage";

  let { name }: { name: string } = $props();

  let status: SessionStatus | null = $state(null);
  let summary: SessionSummary | null = $state(null);
  let problem = $state("");

  let mcp: McpServers | null = $state(null);
  let mcpProblem = $state("");
  let reconnecting = $state("");

  async function servers(): Promise<void> {
    try {
      mcp = await api.mcpStatus(name);
      mcpProblem = "";
    } catch (e) {
      mcpProblem = e instanceof Error ? e.message : String(e);
    }
  }

  async function reconnect(server: string): Promise<void> {
    reconnecting = server;
    try {
      await api.reconnectMcp(name, server);
      mcpProblem = "";
    } catch (e) {
      mcpProblem = e instanceof Error ? e.message : String(e);
    } finally {
      reconnecting = "";
    }
    await servers();
  }

  async function total(): Promise<void> {
    try {
      summary = await api.summary(name);
    } catch (e) {
      problem = e instanceof Error ? e.message : String(e);
    }
  }

  // Mounted only while its tab is shown. The totals change when a turn ends or a worker starts, which the
  // status stream reports.
  onMount(() =>
    api.followStatus(
      name,
      (data) => {
        const changed = !status || status.working !== data.working || status.running !== data.running;
        status = data;
        if (changed && !data.working) void total();
        // Claude starts its process, and with it the servers, at a turn: ask again when one ends.
        if (changed && reportsServers(data)) void servers();
      },
      (text) => (problem = text),
    ),
  );

  // A native session's servers are its own spec's; Claude also lists servers aid never configured.
  const reportsServers = (s: SessionStatus): boolean =>
    s.kind === "claude-sdk" || (s.kind === "native" && s.mcp_servers.length > 0);

  const plural = (n: number, noun: string): string => `${n} ${noun}${n === 1 ? "" : "s"}`;

  const entries = (record: Record<string, number>): [string, number][] =>
    Object.entries(record).sort(([, a], [, b]) => b - a);
</script>

{#if problem}<p class="problem">{problem}</p>{/if}
{#if status === null}
  <p class="muted">Loading…</p>
{:else}
  <dl>
    <dt>State</dt>
    <dd>
      {status.running ? (status.working ? "running a turn" : "idle") : "stopped"}
      {#if status.pid !== null}<span class="muted">(pid {status.pid})</span>{/if}
    </dd>
    {#if status.attention}
      <dt>Asks for you</dt>
      <dd>{status.attention}</dd>
    {/if}
    <dt>Cost</dt>
    <dd data-testid="status-cost">{costLine(status.cost) || "none reported"}</dd>
    <dt>Waiting messages</dt>
    <dd>{status.pending}</dd>
    <dt>Kind</dt>
    <dd>{status.kind}</dd>
    <dt>Agent</dt>
    <dd>{status.agent ?? "not reported"}</dd>
    <dt>Model</dt>
    <dd>{status.model ?? "not reported"}</dd>
    <dt>Agent session</dt>
    <dd>{#if status.agent_session}<code>{status.agent_session}</code>{:else}none{/if}</dd>
    <dt>Runs</dt>
    <dd><code>{status.runs}</code></dd>
    <dt>Owner</dt>
    <dd data-testid="status-owner">{status.owner ?? "the operator"}</dd>
    <dt>Directory</dt>
    <dd><code>{status.cwd}</code></dd>
    <dt>MCP servers</dt>
    <dd>{status.mcp_servers.length ? status.mcp_servers.join(", ") : "none"}</dd>
    <dt>aid tools</dt>
    <dd>{status.aid_tools ? "on" : "off"}</dd>
  </dl>
{/if}

{#if status && reportsServers(status)}
  <h3>MCP servers, as {status.kind === "claude-sdk" ? "Claude has" : "the session has"} them <button data-testid="mcp-refresh" onclick={() => void servers()}>Refresh</button></h3>
  {#if mcpProblem}<p class="problem" data-testid="mcp-problem">{mcpProblem}</p>{/if}
  {#if mcp === null}
    <p class="muted">Loading…</p>
  {:else if !mcp.running}
    <p class="muted" data-testid="mcp-not-running">
      {status.kind === "claude-sdk" ? "Claude is" : "The session is"} not running now; its servers connect when it starts.
    </p>
  {:else}
    <table data-testid="mcp-servers">
      <thead><tr><th>Server</th><th>State</th><th>Tools</th><th></th></tr></thead>
      <tbody>
        {#each mcp.servers as server (server.name)}
          <tr data-testid="mcp-server">
            <td><code>{server.name}</code></td>
            <td class:problem={server.status === "failed"}>
              {server.status}{#if server.error}: {server.error}{/if}
            </td>
            <td>{server.tools.length}</td>
            <td>
              <button
                data-testid="mcp-reconnect"
                disabled={reconnecting !== ""}
                onclick={() => void reconnect(server.name)}
              >
                {reconnecting === server.name ? "Reconnecting…" : "Reconnect"}
              </button>
            </td>
          </tr>
        {/each}
      </tbody>
    </table>
  {/if}
{/if}

{#if summary}
  <h3>All turns</h3>
  <p class="muted">What the agents reported; how much a turn's count covers differs by agent.</p>
  <dl>
    <dt>Turns</dt>
    <dd>{summary.turns} <span class="muted">({plural(summary.starts, "worker start")})</span></dd>
    <dt>Tokens</dt>
    <dd>
      {tokens(summary.input_tokens)} in · {tokens(summary.output_tokens)} out · {tokens(summary.cache_read_tokens)}
      cached · {tokens(summary.cache_write_tokens)} cache written
      {#if summary.requests}<span class="muted">({plural(summary.requests, "request")})</span>{/if}
    </dd>
    <dt>Models</dt>
    <dd>
      {#each entries(summary.models) as [model, turns], i (model)}{i ? ", " : ""}{model}
        <span class="muted">({plural(turns, "turn")})</span>{:else}none reported{/each}
    </dd>
    <dt>Cost</dt>
    <dd>{costLine(summary.cost) || "none reported"}</dd>
    <dt>Agent sessions</dt>
    <dd>
      {#each summary.agent_sessions as id (id)}<code>{id}</code><br />{:else}none{/each}
    </dd>
  </dl>

  <h3>Files</h3>
  {#if summary.files.length}
    <table>
      <thead><tr><th>Path</th><th>Reads</th><th>Writes</th></tr></thead>
      <tbody>
        {#each summary.files as file (file.path)}
          <tr><td><code>{file.path}</code></td><td>{file.reads || ""}</td><td>{file.writes || ""}</td></tr>
        {/each}
      </tbody>
    </table>
  {:else}
    <p class="muted">No tool call has named a file.</p>
  {/if}
{/if}

<style>
  dl {
    display: grid;
    grid-template-columns: max-content 1fr;
    gap: 0.4rem 1rem;
    margin: 0;
  }
  dt {
    color: var(--muted);
  }
  dd {
    margin: 0;
    overflow-wrap: anywhere;
  }
  h3 {
    font-size: 0.95rem;
    margin: 1.2rem 0 0.3rem;
  }
  table {
    border-collapse: collapse;
    font-size: 0.9em;
  }
  th,
  td {
    text-align: left;
    padding: 0.15rem 0.8rem 0.15rem 0;
    border-bottom: 1px solid var(--line);
  }
  td:not(:first-child),
  th:not(:first-child) {
    text-align: right;
  }
  td code {
    overflow-wrap: anywhere;
  }
  .muted {
    color: var(--muted);
  }
  .problem {
    color: var(--bad);
  }
</style>
