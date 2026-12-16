<script lang="ts">
  import { onMount } from "svelte";
  import * as api from "./lib/api";
  import type { SessionInfo } from "./lib/api";
  import CreateSession from "./lib/CreateSession.svelte";
  import { linkedOnly, windowTitle } from "./lib/links";
  import Session from "./lib/Session.svelte";
  import SessionList from "./lib/SessionList.svelte";
  import { matches, parseFilter } from "./lib/tags";

  let email = $state("");
  let held: api.Access | null = $state(null);
  const spend = $derived(spendLine(held));
  const overBudget = $derived(spentAll(held));

  function spentAll(a: api.Access | null): boolean {
    return a !== null && !a.unrestricted && a.budget !== null && a.spent >= a.budget;
  }

  // The month's spend, for a person under a policy; the operator and a daemon without one have no meter.
  function spendLine(a: api.Access | null): string {
    if (a === null || a.unrestricted) return "";
    const spent = `$${a.spent.toFixed(2)}`;
    return a.budget === null ? `${spent} this month` : `${spent} of $${a.budget.toFixed(2)} this month`;
  }
  let list: SessionInfo[] = $state([]);
  let current: string | null = $state(null);
  let error = $state("");
  // Supervisors and their classifiers live as tabs under the sessions they watch; the list can still show them.
  let showLinked = $state(false);
  const hidden = $derived(linkedOnly(list));
  let filter = $state("");
  const terms = $derived(parseFilter(filter));
  // A search reaches every session, linked ones too: a campaign's children are found by name. A working session
  // is always listed, on top, whatever the filter says (User's rule): what is at work must be in view.
  const listed = $derived([
    ...list.filter((s) => s.working),
    ...list.filter(
      (s) => !s.working && (showLinked || terms.length > 0 || !hidden.has(s.name)) && matches(s, terms),
    ),
  ]);

  // The window title says what the open session does and how many others wait on a person, so another browser
  // tab, the taskbar and a screen reader all see it. One owner: several Chats stay mounted.
  $effect(() => {
    document.title = windowTitle(list, current);
  });

  async function refresh(): Promise<void> {
    try {
      list = await api.sessions();
      error = "";
    } catch (e) {
      error = String(e);
    }
  }

  async function logout(): Promise<void> {
    await api.logout();
    location.href = "/";
  }

  onMount(() => {
    void api.me().then((me) => (email = me.email));
    // Sessions start, stop and appear from other pages and the CLI too, so the list follows the daemon.
    // Each turn's start and end changes the list, so spend refreshes with it.
    return api.followSessions(
      (sessions) => {
        list = sessions;
        void api.access().then(
          (a) => (held = a),
          () => (held = null),
        );
      },
      (problem) => (error = problem),
    );
  });
</script>

<header>
  <strong>aid</strong>
  <span class="who" data-testid="user-email">{email}</span>
  {#if spend}<span class="spend" class:over={overBudget} data-testid="user-spend">{spend}</span>{/if}
  <button type="button" onclick={logout}>Log out</button>
</header>
<main>
  <aside>
    <h2>Sessions</h2>
    <input
      class="filter"
      type="search"
      placeholder="name, tag or key=value …"
      aria-label="Filter sessions by name or tag"
      data-testid="tag-filter"
      bind:value={filter}
    />
    <SessionList
      sessions={listed}
      {current}
      onselect={(name) => (current = name)}
      empty={terms.length > 0 ? "No session matches." : undefined}
    />
    {#if hidden.size > 0}
      <button type="button" class="linked" data-testid="show-linked" onclick={() => (showLinked = !showLinked)}
        >{showLinked ? "Hide" : "Show"} {hidden.size} linked session{hidden.size === 1 ? "" : "s"}</button
      >
    {/if}
    {#if error}<p class="error">{error}</p>{/if}
    <CreateSession
      oncreated={async (name) => {
        await refresh();
        current = name;
      }}
    />
  </aside>
  <section>
    {#if current === null}
      <p class="empty">Select or create a session.</p>
    {:else}
      {#key current}
        <Session
          name={current}
          sessions={list}
          onchange={refresh}
          ondeleted={async () => {
            current = null;
            await refresh();
          }}
        />
      {/key}
    {/if}
  </section>
</main>

<style>
  header {
    display: flex;
    gap: 1rem;
    align-items: center;
    padding: 0.6rem 1rem;
    border-bottom: 1px solid var(--line);
  }
  .who {
    margin-left: auto;
    color: var(--muted);
  }
  .spend {
    color: var(--muted);
  }
  .spend.over {
    color: var(--bad);
  }
  main {
    display: grid;
    grid-template-columns: minmax(16rem, 22rem) 1fr;
    height: calc(100vh - 3rem);
  }
  aside {
    border-right: 1px solid var(--line);
    padding: 1rem;
    overflow: auto;
  }
  section {
    display: flex;
    flex-direction: column;
    padding: 1rem;
    min-width: 0;
    min-height: 0;
  }
  .empty {
    color: var(--muted);
  }
  .filter {
    width: 100%;
    box-sizing: border-box;
    margin-bottom: 0.5rem;
  }
  .linked {
    width: auto;
    margin: -1rem 0 1.5rem;
    font-size: 0.85em;
    color: var(--muted);
    background: none;
    border: none;
    padding: 0;
    cursor: pointer;
    text-decoration: underline;
  }
  @media (max-width: 700px) {
    main {
      grid-template-columns: 1fr;
      height: auto;
    }
    aside {
      border-right: 0;
    }
  }
</style>
