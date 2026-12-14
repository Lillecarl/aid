<script lang="ts">
  import * as api from "./api";
  import type { PermissionDecision, PermissionRequest, Question, QuestionAnswer } from "./api";
  import Code from "./Code.svelte";
  import InputView from "./InputView.svelte";
  import Markdown from "./Markdown.svelte";
  import { command, hasInput } from "./tools";

  interface Props {
    session: string;
    request: PermissionRequest;
    decision: PermissionDecision | null;
  }

  const BY: Record<PermissionDecision["by"], string> = {
    person: "",
    policy: " by the session's policy",
    timeout: ": nobody answered in time",
    auto: ": nobody answered in time, picked automatically",
    cancel: ": the turn ended",
    terminal: "",
    plugin: " by a plugin",
    supervisor: " by the supervisor",
  };

  let { session, request, decision }: Props = $props();
  let sending = $state(false);
  let error = $state("");
  let words = $state("");

  const recommended = $derived(request.options.find((o) => o.recommended)?.name);

  const shell = $derived(command(request.input));
  const questions = $derived(request.questions ?? null);
  let picks = $state<Record<string, string[]>>({});
  let own = $state<Record<string, string>>({});

  // Only the questions with a pick or words go: the agent reads the rest as unanswered.
  const formAnswers = $derived(
    Object.fromEntries(
      (questions ?? []).flatMap((q): [string, QuestionAnswer][] => {
        const picked = picks[q.question] ?? [];
        const words = (own[q.question] ?? "").trim();
        return picked.length > 0 || words ? [[q.question, { picks: picked, text: words || null }]] : [];
      }),
    ),
  );

  function joined(answer: { picks?: string[]; text?: string | null }): string {
    return [...(answer.picks ?? []), ...(answer.text ? [answer.text] : [])].join(", ");
  }

  function toggle(question: Question, label: string): void {
    const current = picks[question.question] ?? [];
    // A second click clears a single pick too, so the person can answer in their own words alone.
    picks[question.question] = current.includes(label)
      ? current.filter((l) => l !== label)
      : question.multi_select
        ? [...current, label]
        : [label];
  }

  const chosen = $derived(
    decision === null
      ? null
      : decision.by === "terminal"
        ? "Answered in the terminal"
        : decision.answers
          ? `${Object.keys(decision.answers).length} of ${questions?.length ?? 0} answered`
          : decision.option_id === null
            ? (decision.text ?? (questions !== null ? "Not answered" : "Cancelled"))
            : (request.options.find((o) => o.option_id === decision.option_id)?.name ?? decision.option_id) +
              (decision.text ? `: ${decision.text}` : ""),
  );

  async function answer(
    optionId: string | null,
    text: string | null,
    answers: Record<string, QuestionAnswer> | null = null,
  ): Promise<void> {
    sending = true;
    error = "";
    try {
      await api.answerPermission(session, request.request_id, optionId, text, answers);
    } catch (e) {
      error = e instanceof Error ? e.message : String(e);
    } finally {
      sending = false;
    }
  }
</script>

<details class="permission" data-testid="permission-box" class:open={decision === null} open={decision === null}>
  <summary class="head">
    <span class="label">{questions !== null ? "Question" : request.plan ? "Plan" : "Permission"}</span>
    {#if request.tool_name}<span class="tool">{request.tool_name}</span>{/if}
    <span class="title">{request.title ?? request.tool_call_id}</span>
    {#if decision !== null}<span class="decided">{chosen}{decision.plugin ? ` by plugin ${decision.plugin}` : decision.supervisor ? ` by supervisor ${decision.supervisor}` : BY[decision.by]}</span>{/if}
  </summary>
  {#if questions !== null}
    {#if decision === null}
      <form
        class="form"
        data-testid="question-form"
        onsubmit={(event) => {
          event.preventDefault();
          void answer(null, null, formAnswers);
        }}
      >
        {#each questions as question (question.question)}
          <fieldset class="question">
            <legend>
              {#if question.header}<span class="header">{question.header}</span>{/if}
              {question.question}
              {#if question.multi_select}<span class="note">(any number)</span>{/if}
            </legend>
            {#each question.options as option (option.label)}
              <label class="option">
                <input
                  type={question.multi_select ? "checkbox" : "radio"}
                  name={`${request.request_id}:${question.question}`}
                  checked={(picks[question.question] ?? []).includes(option.label)}
                  disabled={sending}
                  onclick={() => toggle(question, option.label)}
                />
                <span>{option.label}</span>
                {#if option.description}<span class="description">{option.description}</span>{/if}
              </label>
            {/each}
            <input
              type="text"
              class="own"
              placeholder="Your own words…"
              bind:value={own[question.question]}
              disabled={sending}
            />
          </fieldset>
        {/each}
        <div class="choices">
          <button
            type="submit"
            class="allow"
            data-testid="question-send"
            disabled={sending || Object.keys(formAnswers).length === 0}>Answer</button
          >
          <button type="button" disabled={sending} onclick={() => answer(null, null)} title="Answer nothing">
            Decline
          </button>
        </div>
      </form>
    {:else if decision.answers}
      <dl class="answers">
        {#each Object.entries(decision.answers) as [question, given] (question)}
          <dt>{questions.find((q) => q.question === question)?.header ?? question}</dt>
          <dd>{joined(given)}</dd>
        {/each}
      </dl>
    {/if}
  {:else if request.plan}
    <div class="plan" data-testid="plan"><Markdown text={request.plan} /></div>
  {:else if shell !== null}
    <pre>$ <Code text={shell} language="bash" /></pre>
  {:else if hasInput(request.input)}
    <InputView input={request.input} />
  {/if}
  {#if decision === null && questions === null}
    <div class="choices">
      {#each request.options as option (option.option_id)}
        <button
          type="button"
          class={option.kind.startsWith("allow")
            ? "allow"
            : option.kind.startsWith("reject")
              ? "reject"
              : ""}
          disabled={sending}
          onclick={() => answer(option.option_id, words || null)}
          >{option.name}{#if option.recommended}{" (recommended)"}{/if}</button
        >
      {/each}
      <button type="button" disabled={sending} onclick={() => answer(null, null)} title="Cancel the request">
        Cancel
      </button>
    </div>
    {#if decision === null && recommended}
      <div class="note">If nobody answers, {recommended} is picked automatically.</div>
    {/if}
    <div class="words">
      <input
        type="text"
        data-testid="permission-text"
        placeholder="Your own words, with a pick or instead of one…"
        bind:value={words}
        disabled={sending}
      />
      <button
        type="button"
        data-testid="permission-send"
        disabled={sending || words === ""}
        onclick={() => answer(null, words)}>Send</button
      >
    </div>
  {/if}
  {#if error}<div class="error">{error}</div>{/if}
</details>

<style>
  /* Chat's flow rule cannot reach this root (scoped styles), so the card keeps itself inside the row: without
     min-width 0 a long line in its pre widens the whole chat. */
  .permission {
    flex: 1 1 16rem;
    min-width: 0;
    max-width: 100%;
    box-sizing: border-box;
    font-size: 0.9em;
    border: 1px solid var(--line);
    border-radius: 0.3rem;
    padding: 0.4rem 0.6rem;
    display: flex;
    flex-direction: column;
    gap: 0.4rem;
  }
  .permission.open {
    border-color: var(--accent);
    background: color-mix(in srgb, var(--accent) 8%, transparent);
  }
  .head {
    display: flex;
    gap: 0.5rem;
    align-items: baseline;
    min-width: 0;
    cursor: pointer;
    list-style: none;
  }
  .head::-webkit-details-marker {
    display: none;
  }
  .permission:not([open]) .title,
  .decided {
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
    min-width: 0;
  }
  .label {
    font-weight: 600;
  }
  .tool {
    color: var(--muted);
  }
  .title {
    font-family: ui-monospace, monospace;
    overflow-wrap: anywhere;
  }
  pre {
    margin: 0;
    font-family: ui-monospace, monospace;
    background: var(--code-bg);
    padding: 0.4rem 0.6rem;
    border-radius: 0.3rem;
    overflow: auto;
    max-height: 16rem;
  }
  .choices {
    display: flex;
    flex-wrap: wrap;
    gap: 0.4rem;
  }
  .words {
    display: flex;
    gap: 0.4rem;
  }
  .words input {
    flex: 1;
    min-width: 0;
    font: inherit;
    color: inherit;
    background: var(--code-bg);
    border: 1px solid var(--line);
    border-radius: 0.3rem;
    padding: 0.2rem 0.5rem;
  }
  .allow {
    border-color: var(--ok);
  }
  .reject {
    border-color: var(--bad);
  }
  .decided {
    color: var(--muted);
    flex-shrink: 1;
  }
  .note {
    color: var(--muted);
    font-size: 0.85em;
  }
  .error {
    color: var(--bad);
  }
  .form {
    display: flex;
    flex-direction: column;
    gap: 0.5rem;
  }
  .question {
    border: 1px solid var(--line);
    border-radius: 0.3rem;
    padding: 0.3rem 0.6rem 0.5rem;
    margin: 0;
    display: flex;
    flex-direction: column;
    gap: 0.25rem;
    min-width: 0;
  }
  .header {
    font-weight: 600;
    margin-right: 0.4rem;
  }
  .option {
    display: flex;
    gap: 0.4rem;
    align-items: baseline;
    flex-wrap: wrap;
  }
  .description {
    color: var(--muted);
    font-size: 0.9em;
  }
  .own {
    font: inherit;
    color: inherit;
    background: var(--code-bg);
    border: 1px solid var(--line);
    border-radius: 0.3rem;
    padding: 0.2rem 0.5rem;
  }
  .plan {
    border-left: 2px solid var(--accent);
    padding-left: 0.6rem;
    margin: 0.4rem 0;
  }
  .answers {
    margin: 0;
    display: grid;
    grid-template-columns: auto 1fr;
    gap: 0.2rem 0.8rem;
  }
  .answers dt {
    font-weight: 600;
  }
  .answers dd {
    margin: 0;
    overflow-wrap: anywhere;
  }
</style>
