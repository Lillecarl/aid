# Multitenancy and RBAC (aid#90)

Goal: several people share one daemon, as a company's AI programming hub. Each person sees and drives their own
sessions. Roles limit what each person may do and what their sessions may run.

## The boundary, stated first

Workers, tools and state all run as the daemon's Unix user, and `control.sock` checks nothing (aid#4). The POC
filters what a person sees and does through aid web. It does not isolate their agents.

Measured 2026-12-16: a `confined` session's sandboxed shell (`sandbox.bwrap_argv`: root bound read-only) lists
every session dir, connects to `control.sock`, which makes it the operator, and inherits the worker's environment,
model keys included. So `confined` limits what a person can configure, not what their agent can read. Until the
sandbox hides the state dir, the runtime dir and the environment (aid#93), treat every role as trusted with the
host.

## Principal

- A principal is `(user, groups)`. `user` is the verified email that aid web already allowlists; `groups` comes
  from an OIDC claim (`--oidc-groups-claim`, default `groups`).
  - Email, not `sub`: policy files name people by email, and the allowlist already keys on it. Cost: an email
    the provider reassigns inherits the old owner's sessions.
- The principal travels as an extra frame on the control socket: `[principal JSON, request]`. Only the
  control socket takes it. It is not a request field, so the page cannot claim one through the relay, and
  the request schema is unchanged. aid web sends it with every request it relays for a logged-in person.
- No principal frame means the operator, as today (CLI, scripts).
- Agents act as their session's owner. Plugins stay trusted system components and act for nobody.

## Ownership

- `spec.owner` (None: the operator's). The daemon stamps it at create from the principal and ignores what
  the client sent.
- A session with a `parent` takes the parent's owner, whoever creates it. Forks, spawn and campaign children
  come through plugin sockets with no person attached.
- `SessionInfo.owner` and `SessionStatus.owner` show it; the page's Status tab names it.
- `aid owner SESSION [USER]` (op `owner`, `SetOwner`; operator only) gives a session and every session under it
  to a person, or back to the operator. Sessions made before a policy have no owner until then.

## Policy

`aid daemon --policy FILE` (TOML). Without one, every principal is the operator: an existing single-user
deployment behaves exactly as before.

```toml
[roles.admin]
grants = ["read", "prompt", "message", "permissions", "manage"]
others = ["read", "prompt", "message", "permissions", "manage"]  # over sessions they do not own

[roles.developer]
grants = ["read", "prompt", "message", "permissions", "manage"]
[roles.developer.limits]
confined = true
roots = ["/srv/aid/{user}"]
models = ["anthropic/claude-haiku-.*", "deepseek/.*"]
max_sessions = 20
monthly_budget = 50.0  # USD

[[bindings]]
role = "admin"
users = ["carl@example.com"]

[[bindings]]
role = "developer"
groups = ["engineering"]
```

- Grants reuse the plugin vocabulary (`aid.plugins.Grant`, `NEEDS` per op). `grants` apply to the person's
  own sessions; `others` to everyone else's, the operator's included.
- Every request op is classified (`aid.tenancy.OPS`): session-scoped (checked against the named session's
  owner), global (a grant, no session), or operator-only (plugin registry, model slots, supervision internals,
  notes, work turns). A test fails on an unclassified op.
- A session the person may not read answers `not_found`, as private sessions do: a refusal would confirm the
  name. A visible session the person may not act on answers `forbidden`.
- Private sessions stay with the operator and `private` plugins: a principal never clears them.

### Limits: what a role's sessions may run

A role with `limits` permits a spec only when the limits pass. A create passes when any role holding
`manage` permits it.

- `engines`: the kinds allowed (`native`, `acp`, `claude-sdk`).
- `models`: regexes fullmatched against a native or claude-sdk `model`.
- `confined`: native only, `sandbox` set, `cwd` and every `sandbox.writable` inside `roots` (`{user}` expands
  to the owner). Every other spec field must keep its default unless it is on `CONFINED_FIELDS`, an allowlist:
  a field added to the spec later is refused until someone decides it is safe. Refused because each runs code
  or reads files outside the sandbox: `env`, `python_path`, `target`, `worker_*`, `seed_history`,
  `model_settings` (an `api_base` would send the daemon's key elsewhere), HTTP MCP servers.
- `max_sessions`: sessions the owner holds.
- `monthly_budget`: USD the owner's sessions may spend in a calendar month (UTC). The most generous role
  decides; a role without one sets no limit.

Limits hold for the session's life. `SetSandbox`, `SetModel`, `ChangeDirectory` and an approved directory
request are checked against the owner's roles too. A plugin-made child (fork, spawn) is checked for engine and
model only: it copies a spec that already passed, and forks need `seed_history`.

### Spend

The daemon adds each priced turn of an owned session (`Usage.cost`, USD) to its owner's month in `spend.json`
in the state directory. That file is the record: deleting a session deletes its history. A `Usage` naming
another agent relays a fork's or child's turn, which that session counted already, so it is skipped. A turn
without a price adds nothing: an unpriced model is unmetered. At the budget a prompt is refused
(`budget_spent`) and a wake turn waits, its messages kept in the inbox; a running turn finishes. `Access`
carries `budget` and `spent`; the page's header shows them. Ownerless sessions are the operator's and never
counted.

## Plugins

Plugins act for nobody: a plugin with `read` sees every tenant, and its events socket cannot be filtered per
tenant. A plugin call carries `Invocation.owner`, the caller session's owner or the person aid web relays for
(`aid.plugins.CALL_OWNER` inside a hosted `Plugin.call`), so a plugin can scope its answers by tenant. The
bundled chat bridges (Discord) mirror every session: register them only where every reader may see every
tenant.

## aid web

- The control relay sends the principal frame. `PersonFork` reaches the forks plugin only for a session the
  person may manage; other `CallPlugin`s from a principal are refused.
- The events relay asks the daemon for the person's `Access` (op `access`) and forwards a session topic only
  for a session it can see. It filters the `sessions/` list the same way. It filters what goes out, not what
  is subscribed, so no subscription prefix can widen it.
- Files, file and attachments ask the daemon for the session's status as the person first.
- `/api/dirs` completes inside the person's roots when a role is confined.

## Deficiencies that need a decision

- aid#93 Isolating tenants' agents: deferred by User (2026-12-16) for VMs (libkrun) or pods per agent, not a
  hardened bwrap.
- aid#95 Session names are global: `exists` tells one tenant another holds a name.
- aid#96 Chat bridges per tenant (a channel per person) would need per-tenant event filtering.
- aid#97 Email as identity (a provider that reassigns one hands sessions over), reconnect lag for role
  changes, shared services (the Claude Code login, model slots).
- Claude Code sessions run on the host's Claude login: their reported price counts toward the budget though a
  subscription may bill nothing per turn. Per-tenant Claude logins are part of aid#93.
