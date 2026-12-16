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
- `SessionInfo.owner` and `SessionStatus.owner` show it.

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

Limits hold for the session's life. `SetSandbox`, `SetModel`, `ChangeDirectory` and an approved directory
request are checked against the owner's roles too. A plugin-made child (fork, spawn) is checked for engine and
model only: it copies a spec that already passed, and forks need `seed_history`.

## aid web

- The control relay sends the principal frame. `PersonFork` reaches the forks plugin only for a session the
  person may manage; other `CallPlugin`s from a principal are refused.
- The events relay asks the daemon for the person's `Access` (op `access`) and forwards a session topic only
  for a session it can see. It filters the `sessions/` list the same way. It filters what goes out, not what
  is subscribed, so no subscription prefix can widen it.
- Files, file and attachments ask the daemon for the session's status as the person first.
- `/api/dirs` completes inside the person's roots when a role is confined.

## Deficiencies that need a decision

- aid#93 Isolating tenants' agents: a hardened sandbox, a Unix user per tenant, or a pod per session.
- aid#94 Model keys and spend: every tenant spends the daemon's keys; budgets and what happens at one.
- aid#95 Session names are global: `exists` tells one tenant another holds a name.
- aid#96 Plugins act for nobody: chat bridges and `read` plugins see every tenant.
- aid#97 Ownerless sessions, email as identity, reconnect lag for role changes, shared services.
