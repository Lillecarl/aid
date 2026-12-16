"""OIDC login for the web UI: authorization code with PKCE, a signed session cookie, an email allowlist.

Logging in is not enough to use aid. A session runs commands on this machine, so only verified emails on the
allowlist get in; everyone else the provider knows is turned away at the callback.
"""

from __future__ import annotations

import secrets
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final, cast
from urllib.parse import urlsplit

import structlog
from authlib.integrations.starlette_client import OAuth, OAuthError
from pydantic import JsonValue
from starlette.responses import JSONResponse, PlainTextResponse, RedirectResponse

from aid.protocol import Principal

if TYPE_CHECKING:
    from starlette.requests import HTTPConnection, Request
    from starlette.responses import Response

log = structlog.get_logger(__name__)

USER_KEY: Final = "user"
CSRF_KEY: Final = "csrf"
CSRF_HEADER: Final = "X-CSRF-Token"
CALLBACK_PATH: Final = "/auth/callback"


@dataclass(frozen=True)
class OidcConfig:
    issuer: str
    client_id: str
    client_secret: str
    base_url: str
    """Where browsers reach aid, such as https://aid.example.com. The redirect URI is this plus /auth/callback."""
    allowed_emails: frozenset[str]
    groups_claim: str = "groups"
    """The claim naming a person's groups, for the daemon's policy bindings (docs/multitenancy.md)."""
    scopes: tuple[str, ...] = ()
    """Scopes asked for beside `openid email profile`, such as `groups`."""

    @property
    def redirect_uri(self) -> str:
        return self.base_url.rstrip("/") + CALLBACK_PATH


@dataclass(frozen=True)
class User:
    email: str
    name: str
    groups: tuple[str, ...] = ()

    def principal(self) -> Principal:
        """Who the daemon hears aid web relay for."""
        return Principal(user=self.email, groups=list(self.groups))


def make_oauth(config: OidcConfig) -> Any:
    oauth = OAuth()
    oauth.register(  # pyright: ignore[reportUnknownMemberType] -- authlib is untyped
        "oidc",
        server_metadata_url=config.issuer.rstrip("/") + "/.well-known/openid-configuration",
        client_id=config.client_id,
        client_secret=config.client_secret,
        client_kwargs={"scope": " ".join(["openid email profile", *config.scopes]), "code_challenge_method": "S256"},
    )
    return cast(Any, oauth.oidc)  # pyright: ignore[reportUnknownMemberType] -- authlib is untyped


def allowed(claims: dict[str, JsonValue], config: OidcConfig) -> str | None:
    """The email to log in as, or None. The provider must have verified it."""
    email = claims.get("email")
    if not isinstance(email, str) or claims.get("email_verified") is not True:
        return None
    return email if email.lower() in config.allowed_emails else None


def groups(claims: dict[str, JsonValue], claim: str) -> tuple[str, ...]:
    """The groups `claim` lists: a list of strings, or one string; anything else is none."""
    found = claims.get(claim)
    if isinstance(found, str):
        return (found,)
    return tuple(g for g in found if isinstance(g, str)) if isinstance(found, list) else ()


def current_user(connection: HTTPConnection) -> User | None:
    data = connection.session.get(USER_KEY)
    if not isinstance(data, dict):
        return None
    fields = cast(dict[str, JsonValue], data)
    email, name, listed = fields.get("email"), fields.get("name"), fields.get("groups")
    if not isinstance(email, str) or not isinstance(name, str):
        return None
    found = tuple(g for g in listed if isinstance(g, str)) if isinstance(listed, list) else ()
    return User(email=email, name=name, groups=found)


def same_origin(connection: HTTPConnection, config: OidcConfig) -> bool:
    """For a WebSocket, which carries no CSRF header: the browser's Origin must be aid's own. Another site's page
    could otherwise open one with the user's cookie.

    aid's own is the base URL, or the address the browser reached this request at (its Host): a forward that
    lands on another port (pymux takes the next free one when the client's port is busy) is still aid. A site
    that rebinds its name to aid's address passes this, but has no login cookie for that name."""
    given = urlsplit(connection.headers.get("origin", ""))
    expected = urlsplit(config.base_url)
    if (given.scheme, given.netloc) == (expected.scheme, expected.netloc):
        return True
    host = connection.headers.get("host")
    scheme = "https" if connection.url.scheme in ("https", "wss") else "http"
    return host is not None and (given.scheme, given.netloc) == (scheme, host)


def csrf_ok(request: Request) -> bool:
    expected = request.session.get(CSRF_KEY)
    given = request.headers.get(CSRF_HEADER)
    return isinstance(expected, str) and given is not None and secrets.compare_digest(expected, given)


def unauthorized() -> Response:
    return JSONResponse({"error": "login required"}, status_code=401)


async def login(request: Request) -> Response:
    config: OidcConfig = request.app.state.oidc_config
    return await request.app.state.oidc.authorize_redirect(request, config.redirect_uri)


async def callback(request: Request) -> Response:
    config: OidcConfig = request.app.state.oidc_config
    try:
        token = await request.app.state.oidc.authorize_access_token(request)
    except OAuthError as error:
        log.warning("oidc_callback_failed", error=str(error))
        return PlainTextResponse("login failed", status_code=400)
    userinfo: JsonValue = token.get("userinfo") or {}
    claims = userinfo if isinstance(userinfo, dict) else {}
    email = allowed(claims, config)
    if email is None:
        log.warning("login_refused", email=claims.get("email"))
        return PlainTextResponse("this account may not use aid", status_code=403)
    request.session.clear()
    request.session[USER_KEY] = {
        "email": email,
        "name": str(claims.get("name") or email),
        "groups": list(groups(claims, config.groups_claim)),
    }
    request.session[CSRF_KEY] = secrets.token_urlsafe(32)
    log.info("login", email=email)
    return RedirectResponse("/", status_code=303)


async def logout(request: Request) -> Response:
    if not csrf_ok(request):
        return PlainTextResponse("bad CSRF token", status_code=403)
    request.session.clear()
    return JSONResponse({})
