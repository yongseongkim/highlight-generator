"""Google OAuth login (allowlist), HMAC session cookies, and worker Bearer auth."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import secrets
import time
from typing import Any
import urllib.parse

import httpx

from app.config import Settings
from app.models import UserSession

SESSION_COOKIE_NAME = "hl_session"
OAUTH_STATE_COOKIE_NAME = "hl_oauth_state"
GOOGLE_AUTH_URL = "https://accounts.google.com/o/oauth2/v2/auth"
GOOGLE_TOKEN_URL = "https://oauth2.googleapis.com/token"
GOOGLE_USERINFO_URL = "https://openidconnect.googleapis.com/v1/userinfo"


class AuthError(PermissionError):
    """Raised when login, session verification, or email allowlist checks fail."""


def _b64url_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _b64url_decode(token: str) -> bytes:
    padding = "=" * (-len(token) % 4)
    return base64.urlsafe_b64decode(token + padding)


def create_session_token(
    *,
    email: str,
    name: str,
    secret: str,
    ttl_s: int,
    now: float | None = None,
) -> str:
    ts = int(time.time() if now is None else now)
    payload = {"email": email.strip().lower(), "name": name, "iat": ts, "exp": ts + ttl_s}
    body = _b64url_encode(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
    sig = _b64url_encode(hmac.new(secret.encode("utf-8"), body.encode("ascii"), hashlib.sha256).digest())
    return f"{body}.{sig}"


def verify_session_token(
    token: str,
    *,
    secret: str,
    owner_email: str,
    allowed_emails: frozenset[str],
    now: float | None = None,
) -> UserSession:
    if not token or "." not in token:
        raise AuthError("Invalid session token")
    body, sig = token.split(".", 1)
    expected = _b64url_encode(hmac.new(secret.encode("utf-8"), body.encode("ascii"), hashlib.sha256).digest())
    if not hmac.compare_digest(sig, expected):
        raise AuthError("Session signature mismatch")
    try:
        payload = json.loads(_b64url_decode(body).decode("utf-8"))
    except Exception as exc:
        raise AuthError("Malformed session payload") from exc

    ts = int(time.time() if now is None else now)
    if int(payload.get("exp", 0)) <= ts:
        raise AuthError("Session expired")
    email = str(payload.get("email", "")).strip().lower()
    if not email or email not in allowed_emails:
        raise AuthError("Email is no longer on the allowlist")
    return UserSession(
        email=email,
        name=str(payload.get("name", email)),
        is_owner=(email == owner_email.strip().lower()),
    )


def verify_worker_bearer(authorization_header: str | None, *, expected_token: str) -> None:
    if not expected_token:
        raise AuthError("WORKER_TOKEN is not configured on backend")
    if not authorization_header or not authorization_header.startswith("Bearer "):
        raise AuthError("Missing Bearer worker token")
    provided = authorization_header[len("Bearer "):].strip()
    if not hmac.compare_digest(provided, expected_token):
        raise AuthError("Invalid worker token")


def new_oauth_state() -> str:
    return secrets.token_urlsafe(24)


def build_google_login_url(settings: Settings, *, state: str) -> str:
    if not settings.google_oauth_client_id:
        raise RuntimeError("GOOGLE_OAUTH_CLIENT_ID is required when AUTH_MODE=google")
    params = {
        "client_id": settings.google_oauth_client_id,
        "redirect_uri": f"{settings.public_base_url}/auth/callback",
        "response_type": "code",
        "scope": "openid email profile",
        "state": state,
        "prompt": "select_account",
    }
    return f"{GOOGLE_AUTH_URL}?{urllib.parse.urlencode(params)}"


def exchange_google_code(
    settings: Settings,
    *,
    code: str,
    http_client: httpx.Client | None = None,
) -> UserSession:
    """Exchange Google OAuth code for verified user identity and enforce allowlist."""
    if not settings.google_oauth_client_id or not settings.google_oauth_client_secret:
        raise RuntimeError("Google OAuth client credentials are not configured")

    close_client = http_client is None
    client = http_client or httpx.Client(timeout=20.0)
    try:
        token_resp = client.post(
            GOOGLE_TOKEN_URL,
            data={
                "code": code,
                "client_id": settings.google_oauth_client_id,
                "client_secret": settings.google_oauth_client_secret,
                "redirect_uri": f"{settings.public_base_url}/auth/callback",
                "grant_type": "authorization_code",
            },
        )
        if token_resp.status_code != 200:
            raise AuthError(f"Google token exchange failed (HTTP {token_resp.status_code})")
        access_token = token_resp.json().get("access_token")
        if not access_token:
            raise AuthError("Google token response missing access_token")

        user_resp = client.get(
            GOOGLE_USERINFO_URL,
            headers={"Authorization": f"Bearer {access_token}"},
        )
        if user_resp.status_code != 200:
            raise AuthError(f"Google userinfo lookup failed (HTTP {user_resp.status_code})")
        profile: dict[str, Any] = user_resp.json()
    finally:
        if close_client:
            client.close()

    if profile.get("email_verified") is not True:
        raise AuthError("Google account email is not verified")
    email = str(profile.get("email", "")).strip().lower()
    if not email or email not in settings.allowed_emails:
        raise AuthError("This Google account is not allowed to access this service")

    return UserSession(
        email=email,
        name=str(profile.get("name") or email),
        is_owner=(email == settings.owner_email.strip().lower()),
    )
