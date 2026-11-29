"""One-time helper to mint an owner Google Drive OAuth 2.0 refresh token (`drive.file`).

Prerequisites:
1. Create a Desktop/Web OAuth Client ID in Google Cloud Console.
2. Publish the OAuth Consent Screen to `Production` so refresh tokens do not expire after 7 days.
3. Run this script once locally and store the printed GDRIVE_REFRESH_TOKEN via `sops`.

Usage:
    uv run --directory backend python scripts/auth_gdrive.py \
      --client-id <CLIENT_ID> --client-secret <CLIENT_SECRET>
"""

from __future__ import annotations

import argparse
import http.server
import threading
import urllib.parse
import webbrowser

import httpx

GOOGLE_AUTH_URL = "https://accounts.google.com/o/oauth2/v2/auth"
GOOGLE_TOKEN_URL = "https://oauth2.googleapis.com/token"
DRIVE_FILE_SCOPE = "https://www.googleapis.com/auth/drive.file"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--client-id", required=True)
    parser.add_argument("--client-secret", required=True)
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    redirect_uri = f"http://127.0.0.1:{args.port}/callback"
    captured: dict[str, str | None] = {"code": None, "error": None}
    done = threading.Event()

    class CallbackHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:  # noqa: A002
            return

        def do_GET(self) -> None:  # noqa: N802
            qs = urllib.parse.parse_qs(urllib.parse.urlsplit(self.path).query)
            captured["code"] = qs.get("code", [None])[0]
            captured["error"] = qs.get("error", [None])[0]
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.end_headers()
            self.wfile.write(b"Authorization received. You can close this tab and return to the terminal.\n")
            done.set()

    server = http.server.HTTPServer(("127.0.0.1", args.port), CallbackHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    params = {
        "client_id": args.client_id,
        "redirect_uri": redirect_uri,
        "response_type": "code",
        "scope": DRIVE_FILE_SCOPE,
        "access_type": "offline",
        "prompt": "consent",
    }
    auth_url = f"{GOOGLE_AUTH_URL}?{urllib.parse.urlencode(params)}"
    print(f"Open this URL in your browser to authorize owner Google Drive (drive.file):\n\n  {auth_url}\n")
    webbrowser.open(auth_url)

    done.wait(timeout=300)
    server.shutdown()
    server.server_close()

    if captured["error"] or not captured["code"]:
        print(f"Authorization failed: {captured['error'] or 'timed out'}")
        return 1

    resp = httpx.post(
        GOOGLE_TOKEN_URL,
        data={
            "code": captured["code"],
            "client_id": args.client_id,
            "client_secret": args.client_secret,
            "redirect_uri": redirect_uri,
            "grant_type": "authorization_code",
        },
        timeout=20.0,
    )
    resp.raise_for_status()
    token_data = resp.json()
    refresh_token = token_data.get("refresh_token")
    if not refresh_token:
        print("No refresh_token returned. Revoke prior app access in Google Account settings and retry.")
        return 1

    print("\nSuccess! Encrypt these values with sops (never commit plaintext):")
    print(f"GDRIVE_CLIENT_ID={args.client_id}")
    print(f"GDRIVE_CLIENT_SECRET={args.client_secret}")
    print(f"GDRIVE_REFRESH_TOKEN={refresh_token}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
