import asyncio
import base64
import hashlib
import json
import secrets
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlencode, urlparse, parse_qs

import requests
from claude_agent_sdk import query, ClaudeAgentOptions, AssistantMessage, TextBlock


MCP_SERVER_URL = "https://mcp.notion.com/mcp"
REDIRECT_URI = "http://127.0.0.1:8765/callback"

TOKEN_FILE = Path(".notion_mcp_tokens.json")
CLIENT_FILE = Path(".notion_mcp_client.json")


def b64url(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def generate_code_verifier() -> str:
    return b64url(secrets.token_bytes(32))


def generate_code_challenge(verifier: str) -> str:
    return b64url(hashlib.sha256(verifier.encode("ascii")).digest())


def discover_oauth_metadata(mcp_server_url: str) -> dict[str, Any]:
    """
    RFC 9470 protected resource metadata -> RFC 8414 auth server metadata.

    Use the URL origin for discovery: paths like /mcp are Bearer-protected, so
    /.well-known/oauth-protected-resource under /mcp returns 401 on Notion.
    """
    parsed = urlparse(mcp_server_url)
    if not parsed.scheme or not parsed.netloc:
        raise ValueError(f"Invalid MCP server URL: {mcp_server_url}")
    origin = f"{parsed.scheme}://{parsed.netloc}"
    protected_resource_url = origin + "/.well-known/oauth-protected-resource"
    pr = requests.get(protected_resource_url, timeout=20)
    pr.raise_for_status()
    protected = pr.json()

    auth_servers = protected.get("authorization_servers") or []
    if not auth_servers:
        raise RuntimeError(
            f"No authorization_servers found at {protected_resource_url}: {protected}"
        )

    auth_server_url = auth_servers[0].rstrip("/")
    metadata_url = auth_server_url + "/.well-known/oauth-authorization-server"
    md = requests.get(metadata_url, timeout=20)
    md.raise_for_status()
    metadata = md.json()

    required = ["authorization_endpoint", "token_endpoint"]
    missing = [k for k in required if not metadata.get(k)]
    if missing:
        raise RuntimeError(f"Missing OAuth metadata fields: {missing}")

    return metadata


def register_client_if_needed(metadata: dict[str, Any]) -> dict[str, Any]:
    """
    Dynamic client registration, cached locally.
    """
    if CLIENT_FILE.exists():
        return json.loads(CLIENT_FILE.read_text())

    registration_endpoint = metadata.get("registration_endpoint")
    if not registration_endpoint:
        raise RuntimeError(
            "Server does not advertise dynamic client registration. "
            "This example expects registration_endpoint support."
        )

    payload = {
        "client_name": "Claude Agent SDK + Notion MCP demo",
        "redirect_uris": [REDIRECT_URI],
        "grant_types": ["authorization_code", "refresh_token"],
        "response_types": ["code"],
        "token_endpoint_auth_method": "none",  # public client with PKCE
    }

    resp = requests.post(
        registration_endpoint,
        headers={"Content-Type": "application/json", "Accept": "application/json"},
        json=payload,
        timeout=20,
    )
    resp.raise_for_status()
    client = resp.json()

    if "client_id" not in client:
        raise RuntimeError(f"Registration succeeded but no client_id returned: {client}")

    CLIENT_FILE.write_text(json.dumps(client, indent=2))
    return client


def build_authorization_url(
    metadata: dict[str, Any],
    client_id: str,
    redirect_uri: str,
    code_challenge: str,
    state: str,
) -> str:
    params = {
        "response_type": "code",
        "client_id": client_id,
        "redirect_uri": redirect_uri,
        "state": state,
        "code_challenge": code_challenge,
        "code_challenge_method": "S256",
        "prompt": "consent",
        # Some OAuth servers are fine with no explicit scope for MCP;
        # leave it blank unless your provider requires specific scopes.
    }
    return metadata["authorization_endpoint"] + "?" + urlencode(params)


class OAuthCallbackHandler(BaseHTTPRequestHandler):
    callback_url: str | None = None

    def do_GET(self):
        OAuthCallbackHandler.callback_url = (
            f"http://{self.headers['Host']}{self.path}"
        )
        body = (
            "<html><body><h2>Authentication complete.</h2>"
            "<p>You can close this tab and return to the terminal.</p></body></html>"
        )
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body.encode("utf-8"))))
        self.end_headers()
        self.wfile.write(body.encode("utf-8"))

    def log_message(self, format, *args):
        # Silence default HTTP server logging
        return


def wait_for_callback(timeout_seconds: int = 300) -> str:
    OAuthCallbackHandler.callback_url = None
    server = HTTPServer(("127.0.0.1", 8765), OAuthCallbackHandler)
    server.timeout = 1

    start = time.time()
    while time.time() - start < timeout_seconds:
        server.handle_request()
        if OAuthCallbackHandler.callback_url:
            server.server_close()
            return OAuthCallbackHandler.callback_url

    server.server_close()
    raise TimeoutError("Timed out waiting for OAuth callback")


def parse_callback(callback_url: str) -> dict[str, str | None]:
    parsed = urlparse(callback_url)
    qs = parse_qs(parsed.query)
    return {
        "code": qs.get("code", [None])[0],
        "state": qs.get("state", [None])[0],
        "error": qs.get("error", [None])[0],
        "error_description": qs.get("error_description", [None])[0],
    }


def exchange_code_for_tokens(
    metadata: dict[str, Any],
    client_id: str,
    redirect_uri: str,
    code: str,
    code_verifier: str,
) -> dict[str, Any]:
    data = {
        "grant_type": "authorization_code",
        "code": code,
        "client_id": client_id,
        "redirect_uri": redirect_uri,
        "code_verifier": code_verifier,
    }
    resp = requests.post(
        metadata["token_endpoint"],
        headers={
            "Content-Type": "application/x-www-form-urlencoded",
            "Accept": "application/json",
        },
        data=data,
        timeout=20,
    )
    resp.raise_for_status()
    tokens = resp.json()

    if "access_token" not in tokens:
        raise RuntimeError(f"No access_token in token response: {tokens}")

    # Track absolute expiry time if expires_in is present.
    if "expires_in" in tokens:
        tokens["expires_at"] = int(time.time()) + int(tokens["expires_in"]) - 30

    return tokens


def refresh_access_token(
    metadata: dict[str, Any],
    client_id: str,
    refresh_token: str,
) -> dict[str, Any]:
    data = {
        "grant_type": "refresh_token",
        "refresh_token": refresh_token,
        "client_id": client_id,
    }
    resp = requests.post(
        metadata["token_endpoint"],
        headers={
            "Content-Type": "application/x-www-form-urlencoded",
            "Accept": "application/json",
        },
        data=data,
        timeout=20,
    )
    resp.raise_for_status()
    tokens = resp.json()

    if "access_token" not in tokens:
        raise RuntimeError(f"No access_token in refresh response: {tokens}")

    if "expires_in" in tokens:
        tokens["expires_at"] = int(time.time()) + int(tokens["expires_in"]) - 30

    # Keep old refresh token if the server doesn't return a new one.
    if "refresh_token" not in tokens:
        tokens["refresh_token"] = refresh_token

    return tokens


def load_tokens() -> dict[str, Any] | None:
    if TOKEN_FILE.exists():
        return json.loads(TOKEN_FILE.read_text())
    return None


def save_tokens(tokens: dict[str, Any]) -> None:
    TOKEN_FILE.write_text(json.dumps(tokens, indent=2))


def access_token_is_fresh(tokens: dict[str, Any]) -> bool:
    expires_at = tokens.get("expires_at")
    if not expires_at:
        # If provider didn't say, optimistically treat as usable.
        return True
    return int(time.time()) < int(expires_at)


def get_access_token() -> str:
    metadata = discover_oauth_metadata(MCP_SERVER_URL)
    client = register_client_if_needed(metadata)
    client_id = client["client_id"]

    tokens = load_tokens()
    if tokens and access_token_is_fresh(tokens):
        return tokens["access_token"]

    if tokens and tokens.get("refresh_token"):
        try:
            refreshed = refresh_access_token(
                metadata=metadata,
                client_id=client_id,
                refresh_token=tokens["refresh_token"],
            )
            save_tokens(refreshed)
            return refreshed["access_token"]
        except Exception:
            # Fall through to full reauth.
            pass

    code_verifier = generate_code_verifier()
    code_challenge = generate_code_challenge(code_verifier)
    state = secrets.token_hex(32)

    auth_url = build_authorization_url(
        metadata=metadata,
        client_id=client_id,
        redirect_uri=REDIRECT_URI,
        code_challenge=code_challenge,
        state=state,
    )

    print("\nOpening browser for OAuth...\n")
    print(auth_url)
    webbrowser.open(auth_url)

    callback_url = wait_for_callback()
    params = parse_callback(callback_url)

    if params["error"]:
        raise RuntimeError(
            f"OAuth error: {params['error']} ({params['error_description']})"
        )
    if params["state"] != state:
        raise RuntimeError("State mismatch during OAuth callback.")
    if not params["code"]:
        raise RuntimeError("Missing authorization code in callback.")

    tokens = exchange_code_for_tokens(
        metadata=metadata,
        client_id=client_id,
        redirect_uri=REDIRECT_URI,
        code=params["code"],
        code_verifier=code_verifier,
    )
    save_tokens(tokens)
    return tokens["access_token"]


async def run_agent() -> None:
    access_token = get_access_token()

    options = ClaudeAgentOptions(
        mcp_servers={
            "notion": {
                "type": "http",
                "url": MCP_SERVER_URL,
                "headers": {
                    "Authorization": f"Bearer {access_token}",
                },
            }
        },
        allowed_tools=["mcp__notion__*"],
    )

    prompt = (
        "Use the Notion MCP tools to list my five most recently edited Notion pages. "
        "For each one, give me the title and a one-sentence guess of what it is about."
    )

    async for message in query(prompt=prompt, options=options):
        if isinstance(message, AssistantMessage):
            for block in message.content:
                if isinstance(block, TextBlock):
                    print(block.text)


if __name__ == "__main__":
    asyncio.run(run_agent())