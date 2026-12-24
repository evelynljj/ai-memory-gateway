"""Read-only access to an existing ALhome archive over Streamable HTTP."""
import hmac
import logging
import os
from typing import Annotated
from urllib.parse import quote

import httpx
from mcp.server.fastmcp import FastMCP
from mcp.server.transport_security import TransportSecuritySettings
from mcp.types import ToolAnnotations
from pydantic import Field
from starlette.responses import JSONResponse

# httpx normally logs the requested URL, which may contain a private search query.
logging.getLogger("httpx").setLevel(logging.WARNING)
GATEWAY_KEY = os.environ["ALHOME_GATEWAY_KEY"].strip()
ACCESS_TOKEN = os.environ["MCP_ACCESS_TOKEN"].strip()
if not GATEWAY_KEY or len(ACCESS_TOKEN) < 32 or ACCESS_TOKEN == GATEWAY_KEY:
    raise RuntimeError("Configure a gateway key and an independent MCP token (32+ characters).")

allowed_hosts = ["localhost:*", "127.0.0.1:*"]
if hostname := os.environ.get("RENDER_EXTERNAL_HOSTNAME"):
    allowed_hosts.append(hostname)
server = FastMCP("ALhome Memory", stateless_http=True, json_response=True,
    transport_security=TransportSecuritySettings(enable_dns_rebinding_protection=True,
        allowed_hosts=allowed_hosts, allowed_origins=["https://" + h for h in allowed_hosts]))
readonly = ToolAnnotations(readOnlyHint=True, destructiveHint=False, idempotentHint=True)
Query = Annotated[str, Field(min_length=1, max_length=500)]
Limit = Annotated[int, Field(ge=1, le=50)]
Offset = Annotated[int, Field(ge=0)]


async def fetch(path: str, **params):
    async with httpx.AsyncClient(base_url="https://alhome.onrender.com", timeout=95,
                                 headers={"X-Gateway-Key": GATEWAY_KEY}) as client:
        try:
            reply = await client.get(path, params=params)
            reply.raise_for_status()
            data = reply.json()
        except httpx.HTTPStatusError as exc:
            raise ValueError(f"ALhome returned HTTP {exc.response.status_code}.") from None
        except (httpx.RequestError, ValueError):
            raise ValueError("ALhome is unavailable or returned invalid JSON.") from None
    if not isinstance(data, dict) or "error" in data:
        raise ValueError("ALhome could not complete this archive query.")
    return data


@server.tool(annotations=readonly)
async def memory_overview() -> dict:
    """Get counts for the archive's memory layers."""
    return await fetch("/api/memories/layer-stats")


@server.tool(annotations=readonly)
async def search_memories(q: Query, limit: Limit = 10) -> dict:
    """Find saved memories using ALhome's own search."""
    return await fetch("/api/memories/search", q=q, limit=limit)


@server.tool(annotations=readonly)
async def list_memories(offset: Offset = 0, limit: Limit = 10,
                        layer: Annotated[int, Field(ge=1, le=3)] | None = None) -> dict:
    """Page through saved memory records, including inactive ones."""
    data = await fetch("/api/memories", **({"layer": layer} if layer is not None else {}))
    records = data["memories"]
    return {"memories": records[offset:offset + limit], "total": len(records)}


@server.tool(annotations=readonly)
async def get_memory(memory_id: int) -> dict:
    """Read a full memory record by its original numeric ID."""
    data = await fetch("/api/memories")
    for record in data["memories"]:
        if str(record.get("id")) == str(memory_id):
            return record
    raise ValueError("Memory ID not found.")


@server.tool(annotations=readonly)
async def search_conversations(q: Query, offset: Offset = 0, limit: Limit = 10) -> dict:
    """Search archived conversation text and return matching messages."""
    return await fetch("/api/chat/search", q=q, offset=offset, limit=limit)


@server.tool(annotations=readonly)
async def list_conversations(page: Annotated[int, Field(ge=1)] = 1, per_page: Limit = 10) -> dict:
    """List a page of archived conversations."""
    return await fetch("/api/conversations", page=page, per_page=per_page)


@server.tool(annotations=readonly)
async def get_conversation_messages(session_id: Annotated[str, Field(min_length=1, max_length=256)],
                                    offset: Offset = 0, limit: Limit = 10) -> dict:
    """Read original messages from one conversation, newest first."""
    if session_id in {".", ".."} or "/" in session_id or "\\" in session_id:
        raise ValueError("Invalid session ID.")
    return await fetch(f"/api/conversations/{quote(session_id, safe='')}/messages",
                       offset=offset, limit=limit)


transport = server.streamable_http_app()


async def app(scope, receive, send):
    if scope["type"] == "http":
        if scope["path"] == "/health":
            await JSONResponse({"status": "ok"})(scope, receive, send)
            return
        headers = dict(scope["headers"])
        expected = ("Bearer " + ACCESS_TOKEN).encode()
        if not hmac.compare_digest(headers.get(b"authorization", b""), expected):
            await JSONResponse({"error": "Unauthorized"}, status_code=401,
                               headers={"WWW-Authenticate": "Bearer"})(scope, receive, send)
            return
    await transport(scope, receive, send)
