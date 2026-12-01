"""HTTP 鉴权依赖。"""
from __future__ import annotations

from fastapi import Header, HTTPException, Query, Request


async def admin_auth(
    request: Request,
    x_admin_token: str | None = Header(default=None),
    authorization: str | None = Header(default=None),
    token: str | None = Query(default=None),
) -> None:
    settings = request.app.state.ctx.settings
    provided = x_admin_token or token
    if not provided and authorization and authorization.lower().startswith("bearer "):
        provided = authorization[7:].strip()
    if provided != settings.admin_token:
        raise HTTPException(status_code=401, detail="ADMIN_TOKEN 无效")


def ctx_of(request: Request):
    return request.app.state.ctx
