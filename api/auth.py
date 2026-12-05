"""Session tokens, role checks, sign-in throttling and audit logging shared by the v1 and v2 APIs (no torch).

Token format: "slc|<role>|<actor>|<issued_at>|<hmac-sha256>", valid for SESSION_TTL_SECONDS.
Guests get the read-only `viewer` role; `attending` needs the code in SULCUS_ATTENDING_ACCESS_CODE (disabled if unset).
SULCUS_SESSION_SECRET signs tokens; without it a random per-process key is used (tokens die on restart).
"""
from __future__ import annotations

import collections
import datetime
import hashlib
import hmac
import importlib
import logging
import os
import secrets
import time
from threading import Lock
from typing import Any, Dict, List, Optional

from fastapi import HTTPException

logger = logging.getLogger(__name__)

SESSION_TTL_SECONDS = 8 * 3600
ROLE_RANK = {"viewer": 0, "attending": 1}
MAX_FAILED_LOGINS = 5
FAILED_LOGIN_WINDOW_SECONDS = 15 * 60

_EPHEMERAL_SESSION_SECRET = secrets.token_hex(32)
_FAILED_LOGINS: Dict[str, List[float]] = {}
_FAILED_LOGIN_LOCK = Lock()
_LOCAL_AUDIT: "collections.deque[Dict[str, Any]]" = collections.deque(maxlen=500)
_LOCAL_AUDIT_LOCK = Lock()


def attending_sign_in_enabled() -> bool:
    return bool(os.environ.get("SULCUS_ATTENDING_ACCESS_CODE"))


def _session_secret() -> bytes:
    return (os.environ.get("SULCUS_SESSION_SECRET") or _EPHEMERAL_SESSION_SECRET).encode("utf-8")


def sign_session(role: str, actor: str, issued_at: int) -> str:
    return hmac.new(_session_secret(), f"{role}|{actor}|{issued_at}".encode("utf-8"), hashlib.sha256).hexdigest()


def clean_actor(value: Any, default: str) -> str:
    cleaned = "".join(ch for ch in str(value or "") if ch.isalnum() or ch in "-_. ").strip()[:64]
    return cleaned or default


def require_session(authorization: Optional[str], required_role: str = "attending") -> Dict[str, str]:
    """Verifies a signed, unexpired token and the minimum role. Missing/forged/expired -> 401, low role -> 403."""
    if not authorization:
        raise HTTPException(status_code=401, detail="Sign-in required")
    token = authorization.replace("Bearer ", "", 1).strip()
    parts = token.split("|")
    if len(parts) != 5 or parts[0] != "slc":
        raise HTTPException(status_code=401, detail="Invalid session token")
    _, role, actor, issued_at_raw, sig = parts
    if role not in ROLE_RANK or not issued_at_raw.isdigit():
        raise HTTPException(status_code=401, detail="Invalid session token")
    issued_at = int(issued_at_raw)
    if not hmac.compare_digest(sig, sign_session(role, actor, issued_at)):
        raise HTTPException(status_code=401, detail="Invalid session token")
    now = int(time.time())
    if issued_at > now + 60 or now - issued_at > SESSION_TTL_SECONDS:
        raise HTTPException(status_code=401, detail="Session expired, sign in again")
    if ROLE_RANK[role] < ROLE_RANK.get(required_role, 1):
        raise HTTPException(status_code=403, detail=f"{required_role.capitalize()} role required for this action")
    return {"role": role, "actor": actor}


def check_login_throttle(client_key: str) -> None:
    now = time.time()
    with _FAILED_LOGIN_LOCK:
        recent = [t for t in _FAILED_LOGINS.get(client_key, []) if now - t < FAILED_LOGIN_WINDOW_SECONDS]
        _FAILED_LOGINS[client_key] = recent
        if len(recent) >= MAX_FAILED_LOGINS:
            raise HTTPException(status_code=429, detail="Too many failed sign-in attempts, try again later")


def record_failed_login(client_key: str) -> None:
    with _FAILED_LOGIN_LOCK:
        _FAILED_LOGINS.setdefault(client_key, []).append(time.time())


def issue_session(client_key: str, name: Any, actor: Any, is_guest: bool, access_code: Any) -> Dict[str, Any]:
    """Checks credentials and returns {session_token, role, name, actor, expires_in_seconds}."""
    name = clean_actor(name, "Guest")
    actor = clean_actor(actor, "GUEST" if is_guest else name)
    role = "viewer"
    if not is_guest:
        expected = os.environ.get("SULCUS_ATTENDING_ACCESS_CODE", "")
        if not expected:
            raise HTTPException(status_code=403, detail="Attending sign-in is disabled on this deployment")
        check_login_throttle(client_key)
        if not hmac.compare_digest(str(access_code or "").encode("utf-8"), expected.encode("utf-8")):
            record_failed_login(client_key)
            audit("CLINICAL_SESSION_REJECTED", actor, {"reason": "bad_access_code"})
            raise HTTPException(status_code=401, detail="Invalid access code")
        role = "attending"
    issued_at = int(time.time())
    token = f"slc|{role}|{actor}|{issued_at}|{sign_session(role, actor, issued_at)}"
    audit("CLINICAL_SESSION_STARTED", actor, {"name": name, "role": role})
    return {"session_token": token, "role": role, "name": name, "actor": actor, "expires_in_seconds": SESSION_TTL_SECONDS}


def _azure():
    try:
        return importlib.import_module("src.services.azure_service").azure_service
    except Exception:  # Azure SDK missing or misconfigured: local audit only
        return None


def audit(event_type: str, actor_id: str, details: Dict[str, Any]) -> None:
    """Records an event in the in-process ring buffer and, when configured, in Azure Table Storage."""
    event = {
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "event_type": event_type,
        "actor_id": actor_id,
        "details": details,
    }
    with _LOCAL_AUDIT_LOCK:
        _LOCAL_AUDIT.appendleft(event)
    svc = _azure()
    if svc is not None and getattr(svc, "enabled", False):
        try:
            svc.log_audit_event(event_type=event_type, actor_id=actor_id, details=details)
        except Exception as exc:  # never fail a request because the audit sink is down
            logger.warning("Azure audit write failed: %s", exc)


def recent_audit(limit: int = 50) -> List[Dict[str, Any]]:
    svc = _azure()
    if svc is not None and getattr(svc, "enabled", False):
        try:
            return list(svc.list_recent_audit_events(limit=limit))[:limit]
        except Exception as exc:
            logger.warning("Azure audit read failed, using local buffer: %s", exc)
    with _LOCAL_AUDIT_LOCK:
        return list(_LOCAL_AUDIT)[:limit]
