"""bcrypt password hashing, signed HttpOnly session cookies, and CSRF validation."""

from __future__ import annotations

import hmac
import secrets

import bcrypt
from fastapi import Request
from itsdangerous import BadSignature, SignatureExpired, URLSafeTimedSerializer

from app.config import settings


def hash_password(plain_password: str) -> str:
    return bcrypt.hashpw(plain_password.encode("utf-8"), bcrypt.gensalt(rounds=12)).decode("utf-8")


def verify_password(plain_password: str, password_hash: str) -> bool:
    try:
        return bcrypt.checkpw(plain_password.encode("utf-8"), password_hash.encode("utf-8"))
    except (ValueError, TypeError):
        return False


def _serializer() -> URLSafeTimedSerializer:
    return URLSafeTimedSerializer(settings.secret_key, salt="citevault-session-v1")


def create_session_token(user_id: int) -> str:
    return _serializer().dumps({"uid": user_id})


def decode_session_token(token: str | None) -> int | None:
    if not token:
        return None
    try:
        data = _serializer().loads(token, max_age=settings.session_max_age_seconds)
        uid = data.get("uid")
        return int(uid) if isinstance(uid, int) else None
    except (BadSignature, SignatureExpired, ValueError, TypeError):
        return None


def generate_csrf_token() -> str:
    return secrets.token_hex(24)


def verify_csrf(request: Request, submitted_token: str | None) -> bool:
    cookie_token = request.cookies.get("cv_csrf", "")
    if not cookie_token or not submitted_token:
        return False
    return hmac.compare_digest(cookie_token, submitted_token)
