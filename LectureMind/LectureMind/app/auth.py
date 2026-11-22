"""Login: username + password (bcrypt hash) -> JWT stored in an httpOnly cookie."""
from datetime import UTC, datetime, timedelta

import bcrypt
import jwt
from fastapi import HTTPException, Request

from .config import JWT_SECRET, TOKEN_HOURS
from .db import get_db

COOKIE = "lm_token"


def hash_password(password: str) -> str:
    return bcrypt.hashpw(password.encode(), bcrypt.gensalt()).decode()


def check_password(password: str, hashed: str) -> bool:
    return bcrypt.checkpw(password.encode(), hashed.encode())


def make_token(user_id: int, username: str) -> str:
    payload = {"sub": str(user_id), "name": username, "exp": datetime.now(UTC) + timedelta(hours=TOKEN_HOURS)}
    return jwt.encode(payload, JWT_SECRET, algorithm="HS256")


def user_from_request(request: Request) -> dict | None:
    token = request.cookies.get(COOKIE)
    if not token:
        return None
    try:
        payload = jwt.decode(token, JWT_SECRET, algorithms=["HS256"])
    except jwt.PyJWTError:
        return None
    with get_db() as db:
        row = db.execute("SELECT id, username FROM users WHERE id = ?", (int(payload["sub"]),)).fetchone()
    return dict(row) if row else None


def current_user(request: Request) -> dict:
    """FastAPI dependency for API routes."""
    user = user_from_request(request)
    if not user:
        raise HTTPException(401, "Please log in")
    return user
