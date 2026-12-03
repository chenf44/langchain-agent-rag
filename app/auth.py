"""Team accounts: scrypt password hashes, cookie sessions and admin/member roles.

Stored in the same SQLite file as the knowledge base. Session tokens are random
and only their SHA-256 digest is persisted, so a copied database cannot be used
to impersonate a signed-in user.
"""

import hashlib
import hmac
import re
import secrets
import threading
import time
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from app.store import KnowledgeStore

ROLES = ("admin", "member")
USERNAME_RE = re.compile(r"[A-Za-z0-9_.\-㐀-鿿]{2,32}")
MIN_PASSWORD = 8
MAX_PASSWORD = 128
# 2**14 * 8 * 128 bytes = 16 MiB per hash; roughly 50 ms on a laptop.
SCRYPT_N, SCRYPT_R, SCRYPT_P = 2**14, 8, 1


class AuthError(ValueError):
    """An account operation was rejected; the message is safe to show."""


@dataclass(frozen=True)
class User:
    id: int
    username: str
    role: str
    disabled: bool = False

    @property
    def is_admin(self) -> bool:
        return self.role == "admin"

    def public(self) -> dict:
        return {"id": self.id, "username": self.username, "role": self.role}


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.scrypt(
        password.encode("utf-8"), salt=salt, n=SCRYPT_N, r=SCRYPT_R, p=SCRYPT_P, dklen=32
    )
    return f"scrypt${SCRYPT_N}${SCRYPT_R}${SCRYPT_P}${salt.hex()}${digest.hex()}"


def verify_password(password: str, encoded: str) -> bool:
    try:
        scheme, n, r, p, salt, expected = encoded.split("$")
        if scheme != "scrypt":
            return False
        digest = hashlib.scrypt(
            password.encode("utf-8"),
            salt=bytes.fromhex(salt),
            n=int(n),
            r=int(r),
            p=int(p),
            dklen=len(expected) // 2,
        )
    except (ValueError, TypeError):
        return False
    return hmac.compare_digest(digest.hex(), expected)


# Compared against when the username does not exist, so a miss costs as much as a hit.
_DUMMY_HASH = hash_password(secrets.token_urlsafe(16))


def validate_username(username: str) -> str:
    username = username.strip()
    if not USERNAME_RE.fullmatch(username):
        raise AuthError("用户名需为 2–32 个字符，只能包含中英文、数字、点、下划线或连字符")
    return username


def validate_password(password: str) -> str:
    if not MIN_PASSWORD <= len(password) <= MAX_PASSWORD:
        raise AuthError(f"密码长度需为 {MIN_PASSWORD}–{MAX_PASSWORD} 个字符")
    return password


def _token_digest(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def _now() -> datetime:
    return datetime.now(UTC)


class AuthStore:
    def __init__(self, store: KnowledgeStore):
        self.store = store
        with store.connect() as conn:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    username TEXT NOT NULL UNIQUE COLLATE NOCASE,
                    password_hash TEXT NOT NULL,
                    role TEXT NOT NULL CHECK (role IN ('admin', 'member')),
                    disabled INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS sessions (
                    token_hash TEXT PRIMARY KEY,
                    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                    created_at TEXT NOT NULL,
                    expires_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS sessions_user ON sessions(user_id);
            """)

    @staticmethod
    def _user(row) -> User:
        return User(
            id=row["id"], username=row["username"], role=row["role"], disabled=bool(row["disabled"])
        )

    def count_users(self) -> int:
        with self.store.connect() as conn:
            return conn.execute("SELECT COUNT(*) FROM users").fetchone()[0]

    def list_users(self) -> list[User]:
        with self.store.connect() as conn:
            rows = conn.execute("SELECT * FROM users ORDER BY id").fetchall()
        return [self._user(row) for row in rows]

    def get_user(self, username: str) -> User | None:
        with self.store.connect() as conn:
            row = conn.execute(
                "SELECT * FROM users WHERE username=?", (username.strip(),)
            ).fetchone()
        return self._user(row) if row else None

    def create_user(self, username: str, password: str, role: str = "member") -> User:
        username = validate_username(username)
        validate_password(password)
        if role not in ROLES:
            raise AuthError("角色只能是 admin 或 member")
        encoded = hash_password(password)
        with self.store.lock, self.store.connect() as conn:
            if conn.execute("SELECT 1 FROM users WHERE username=?", (username,)).fetchone():
                raise AuthError(f"用户名 {username} 已存在")
            cursor = conn.execute(
                "INSERT INTO users(username, password_hash, role, created_at) VALUES (?,?,?,?)",
                (username, encoded, role, _now().isoformat()),
            )
            user_id = cursor.lastrowid
        return User(id=user_id, username=username, role=role)

    def _require(self, conn, username: str):
        row = conn.execute("SELECT * FROM users WHERE username=?", (username.strip(),)).fetchone()
        if row is None:
            raise AuthError(f"用户 {username} 不存在")
        return row

    @staticmethod
    def _other_active_admins(conn, user_id: int) -> int:
        return conn.execute(
            "SELECT COUNT(*) FROM users WHERE role='admin' AND disabled=0 AND id<>?", (user_id,)
        ).fetchone()[0]

    def set_role(self, username: str, role: str) -> User:
        if role not in ROLES:
            raise AuthError("角色只能是 admin 或 member")
        with self.store.lock, self.store.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = self._require(conn, username)
            if row["role"] == "admin" and role != "admin" and not row["disabled"]:
                if self._other_active_admins(conn, row["id"]) == 0:
                    raise AuthError("至少需要保留一个可用的管理员")
            conn.execute("UPDATE users SET role=? WHERE id=?", (role, row["id"]))
        return User(
            id=row["id"], username=row["username"], role=role, disabled=bool(row["disabled"])
        )

    def set_disabled(self, username: str, disabled: bool) -> User:
        with self.store.lock, self.store.connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = self._require(conn, username)
            if disabled and row["role"] == "admin" and not row["disabled"]:
                if self._other_active_admins(conn, row["id"]) == 0:
                    raise AuthError("至少需要保留一个可用的管理员")
            conn.execute("UPDATE users SET disabled=? WHERE id=?", (int(disabled), row["id"]))
            if disabled:
                conn.execute("DELETE FROM sessions WHERE user_id=?", (row["id"],))
        return User(id=row["id"], username=row["username"], role=row["role"], disabled=disabled)

    def set_password(self, username: str, password: str) -> None:
        validate_password(password)
        encoded = hash_password(password)
        with self.store.lock, self.store.connect() as conn:
            row = self._require(conn, username)
            conn.execute("UPDATE users SET password_hash=? WHERE id=?", (encoded, row["id"]))
            # A reset password must also end sessions opened with the old one.
            conn.execute("DELETE FROM sessions WHERE user_id=?", (row["id"],))

    def authenticate(self, username: str, password: str) -> User | None:
        with self.store.connect() as conn:
            row = conn.execute(
                "SELECT * FROM users WHERE username=?", (username.strip(),)
            ).fetchone()
        if row is None:
            verify_password(password, _DUMMY_HASH)
            return None
        if not verify_password(password, row["password_hash"]) or row["disabled"]:
            return None
        return self._user(row)

    def create_session(self, user: User, lifetime: timedelta) -> str:
        token = secrets.token_urlsafe(32)
        now = _now()
        with self.store.lock, self.store.connect() as conn:
            conn.execute("DELETE FROM sessions WHERE expires_at <= ?", (now.isoformat(),))
            conn.execute(
                "INSERT INTO sessions(token_hash, user_id, created_at, expires_at) VALUES (?,?,?,?)",
                (_token_digest(token), user.id, now.isoformat(), (now + lifetime).isoformat()),
            )
        return token

    def user_for_token(self, token: str) -> User | None:
        if not token or len(token) > 256:
            return None
        with self.store.connect() as conn:
            row = conn.execute(
                """SELECT u.* FROM sessions s JOIN users u ON u.id = s.user_id
                   WHERE s.token_hash=? AND s.expires_at > ? AND u.disabled=0""",
                (_token_digest(token), _now().isoformat()),
            ).fetchone()
        return self._user(row) if row else None

    def revoke_session(self, token: str) -> None:
        if not token:
            return
        with self.store.lock, self.store.connect() as conn:
            conn.execute("DELETE FROM sessions WHERE token_hash=?", (_token_digest(token),))


class LoginThrottle:
    """In-memory limit on failed logins per (client, username). Single process only."""

    def __init__(self, max_failures: int = 5, window_seconds: float = 600):
        self.max_failures = max_failures
        self.window = window_seconds
        self._failures: dict[tuple[str, str], list[float]] = {}
        self._lock = threading.Lock()

    def _recent(self, key: tuple[str, str], now: float) -> list[float]:
        recent = [moment for moment in self._failures.get(key, []) if now - moment < self.window]
        if recent:
            self._failures[key] = recent
        else:
            self._failures.pop(key, None)
        return recent

    def blocked(self, client: str, username: str) -> bool:
        key = (client, username.strip().lower())
        with self._lock:
            return len(self._recent(key, time.monotonic())) >= self.max_failures

    def failure(self, client: str, username: str) -> None:
        key = (client, username.strip().lower())
        with self._lock:
            now = time.monotonic()
            self._failures[key] = [*self._recent(key, now), now]

    def success(self, client: str, username: str) -> None:
        with self._lock:
            self._failures.pop((client, username.strip().lower()), None)
