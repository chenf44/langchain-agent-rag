import io
from datetime import timedelta

import pytest
from fastapi.testclient import TestClient

from app.auth import AuthError, AuthStore, LoginThrottle, verify_password
from app.main import SESSION_COOKIE, create_app
from app.store import KnowledgeStore
from scripts.manage_users import run

PASSWORD = "correct horse 1"


@pytest.fixture
def team_settings(settings):
    return settings.model_copy(update={"auth_required": True})


@pytest.fixture
def accounts(team_settings):
    auth = AuthStore(KnowledgeStore(team_settings.data_dir))
    auth.create_user("alice", PASSWORD, "admin")
    auth.create_user("bob", PASSWORD, "member")
    return auth


@pytest.fixture
def team(team_settings, accounts):
    with TestClient(create_app(team_settings)) as client:
        yield client


def login(client, username, password=PASSWORD):
    return client.post("/api/auth/login", json={"username": username, "password": password})


def upload(client):
    content = "# 团队资料\n\n报销超过五千元需要主管审批。".encode()
    return client.post("/api/documents", files={"file": ("note.md", content, "text/plain")})


def test_everything_but_sign_in_requires_a_session(team):
    assert team.get("/").status_code == 200
    assert team.get("/api/auth/state").json() == {"auth_required": True, "has_users": True}
    for method, path in [
        ("GET", "/api/status"),
        ("GET", "/api/documents"),
        ("GET", "/api/documents?metadata_filter=%7B%22domain%22%3A%5B%22x%22%5D%7D"),
        ("GET", "/api/facets"),
        ("GET", "/api/auth/me"),
        ("POST", "/api/documents/seed"),
    ]:
        assert team.request(method, path).status_code == 401, path
    assert team.post("/api/chat", json={"message": "报销", "mode": "search"}).status_code == 401
    assert upload(team).status_code == 401


def test_first_run_reports_that_no_account_exists(team_settings):
    with TestClient(create_app(team_settings)) as client:
        assert client.get("/api/auth/state").json()["has_users"] is False


def test_login_sets_http_only_session_cookie(team):
    response = login(team, "alice")
    assert response.status_code == 200
    assert response.json()["user"] == {"id": 1, "username": "alice", "role": "admin"}
    cookie = response.headers["set-cookie"].lower()
    assert f"{SESSION_COOKIE}=" in cookie
    assert "httponly" in cookie and "samesite=lax" in cookie
    assert team.get("/api/auth/me").json()["user"]["role"] == "admin"


def test_wrong_password_and_unknown_user_are_indistinguishable(team):
    wrong = login(team, "alice", "wrong-password")
    unknown = login(team, "nobody", "wrong-password")
    assert wrong.status_code == unknown.status_code == 401
    assert wrong.json() == unknown.json()
    assert team.get("/api/status").status_code == 401


def test_repeated_failures_are_throttled_per_account(team):
    for _ in range(5):
        assert login(team, "alice", "bad-password").status_code == 401
    assert login(team, "alice").status_code == 429
    assert login(team, "bob").status_code == 200


def test_throttle_window_expires():
    throttle = LoginThrottle(max_failures=1, window_seconds=0)
    throttle.failure("client", "alice")
    assert throttle.blocked("client", "alice") is False


def test_member_can_read_and_ask_but_not_change_the_library(team):
    login(team, "alice")
    document = upload(team).json()["document"]
    team.post("/api/auth/logout")

    login(team, "bob")
    assert team.get("/api/documents").json()["documents"][0]["id"] == document["id"]
    assert team.get(f"/api/documents/{document['id']}").status_code == 200
    answer = team.post("/api/chat", json={"message": "报销审批", "mode": "search"})
    assert answer.status_code == 200
    assert answer.json()["sources"]
    assert upload(team).status_code == 403
    assert team.post("/api/documents/seed").status_code == 403
    assert team.delete(f"/api/documents/{document['id']}").status_code == 403
    assert len(team.get("/api/documents").json()["documents"]) == 1


def test_admin_can_import_and_delete(team):
    login(team, "alice")
    document = upload(team).json()["document"]
    assert team.delete(f"/api/documents/{document['id']}").json() == {"deleted": True}


def test_logout_revokes_the_session_on_the_server(team):
    login(team, "alice")
    token = team.cookies.get(SESSION_COOKIE)
    assert team.post("/api/auth/logout").json() == {"signed_out": True}
    # Replaying the old cookie value must not work once the user signed out.
    replay = team.get("/api/auth/me", headers={"Cookie": f"{SESSION_COOKIE}={token}"})
    assert replay.status_code == 401


def test_disabling_or_resetting_a_password_ends_existing_sessions(team, accounts):
    login(team, "bob")
    accounts.set_disabled("bob", True)
    assert team.get("/api/auth/me").status_code == 401
    assert login(team, "bob").status_code == 401

    accounts.set_disabled("bob", False)
    login(team, "bob")
    accounts.set_password("bob", "a brand new pass")
    assert team.get("/api/auth/me").status_code == 401
    assert login(team, "bob", "a brand new pass").status_code == 200


def test_expired_session_is_rejected(accounts):
    user = accounts.get_user("bob")
    expired = accounts.create_session(user, timedelta(seconds=-1))
    assert accounts.user_for_token(expired) is None
    fresh = accounts.create_session(user, timedelta(minutes=5))
    assert accounts.user_for_token(fresh).username == "bob"


def test_only_salted_hashes_and_token_digests_are_stored(accounts):
    token = accounts.create_session(accounts.get_user("alice"), timedelta(minutes=1))
    with accounts.store.connect() as conn:
        hashes = [row[0] for row in conn.execute("SELECT password_hash FROM users ORDER BY id")]
        stored_tokens = [row[0] for row in conn.execute("SELECT token_hash FROM sessions")]
    assert all(value.startswith("scrypt$") and PASSWORD not in value for value in hashes)
    assert hashes[0] != hashes[1]  # same password, different salts
    assert verify_password(PASSWORD, hashes[0]) and not verify_password("nope", hashes[0])
    assert token not in stored_tokens


def test_the_last_active_admin_cannot_be_removed(accounts):
    with pytest.raises(AuthError):
        accounts.set_role("alice", "member")
    with pytest.raises(AuthError):
        accounts.set_disabled("alice", True)
    accounts.set_role("bob", "admin")
    assert accounts.set_role("alice", "member").role == "member"


@pytest.mark.parametrize(
    "username,password",
    [("a", PASSWORD), ("bad name", PASSWORD), ("x" * 33, PASSWORD), ("carol", "short")],
)
def test_invalid_accounts_are_rejected(accounts, username, password):
    with pytest.raises(AuthError):
        accounts.create_user(username, password)


def test_usernames_are_case_insensitive(accounts):
    with pytest.raises(AuthError):
        accounts.create_user("ALICE", PASSWORD)
    assert accounts.authenticate("Alice", PASSWORD).username == "alice"


def test_cross_site_login_is_refused(team):
    response = team.post(
        "/api/auth/login",
        json={"username": "alice", "password": PASSWORD},
        headers={"Origin": "http://evil.example"},
    )
    assert response.status_code == 403


def test_single_user_mode_acts_as_local_admin(client):
    me = client.get("/api/auth/me").json()
    assert me == {
        "user": {"id": 0, "username": "管理员", "role": "admin"},
        "auth_required": False,
    }
    assert login(client, "anyone", "anything").status_code == 400


def test_open_instance_can_be_read_only(settings):
    # A public demo: no sign-in, visitors may search and ask but not manage the library.
    guest_settings = settings.model_copy(
        update={"open_access_role": "member", "seed_samples": True}
    )
    with TestClient(create_app(guest_settings)) as guest:
        assert guest.get("/api/auth/me").json() == {
            "user": {"id": 0, "username": "访客", "role": "member"},
            "auth_required": False,
        }
        assert guest.get("/api/status").status_code == 200
        seeded = guest.get("/api/documents").json()["documents"]
        assert len(seeded) == 6  # start-up seeding still works without an admin
        assert upload(guest).status_code == 403
        assert guest.post("/api/documents/seed").status_code == 403
        assert guest.delete("/api/documents/" + seeded[0]["id"]).status_code == 403
        assert len(guest.get("/api/documents").json()["documents"]) == 6
        answer = guest.post("/api/chat", json={"message": "RAG 是什么", "mode": "search"})
        assert answer.status_code == 200
        assert answer.json()["sources"]


def test_manage_users_cli(team_settings, monkeypatch, capsys):
    monkeypatch.setattr("sys.stdin", io.StringIO("first admin password\n"))
    assert run(["add", "root", "--admin", "--password-stdin"], team_settings) == 0
    assert run(["list"], team_settings) == 0
    assert "root\t管理员" in capsys.readouterr().out
    assert run(["role", "root", "member"], team_settings) == 1
    assert "至少需要保留" in capsys.readouterr().err


def test_server_configuration_details_are_worded_for_administrators_only(settings, client):
    # Which variable is missing is the administrator's business; a visitor is told the
    # effect and what they can do instead.
    question = {"message": "RAG 是什么？", "mode": "rag"}
    notice = client.get("/api/status").json()["notice"]
    refused = client.post("/api/chat", json=question)
    assert "DEEPSEEK_API_KEY" in notice
    assert refused.status_code == 503 and "DEEPSEEK_API_KEY" in refused.json()["detail"]

    guest_settings = settings.model_copy(update={"open_access_role": "member"})
    with TestClient(create_app(guest_settings)) as guest:
        notice = guest.get("/api/status").json()["notice"]
        refused = guest.post("/api/chat", json=question)
    assert refused.status_code == 503
    for text in (notice, refused.json()["detail"]):
        assert "没有配置服务器模型" in text
        assert "API_KEY" not in text and ".env" not in text
