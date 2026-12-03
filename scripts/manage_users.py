"""Manage team accounts from the server's terminal.

Usage (run in the project root):
    uv run python -m scripts.manage_users add alice --admin   # first administrator
    uv run python -m scripts.manage_users add bob             # a member
    uv run python -m scripts.manage_users list
    uv run python -m scripts.manage_users role bob admin
    uv run python -m scripts.manage_users disable bob         # also signs bob out
    uv run python -m scripts.manage_users enable bob
    uv run python -m scripts.manage_users passwd bob          # also signs bob out

Passwords are typed at a hidden prompt (or one line on stdin with --password-stdin)
and are never accepted as command-line arguments, which would leak into shell history.
"""

import argparse
import getpass
import sys

from app.auth import AuthError, AuthStore
from app.config import Settings
from app.store import KnowledgeStore

ROLE_LABELS = {"admin": "管理员", "member": "成员"}


def read_password(from_stdin: bool) -> str:
    if from_stdin:
        return sys.stdin.readline().rstrip("\n")
    first = getpass.getpass("新密码（至少 8 位）：")
    if getpass.getpass("再输入一次：") != first:
        raise AuthError("两次输入的密码不一致")
    return first


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="管理知屿团队账号")
    commands = parser.add_subparsers(dest="command", required=True)

    add = commands.add_parser("add", help="新建账号")
    add.add_argument("username")
    add.add_argument("--admin", action="store_true", help="设为管理员（默认是成员）")
    add.add_argument("--password-stdin", action="store_true", help="从标准输入读取一行密码")

    commands.add_parser("list", help="列出全部账号")

    role = commands.add_parser("role", help="修改角色")
    role.add_argument("username")
    role.add_argument("role", choices=["admin", "member"])

    for name, text in (("disable", "停用账号并让其退出登录"), ("enable", "重新启用账号")):
        commands.add_parser(name, help=text).add_argument("username")

    passwd = commands.add_parser("passwd", help="重置密码并让其退出登录")
    passwd.add_argument("username")
    passwd.add_argument("--password-stdin", action="store_true", help="从标准输入读取一行密码")
    return parser


def run(argv: list[str] | None = None, settings: Settings | None = None) -> int:
    args = build_parser().parse_args(argv)
    settings = settings or Settings()
    store = KnowledgeStore(settings.data_dir, settings.max_documents, settings.max_total_chunks)
    auth = AuthStore(store)
    try:
        if args.command == "add":
            user = auth.create_user(
                args.username,
                read_password(args.password_stdin),
                "admin" if args.admin else "member",
            )
            print(f"已创建{ROLE_LABELS[user.role]}：{user.username}")
        elif args.command == "list":
            users = auth.list_users()
            if not users:
                print(
                    "还没有账号。先运行：uv run python -m scripts.manage_users add 用户名 --admin"
                )
            for user in users:
                state = "（已停用）" if user.disabled else ""
                print(f"{user.username}\t{ROLE_LABELS[user.role]}{state}")
        elif args.command == "role":
            user = auth.set_role(args.username, args.role)
            print(f"{user.username} 现在是{ROLE_LABELS[user.role]}")
        elif args.command in {"disable", "enable"}:
            user = auth.set_disabled(args.username, args.command == "disable")
            print(f"{user.username} 已{'停用' if user.disabled else '启用'}")
        elif args.command == "passwd":
            auth.set_password(args.username, read_password(args.password_stdin))
            print(f"已重置 {args.username} 的密码，原有登录已失效")
    except AuthError as exc:
        print(f"操作未完成：{exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(run())
