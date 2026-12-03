"""Re-index existing documents with the current metadata and chunking rules.

Usage (run in the project root):
    uv run python -m scripts.reindex --dry-run          # show what would change, write nothing
    uv run python -m scripts.reindex                    # apply
    uv run python -m scripts.reindex --originals DIR    # rebuild losslessly from original files

Every run plans every document and writes only what differs, so running it again is a
no-op: no backup, no new chunk ids, no dropped vectors. `--force` is kept for older
instructions and has no extra effect.

`--dry-run` never opens the library for writing: it copies the database into a private
temporary directory (removed afterwards), lets the usual start-up migration run on that
copy and plans there. The database file stays byte for byte as it was; only when it is
in WAL mode may SQLite create its `-wal`/`-shm` files beside it, as for any reader. A
real run opens the database as the server does, so on a file from an older version the
additive start-up migration (new columns and tables, WAL mode) runs before the backup.

Before the first write a verified backup of the whole database is written to
`<DATA_DIR>/backups/`. All changes of a run are one transaction; if it fails, nothing is
changed and the backup of that run is removed again. The server may keep running: if a
document is uploaded or deleted in between, the run gives up without changing anything
and can simply be started again.

Files in `--originals` directories (not searched recursively) are matched to stored
documents by SHA-256, never by name; the bundled sample directory is always searched.

Exit status: 0 when every document is up to date or was updated, 1 when the run failed
or at least one document was left untouched (each is listed with the reason).
"""

import argparse
import sqlite3
import sys
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from app.config import Settings
from app.ingest import DocumentError
from app.reindex import ORIGIN_LABELS, STATUS_LABELS, apply_plan, find_originals, plan_reindex
from app.store import DATABASE_NAME, KnowledgeStore, copy_for_reading


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="按当前规则重建知屿资料库的索引")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="只显示将要进行的改动：在系统临时目录里的一份私有副本上规划（用后删除），"
        "不备份，也不写入资料库文件",
    )
    parser.add_argument(
        "--originals",
        action="append",
        default=[],
        metavar="DIR",
        type=Path,
        help="原件所在目录（不含子目录），可重复；按 SHA-256 与库内文档匹配后从原件无损重建",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="为兼容旧用法保留，无额外效果：每次运行都会核对全部文档，只写入有差异的部分",
    )
    return parser


def _document_line(plan) -> str:
    parts = [f"  {plan.name}: {STATUS_LABELS[plan.status]}"]
    if plan.status != "untouched":
        parts.append(ORIGIN_LABELS[plan.origin])
        parts.append(
            f"片段 {len(plan.chunks)}（保留 {plan.kept}，新增 {plan.added}，移除 {len(plan.removed)}）"
        )
        meta = ", ".join(f"{k}={v}" for k, v in plan.metadata.items() if not k.startswith("_"))
        if meta:
            parts.append(meta)
    return " | ".join(parts)


@contextmanager
def open_store(settings: Settings, *, dry_run: bool) -> Iterator[KnowledgeStore]:
    """The library itself, or for a dry run a private copy that is thrown away.

    Opening a store migrates an older file (new columns and tables, WAL mode). A preview
    must not do that to the real database, so it gets a copy made through a read-only
    connection and the migration runs on the copy; the plan is the one a real run makes.
    """
    if not dry_run:
        yield KnowledgeStore(settings.data_dir, settings.max_documents, settings.max_total_chunks)
        return
    source = settings.data_dir / DATABASE_NAME
    if not source.is_file():
        raise DocumentError(f"资料库不存在：{source}")
    with tempfile.TemporaryDirectory(prefix="zhiyu-reindex-") as folder:
        copy_for_reading(source, Path(folder) / DATABASE_NAME)
        yield KnowledgeStore(Path(folder), settings.max_documents, settings.max_total_chunks)


def run(argv: list[str] | None = None, settings: Settings | None = None) -> int:
    args = build_parser().parse_args(argv)
    settings = settings or Settings()
    for directory in args.originals:
        if not directory.is_dir():
            print(f"原件目录不存在：{directory}", file=sys.stderr)
            return 1
    try:
        directories = [*args.originals]
        if settings.sample_dir.is_dir():
            directories.append(settings.sample_dir)
        database = settings.data_dir / DATABASE_NAME
        with open_store(settings, dry_run=args.dry_run) as store:
            plan = plan_reindex(store, settings, originals=find_originals(directories, settings))
            # Write before reporting, so a failed run never prints documents as updated.
            info = None if args.dry_run else apply_plan(store, plan)
        counts = {status: 0 for status in STATUS_LABELS}
        for item in plan.documents:
            counts[item.status] += 1
        print(
            f"重建索引{'（预览，未写入）' if args.dry_run else ''}："
            f"更新 {counts['changed']} 篇，无变化 {counts['unchanged']} 篇，"
            f"未处理 {counts['untouched']} 篇"
        )
        print(
            "原件查找目录（按 SHA-256 匹配，不含子目录）："
            + "、".join(
                f"{directory}{'（内置示例）' if directory == settings.sample_dir else ''}"
                for directory in directories
            )
            if directories
            else "未查找原件"
        )
        for item in plan.documents:
            if item.status == "unchanged" and not item.notes:
                continue
            print(_document_line(item))
            if item.stitched:
                print(
                    f"    拼接：原有片段共 {item.stitched[0]} 字 → 拼接后全文 {item.stitched[1]} 字"
                )
            for note in item.notes:
                print(f"    ! {note}")
        if info is not None:
            print(
                f"备份：{info.path}（已校验：{info.documents} 篇文档 / "
                f"{info.chunks} 个片段 / {info.embeddings} 条向量）"
            )
            print(
                f"恢复方法：停止服务后用该文件替换 {database}，并删除同目录下的 "
                f"{DATABASE_NAME}-wal 与 {DATABASE_NAME}-shm；"
                "账号、密码与登录状态也会回到备份时刻"
            )
        if any(item.added for item in plan.changed):
            print(
                "新增片段将在下次语义检索时重新向量化"
                if not args.dry_run
                else "新增片段在写入后需要重新向量化"
            )
    except (DocumentError, sqlite3.Error, OSError) as exc:
        print(f"操作未完成：{exc}", file=sys.stderr)
        return 1
    untouched = [item.name for item in plan.documents if item.status == "untouched"]
    if untouched:
        print(f"有 {len(untouched)} 篇文档未处理：{'、'.join(untouched)}", file=sys.stderr)
        return 1
    return 0


def main() -> None:
    raise SystemExit(run())


if __name__ == "__main__":
    main()
