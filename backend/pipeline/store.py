"""Tiny SQLite history so a report can be reopened and edited later."""
from __future__ import annotations

import contextlib
import json
import os
import sqlite3
import time
import uuid

DB_PATH = os.environ.get("SCAN_DB", os.path.join(os.path.dirname(__file__), "..", "..", "data", "scan.db"))


@contextlib.contextmanager
def _conn():
    os.makedirs(os.path.dirname(os.path.abspath(DB_PATH)), exist_ok=True)
    c = sqlite3.connect(DB_PATH)
    c.execute(
        """CREATE TABLE IF NOT EXISTS reports(
               id TEXT PRIMARY KEY, title TEXT, date TEXT, template TEXT,
               filename TEXT, created_at REAL, updated_at REAL,
               draft TEXT, pdf_path TEXT)"""
    )
    try:
        yield c
        c.commit()
    finally:
        c.close()


def save(draft: dict, template: str, filename: str, pdf_path: str = "", rid: str = "") -> str:
    rid = rid or uuid.uuid4().hex[:12]
    now = time.time()
    with _conn() as c:
        c.execute(
            "INSERT INTO reports(id,title,date,template,filename,created_at,updated_at,draft,pdf_path)"
            " VALUES(?,?,?,?,?,?,?,?,?)",
            (rid, draft.get("title", ""), draft.get("date", ""), template, filename, now, now,
             json.dumps(draft, ensure_ascii=False), pdf_path),
        )
    return rid


def update(rid: str, draft: dict, template: str, filename: str, pdf_path: str = "") -> None:
    with _conn() as c:
        c.execute(
            "UPDATE reports SET title=?, date=?, template=?, filename=?, updated_at=?, draft=?, pdf_path=? WHERE id=?",
            (draft.get("title", ""), draft.get("date", ""), template, filename, time.time(),
             json.dumps(draft, ensure_ascii=False), pdf_path, rid),
        )


def get(rid: str):
    with _conn() as c:
        row = c.execute(
            "SELECT id,title,date,template,filename,created_at,updated_at,draft,pdf_path"
            " FROM reports WHERE id=?", (rid,)
        ).fetchone()
    if not row:
        return None
    return {
        "id": row[0], "title": row[1], "date": row[2], "template": row[3], "filename": row[4],
        "created_at": row[5], "updated_at": row[6],
        "draft": json.loads(row[7]) if row[7] else None, "pdf_path": row[8],
    }


def list_reports(limit: int = 50):
    with _conn() as c:
        rows = c.execute(
            "SELECT id,title,date,template,filename,updated_at FROM reports"
            " ORDER BY updated_at DESC LIMIT ?", (limit,)
        ).fetchall()
    return [
        {"id": r[0], "title": r[1], "date": r[2], "template": r[3], "filename": r[4], "updated_at": r[5]}
        for r in rows
    ]


def delete(rid: str) -> bool:
    with _conn() as c:
        cur = c.execute("DELETE FROM reports WHERE id=?", (rid,))
        return cur.rowcount > 0
