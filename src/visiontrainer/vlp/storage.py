"""单来源本地 SQLite。目录与检查点原子替换，缓存和独立持有的副本分表。"""
from __future__ import annotations

import hashlib
import json
import sqlite3
from contextlib import closing, contextmanager
from pathlib import Path

from .sync import SyncState


class SourceStore:
    def __init__(self, root: Path, instance: str, caller: str, bindings: dict, grant: str):
        root.mkdir(parents=True, exist_ok=True)
        key = json.dumps([instance, caller, {k: sorted(v) for k, v in bindings.items()}, grant], sort_keys=True)
        self.path = root / (hashlib.sha256(key.encode()).hexdigest() + ".sqlite")
        with self.open() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS local(key TEXT PRIMARY KEY, value TEXT);
                CREATE TABLE IF NOT EXISTS cache(id TEXT PRIMARY KEY, digest TEXT, data BLOB);
                CREATE TABLE IF NOT EXISTS held(id TEXT, digest TEXT, data BLOB, context TEXT,
                    PRIMARY KEY(id,digest));
            """)

    @contextmanager
    def open(self):
        with closing(sqlite3.connect(self.path)) as db, db:
            yield db

    def load(self):
        with self.open() as db:
            data = {k: json.loads(v) for k, v in db.execute("SELECT key,value FROM local")}
        saved = data.get("snapshot")
        if saved:
            for key in ("task_ids", "narrowed_out", "pending_downloads"):
                saved[key] = set(saved[key])
            data["snapshot"] = SyncState(**saved)
        return data

    def save(self, state, updated, settings, gap):
        with self.open() as db:
            if state is None:
                db.execute("DELETE FROM cache")
            else:
                keep = {(r["resource_id"], r.get("sha256")) for o in state.index.values()
                        for r in o.get("resources", []) if r["status"] == "available"}
                stale = [(k,) for k, digest in db.execute("SELECT id,digest FROM cache") if (k, digest) not in keep]
                db.executemany("DELETE FROM cache WHERE id=?", stale)
            values = {"snapshot": vars(state) if state else None, "updated": updated, "settings": settings, "gap": gap}
            db.executemany("INSERT OR REPLACE INTO local VALUES(?,?)",
                           [(k, json.dumps(v, default=sorted)) for k, v in values.items()])

    def read(self, rid, digest, *, held=False):
        table = "held" if held else "cache"
        with self.open() as db:
            row = db.execute(f"SELECT data FROM {table} WHERE id=? AND digest=?", (rid, digest)).fetchone()
        if row and hashlib.sha256(row[0]).hexdigest() == digest:
            return row[0]
        return None

    def save_bytes(self, resource, data, *, context=None):
        args = (resource["resource_id"], resource["sha256"], data)
        with self.open() as db:
            if context is None:
                db.execute("INSERT OR REPLACE INTO cache VALUES(?,?,?)", args)
            else:
                db.execute("INSERT OR IGNORE INTO held VALUES(?,?,?,?)", (*args, json.dumps(context)))

    def inventory(self):
        with self.open() as db:
            return ({row[0] for row in db.execute("SELECT id FROM cache")},
                    set(db.execute("SELECT id,digest FROM held")))

    def holdings(self):
        with self.open() as db:
            return [{"resource_id": rid, "sha256": digest, "observation_id": json.loads(context)["observation_id"]}
                    for rid, digest, context in db.execute("SELECT id,digest,context FROM held ORDER BY rowid DESC")]
