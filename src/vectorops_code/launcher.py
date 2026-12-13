"""The desktop user's project catalog, independent of the Runner host."""

from contextlib import closing, contextmanager
import os
from pathlib import Path
import sqlite3
import sys
import time
from typing import Iterator, Literal, Optional

import pydantic
from vectorops.runner.global_config import private_directory


class LocalProject(pydantic.BaseModel):
    id: int
    label: Optional[str]
    kind: Literal["local"] = "local"
    path: str


class RemoteProject(pydantic.BaseModel):
    id: int
    label: Optional[str]
    kind: Literal["remote"] = "remote"
    endpoint: str
    workspace: str


Project = LocalProject | RemoteProject

_SCHEMA = (
    """CREATE TABLE connections (
        id INTEGER PRIMARY KEY,
        transport TEXT NOT NULL CHECK (transport = 'websocket'),
        endpoint_url TEXT NOT NULL UNIQUE
    )""",
    """CREATE TABLE projects (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        label TEXT,
        kind TEXT NOT NULL,
        local_path TEXT UNIQUE,
        connection_id INTEGER UNIQUE REFERENCES connections (id),
        remote_workspace TEXT,
        last_opened_at INTEGER NOT NULL,
        CHECK (
            (kind = 'local' AND local_path IS NOT NULL
             AND connection_id IS NULL AND remote_workspace IS NULL)
            OR
            (kind = 'remote' AND local_path IS NULL
             AND connection_id IS NOT NULL AND remote_workspace IS NOT NULL)
        )
    )""",
    """CREATE TABLE launcher_settings (
        key TEXT PRIMARY KEY NOT NULL,
        value_json TEXT NOT NULL CHECK (json_valid(value_json))
    )""",
    "CREATE INDEX projects_recent ON projects (last_opened_at DESC, id DESC)",
)

_PROJECTS = """SELECT p.id, p.label, p.kind, p.local_path AS path,
                     c.endpoint_url AS endpoint, p.remote_workspace AS workspace
              FROM projects AS p LEFT JOIN connections AS c ON c.id = p.connection_id"""


def catalog_path() -> Path:
    state = Path(os.environ.get("XDG_STATE_HOME", ""))
    if state.is_absolute():
        root = state / "vectorops-code"
    elif sys.platform == "darwin":
        root = Path.home() / "Library/Application Support/VectorOps Code"
    elif sys.platform == "win32":
        local = os.environ.get("LOCALAPPDATA")
        root = (
            Path(local) if local else Path.home() / "AppData/Local"
        ) / "VectorOps Code"
    else:
        root = Path.home() / ".local/state/vectorops-code"
    return root / "launcher.sqlite3"


class Catalog:
    def __init__(self, path: Optional[Path] = None) -> None:
        self.path = path if path is not None else catalog_path()

    @contextmanager
    def _database(self) -> Iterator[sqlite3.Connection]:
        private_directory(self.path.parent)
        descriptor = os.open(self.path, os.O_CREAT | os.O_RDONLY, 0o600)
        os.close(descriptor)
        with closing(sqlite3.connect(self.path, timeout=2)) as db, db:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA foreign_keys = ON")
            db.execute("BEGIN IMMEDIATE")
            version = db.execute("PRAGMA user_version").fetchone()[0]
            if version == 0:
                for statement in _SCHEMA:
                    db.execute(statement)
                db.execute("PRAGMA user_version = 1")
            elif version != 1:
                raise sqlite3.DatabaseError("unsupported launcher catalog version")
            yield db

    @staticmethod
    def _project(row: sqlite3.Row) -> Project:
        model = LocalProject if row["kind"] == "local" else RemoteProject
        return model.model_validate(dict(row))

    def recent(self) -> list[Project]:
        with self._database() as db:
            return [
                self._project(row)
                for row in db.execute(
                    _PROJECTS + " ORDER BY p.last_opened_at DESC, p.id DESC"
                )
            ]

    def project(self, project_id: int) -> Optional[Project]:
        with self._database() as db:
            row = db.execute(_PROJECTS + " WHERE p.id = ?", (project_id,)).fetchone()
            return self._project(row) if row is not None else None

    def remember_local(self, path: Path, *, relocate: Optional[int] = None) -> None:
        with self._database() as db:
            if relocate is not None:
                changed = db.execute(
                    """UPDATE projects SET local_path = ?, last_opened_at = ?
                       WHERE id = ? AND kind = 'local' AND NOT EXISTS (
                           SELECT 1 FROM projects WHERE local_path = ? AND id != ?
                       )""",
                    (str(path), time.time_ns(), relocate, str(path), relocate),
                )
                if changed.rowcount:
                    return
                db.execute(
                    "DELETE FROM projects WHERE id = ? AND kind = 'local'", (relocate,)
                )
            db.execute(
                """INSERT INTO projects (kind, local_path, last_opened_at) VALUES ('local', ?, ?)
                   ON CONFLICT(local_path) DO UPDATE SET last_opened_at = excluded.last_opened_at""",
                (str(path), time.time_ns()),
            )

    def remember_remote(
        self, endpoint: str, workspace: str, *, replace: Optional[str] = None
    ) -> Optional[str]:
        """Return the conflicting saved workspace, unless its replacement was approved."""
        with self._database() as db:
            db.execute(
                """INSERT INTO connections (transport, endpoint_url) VALUES ('websocket', ?)
                   ON CONFLICT(endpoint_url) DO NOTHING""",
                (endpoint,),
            )
            row = db.execute(
                """SELECT c.id, p.remote_workspace FROM connections AS c
                   LEFT JOIN projects AS p ON p.connection_id = c.id WHERE c.endpoint_url = ?""",
                (endpoint,),
            ).fetchone()
            saved: Optional[str] = row["remote_workspace"]
            if saved is not None and saved not in (workspace, replace):
                return saved
            db.execute(
                """INSERT INTO projects (kind, connection_id, remote_workspace, last_opened_at)
                   VALUES ('remote', ?, ?, ?)
                   ON CONFLICT(connection_id) DO UPDATE SET
                       remote_workspace = excluded.remote_workspace,
                       last_opened_at = excluded.last_opened_at""",
                (row["id"], workspace, time.time_ns()),
            )
            return None

    def forget(self, project_id: int) -> None:
        with self._database() as db:
            row = db.execute(
                "DELETE FROM projects WHERE id = ? RETURNING connection_id",
                (project_id,),
            ).fetchone()
            if row is not None and row["connection_id"] is not None:
                db.execute(
                    "DELETE FROM connections WHERE id = ?", (row["connection_id"],)
                )
