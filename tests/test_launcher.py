from pathlib import Path
import sqlite3
import stat

import pytest

from vectorops_code.launcher import Catalog, LocalProject, RemoteProject


def test_catalog_recent_order_identity_and_private_schema(tmp_path: Path) -> None:
    path = tmp_path / "state" / "launcher.sqlite3"
    catalog = Catalog(path)
    assert catalog.recent() == []
    local = tmp_path / "local"
    endpoint = "wss://host.example/runner"
    catalog.remember_local(local)
    (first,) = catalog.recent()
    assert isinstance(first, LocalProject)
    assert catalog.remember_remote(endpoint, "C:\\workspace") is None
    remote, original = catalog.recent()
    assert isinstance(remote, RemoteProject) and remote.workspace == "C:\\workspace"
    assert original == first
    catalog.remember_local(local)
    assert catalog.recent() == [first, remote]
    assert catalog.remember_remote(endpoint, "/new") == remote.workspace
    assert catalog.recent() == [first, remote]
    assert catalog.remember_remote(endpoint, "/new", replace=remote.workspace) is None
    catalog.forget(remote.id)
    assert Catalog(path).recent() == [first]

    db = sqlite3.connect(path)
    try:
        assert db.execute("PRAGMA user_version").fetchone() == (1,)
        assert db.execute("SELECT count(*) FROM connections").fetchone() == (0,)
        with pytest.raises(sqlite3.IntegrityError):
            db.execute("INSERT INTO launcher_settings VALUES ('theme', 'not json')")
        with pytest.raises(sqlite3.IntegrityError):
            db.execute(
                "INSERT INTO projects (kind, last_opened_at) VALUES ('local', 0)"
            )
    finally:
        db.close()
    assert stat.S_IMODE(path.stat().st_mode) == 0o600


def test_unsupported_catalog_version_is_not_changed(tmp_path: Path) -> None:
    path = tmp_path / "launcher.sqlite3"
    db = sqlite3.connect(path)
    try:
        db.execute("PRAGMA user_version = 99")
        with pytest.raises(sqlite3.DatabaseError, match="unsupported"):
            Catalog(path).recent()
        assert db.execute("PRAGMA user_version").fetchone() == (99,)
    finally:
        db.close()
