import asyncio
from contextlib import ExitStack
import errno
import json
from pathlib import Path
import secrets
import socket
from threading import Event
from typing import Iterator
from unittest.mock import MagicMock, patch
from urllib.parse import parse_qs, urlsplit

import pytest
from websockets.asyncio.client import connect
from websockets.typing import Origin

from vectorops_code.desktop import _remote_workspace, launch, validate_endpoint
from vectorops_code.assets import AssetServer
from vectorops_code import credentials
from vectorops_code.launcher import Catalog, LocalProject, RemoteProject
from vectorops_code import worker as worker_module
from vectorops_code.worker import Worker


@pytest.fixture(autouse=True)
def launcher_state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.setenv("VECTOROPS_CODE_CONFIG_DIR", str(tmp_path / "credentials"))


@pytest.fixture
def picker_window() -> Iterator[tuple[MagicMock, MagicMock]]:
    webview = MagicMock()
    window = webview.create_window.return_value
    with (
        patch.dict("sys.modules", {"webview": webview}),
        patch("vectorops_code.desktop.AssetServer") as assets,
        patch("vectorops_code.desktop.Worker") as worker,
    ):
        assets.return_value.__enter__.return_value.origin = "http://127.0.0.1:8766"
        window.get_current_url.return_value = "http://127.0.0.1:8766/?mode=picker"
        worker.return_value.start.return_value = "ws://127.0.0.1:8765"
        yield webview, worker


@pytest.fixture(autouse=True)
def application_identity() -> Iterator[MagicMock]:
    with patch(
        "vectorops_code.desktop.configure_application", return_value="/icons/app.png"
    ) as configure:
        yield configure


@pytest.mark.parametrize(
    "endpoint",
    [
        "ws://example.com",
        "https://example.com",
        "wss://user:password@example.com",
        "ws://localhost/#secret",
        "ws://localhost:0",
        "wss://example.com:65536",
        "wss://example.com:invalid",
    ],
)
def test_unsafe_endpoint(endpoint: str) -> None:
    with pytest.raises(ValueError):
        validate_endpoint(endpoint)


@pytest.mark.parametrize(
    "endpoint",
    ["ws://127.0.0.1:8765", "ws://localhost:8765", "wss://example.com/runner"],
)
def test_safe_endpoint(endpoint: str) -> None:
    assert validate_endpoint(endpoint) == endpoint


@pytest.mark.parametrize("relative", [False, True])
def test_window_title_includes_workspace(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    relative: bool,
    application_identity: MagicMock,
) -> None:
    monkeypatch.chdir(tmp_path)
    workspace = Path("project workspace")
    if not relative:
        workspace = tmp_path / workspace
    workspace.mkdir()
    webview = MagicMock()
    with (
        patch.dict("sys.modules", {"webview": webview}),
        patch("vectorops_code.desktop.AssetServer") as assets,
        patch("vectorops_code.desktop.Worker") as worker,
    ):
        assets.return_value.__enter__.return_value.origin = "http://127.0.0.1:8766"
        worker.return_value.start.return_value = "ws://127.0.0.1:8765"
        launch(workspace)

    assert (
        webview.create_window.call_args.args[0]
        == f"VectorOps Code - {workspace.resolve()}"
    )
    assert webview.create_window.call_args.kwargs["text_select"] is True
    webview.start.assert_called_once()
    assert callable(webview.start.call_args.args[0])
    assert webview.start.call_args.kwargs["icon"] == "/icons/app.png"
    application_identity.assert_called_once_with()
    worker.assert_called_once_with(
        workspace.resolve(), worker.call_args.args[1], "http://127.0.0.1:8766"
    )
    assets.assert_called_once_with(port=0)
    worker.return_value.close.assert_called_once_with(raise_failure=True)
    (project,) = Catalog().recent()
    assert isinstance(project, LocalProject) and project.path == str(
        workspace.resolve()
    )


def test_picker_starts_no_worker_until_selection_and_relocates(
    picker_window: tuple[MagicMock, MagicMock], tmp_path: Path
) -> None:
    webview, worker = picker_window
    window = webview.create_window.return_value
    catalog = Catalog()
    catalog.remember_local(tmp_path / "old")
    (project,) = catalog.recent()

    def select(*args: object, **kwargs: object) -> None:
        worker.assert_not_called()
        assert (
            webview.create_window.call_args.args[1]
            == window.get_current_url.return_value
        )
        api = {f.__name__: f for f in window.expose.call_args.args}
        listed = api["list_projects"]()["projects"]
        assert listed == [project.model_dump()]
        assert api["open_project"](project.id)["missing"] is True
        window.create_file_dialog.return_value = None
        assert api["open_folder"](project.id) == {}
        worker.assert_not_called()
        window.create_file_dialog.return_value = (str(tmp_path),)
        assert "managed=1" in api["open_folder"](project.id)["url"]
        assert api["list_projects"]().get("error")

    webview.start.side_effect = select
    launch()
    worker.assert_called_once()
    worker.return_value.close.assert_called_once_with(raise_failure=True)
    (relocated,) = catalog.recent()
    assert isinstance(relocated, LocalProject)
    assert (relocated.id, relocated.path) == (project.id, str(tmp_path.resolve()))


def test_picker_can_retry_after_worker_start_failure(
    picker_window: tuple[MagicMock, MagicMock],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    webview, worker = picker_window
    window = webview.create_window.return_value
    monkeypatch.chdir(tmp_path)
    worker.return_value.start.side_effect = [
        RuntimeError("worker failed"),
        "ws://localhost:1234",
    ]

    def select(*args: object, **kwargs: object) -> None:
        api = {f.__name__: f for f in window.expose.call_args.args}
        assert api["open_current_directory"]() == {"error": "worker failed"}
        assert Catalog().recent() == []
        assert "managed=1" in api["open_current_directory"]()["url"]

    webview.start.side_effect = select
    launch()


def test_unreadable_catalog_does_not_prevent_opening_current_directory(
    picker_window: tuple[MagicMock, MagicMock],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    webview, worker = picker_window
    window = webview.create_window.return_value
    monkeypatch.chdir(tmp_path)
    state = Catalog().path
    state.parent.mkdir(parents=True)
    state.write_text("not a database")

    def select(*args: object, **kwargs: object) -> None:
        api = {f.__name__: f for f in window.expose.call_args.args}
        assert api["list_projects"]().get("error")
        assert "managed=1" in api["open_current_directory"]()["url"]

    webview.start.side_effect = select
    launch()
    worker.return_value.close.assert_called_once()
    assert state.read_text() == "not a database"


def test_picker_remote_requires_token_and_workspace_confirmation(
    picker_window: tuple[MagicMock, MagicMock],
) -> None:
    webview, worker = picker_window
    window = webview.create_window.return_value
    endpoint = "wss://remote.example/runner"
    token = secrets.token_urlsafe(32)
    token_path = credentials.token_path("connections", endpoint)
    catalog = Catalog()
    catalog.remember_remote(endpoint, "/old")
    (project,) = catalog.recent()

    def select(*args: object, **kwargs: object) -> None:
        api = {f.__name__: f for f in window.expose.call_args.args}
        assert api["open_project"](project.id)["needs_token"] is True
        assert api["open_project"](project.id, token) == {"workspace": "/new"}
        assert catalog.recent() == [project]
        assert not token_path.exists()
        assert "managed=0" in api["open_project"](project.id, token, "/new")["url"]

    webview.start.side_effect = select
    with patch(
        "vectorops_code.desktop._remote_workspace", return_value="/new"
    ) as probe:
        launch()
    worker.assert_not_called()
    assert probe.await_count == 2
    assert credentials.read_token(token_path) == token
    (updated,) = catalog.recent()
    assert isinstance(updated, RemoteProject)
    assert (updated.id, updated.workspace) == (project.id, "/new")
    catalog.forget(updated.id)
    assert token_path.exists()


def test_direct_remote_remembers_only_matching_reported_workspace() -> None:
    webview = MagicMock()
    endpoint = "ws://localhost:1234"
    with (
        patch.dict("sys.modules", {"webview": webview}),
        patch("vectorops_code.desktop.AssetServer") as assets,
    ):
        origin = "http://127.0.0.1:8766"
        assets.return_value.__enter__.return_value.origin = origin
        window = webview.create_window.return_value
        window.get_current_url.return_value = f"{origin}/"

        def report(**kwargs: object) -> None:
            (remember,) = window.expose.call_args.args
            assert Catalog().recent() == []
            assert remember("ws://other:1234", "/unrelated") is None
            assert Catalog().recent() == []
            assert remember(endpoint, "/project") is None
            assert remember(endpoint, "/different") == "/project"

        webview.start.side_effect = report
        launch(None, endpoint, secrets.token_urlsafe(32))
    (project,) = Catalog().recent()
    assert isinstance(project, RemoteProject) and project.workspace == "/project"


@pytest.mark.asyncio
async def test_owned_worker_stops_and_joins(tmp_path: Path) -> None:
    origin = Origin("http://127.0.0.1:8766")
    token = secrets.token_urlsafe(32)
    worker = Worker(tmp_path, token, origin)
    endpoint = await asyncio.to_thread(worker.start)
    try:
        async with connect(endpoint, origin=origin) as socket:
            await socket.send(
                json.dumps({"kind": "authenticate", "version": 2, "token": token})
            )
            assert json.loads(await socket.recv())["kind"] == "authenticated"
        assert await _remote_workspace(endpoint, token, origin) == str(
            tmp_path.resolve()
        )
    finally:
        await asyncio.to_thread(worker.close)
    assert not worker.thread.is_alive()


def test_asset_servers_allocate_distinct_available_ports(tmp_path: Path) -> None:
    (tmp_path / "index.html").write_text("ready")
    with socket.socket() as occupied:
        occupied.bind(("127.0.0.1", 0))
        occupied.listen()
        with AssetServer(tmp_path) as first, AssetServer(tmp_path) as second:
            ports = {
                first.server.server_port,
                second.server.server_port,
                occupied.getsockname()[1],
            }
            assert len(ports) == 3
            assert 0 not in ports


def test_workers_for_different_projects_allocate_distinct_ports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("VOPS_RUNNER_CONFIG_DIR", str(tmp_path / "config"))
    first_project, second_project = tmp_path / "one", tmp_path / "two"
    first_project.mkdir()
    second_project.mkdir()
    first = Worker(first_project, secrets.token_urlsafe(32), "http://127.0.0.1:1234")
    second = Worker(second_project, secrets.token_urlsafe(32), "http://127.0.0.1:2345")
    try:
        assert first.start() != second.start()
    finally:
        second.close()
        first.close()


def test_local_launch_ignores_occupied_conventional_ports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("VOPS_RUNNER_CONFIG_DIR", str(tmp_path / "config"))
    (tmp_path / "index.html").write_text("ready")
    webview = MagicMock()
    with ExitStack() as stack:
        for port in (8765, 8766):
            listener = stack.enter_context(socket.socket())
            try:
                listener.bind(("127.0.0.1", port))
                listener.listen()
            except OSError as exc:
                if exc.errno != errno.EADDRINUSE:
                    raise
        stack.enter_context(patch.dict("sys.modules", {"webview": webview}))
        stack.enter_context(
            patch(
                "vectorops_code.desktop.AssetServer",
                side_effect=lambda port: AssetServer(tmp_path, port),
            )
        )
        launch(tmp_path)
    url = urlsplit(webview.create_window.call_args.args[1])
    assert parse_qs(url.fragment)["managed"] == ["1"]
    endpoint = urlsplit(parse_qs(url.fragment)["endpoint"][0])
    assert url.port not in (0, 8765, 8766)
    assert endpoint.port not in (0, 8765, 8766, url.port)


@pytest.mark.parametrize("port", [0, 8766])
def test_attached_desktop_does_not_own_worker(port: int) -> None:
    webview = MagicMock()
    with (
        patch.dict("sys.modules", {"webview": webview}),
        patch("vectorops_code.desktop.AssetServer") as assets,
        patch("vectorops_code.desktop.Worker") as worker,
    ):
        launch(None, "ws://localhost:1234", secrets.token_urlsafe(32), port)
    assets.assert_called_once_with(port=port)
    assert (
        webview.create_window.call_args.args[0]
        == "VectorOps Code - ws://localhost:1234"
    )
    assert webview.create_window.call_args.kwargs["text_select"] is True
    worker.assert_not_called()
    webview.start.assert_called_once_with(icon="/icons/app.png")
    assert parse_qs(urlsplit(webview.create_window.call_args.args[1]).fragment)[
        "managed"
    ] == ["0"]


def test_worker_failure_is_shown_in_window(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    webview = MagicMock()
    webview.start.side_effect = lambda monitor, **kwargs: monitor()
    with (
        patch.dict("sys.modules", {"webview": webview}),
        patch("vectorops_code.desktop.AssetServer"),
        patch("vectorops_code.desktop.Worker") as worker,
    ):
        worker.return_value.finished.is_set.return_value = True
        worker.return_value.failure = RuntimeError("worker stopped unexpectedly")
        launch(tmp_path)
    webview.create_window.return_value.load_html.assert_called_once()
    assert (
        "Local runner stopped"
        in webview.create_window.return_value.load_html.call_args.args[0]
    )
    assert "worker stopped unexpectedly" in capsys.readouterr().err


def test_window_creation_cancelled_cleans_up_worker(tmp_path: Path) -> None:
    webview = MagicMock()
    webview.create_window.return_value = None
    with (
        patch.dict("sys.modules", {"webview": webview}),
        patch("vectorops_code.desktop.AssetServer"),
        patch("vectorops_code.desktop.Worker") as worker,
    ):
        launch(tmp_path)
    webview.start.assert_not_called()
    worker.return_value.close.assert_called_once_with(raise_failure=True)


def test_startup_failure_is_not_masked_by_cleanup(tmp_path: Path) -> None:
    webview = MagicMock()
    with (
        patch.dict("sys.modules", {"webview": webview}),
        patch("vectorops_code.desktop.AssetServer"),
        patch("vectorops_code.desktop.Worker") as worker,
    ):
        worker.return_value.start.side_effect = ValueError("original startup error")
        with pytest.raises(ValueError, match="original startup error"):
            launch(tmp_path)
    worker.return_value.close.assert_called_once_with(raise_failure=False)


def test_startup_timeout_cancels_and_joins(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stopped = Event()

    async def never_ready(self: Worker) -> None:
        self.loop = asyncio.get_running_loop()
        self.task = asyncio.current_task()
        try:
            await asyncio.Event().wait()
        finally:
            stopped.set()

    monkeypatch.setattr(worker_module, "START_TIMEOUT", 0.05)
    monkeypatch.setattr(Worker, "_serve", never_ready)
    worker = Worker(tmp_path, "token", "http://localhost")
    try:
        with pytest.raises(RuntimeError, match="startup timed out"):
            worker.start()
    finally:
        worker.close()
    assert stopped.is_set()
    assert not worker.thread.is_alive()


def test_original_startup_timeout_is_preserved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def fail(self: Worker) -> None:
        raise TimeoutError("original backend timeout")

    monkeypatch.setattr(Worker, "_serve", fail)
    worker = Worker(tmp_path, "token", "http://localhost")
    try:
        with pytest.raises(TimeoutError, match="original backend timeout"):
            worker.start()
    finally:
        worker.close(raise_failure=False)


def test_unresponsive_worker_has_bounded_shutdown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    release = Event()

    async def blocked(self: Worker) -> None:
        self.ready.set_result("ws://localhost:1234")
        release.wait()

    monkeypatch.setattr(worker_module, "STOP_TIMEOUT", 0.01)
    monkeypatch.setattr(Worker, "_serve", blocked)
    worker = Worker(tmp_path, "token", "http://localhost")
    worker.start()
    try:
        with pytest.raises(RuntimeError, match="shutdown timed out"):
            worker.close()
        assert worker.thread.daemon
    finally:
        release.set()
        worker.thread.join(timeout=2)
    assert not worker.thread.is_alive()


def test_shutdown_cancels_cooperative_worker_after_grace_period(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cancelled = Event()

    async def waiting(self: Worker) -> None:
        self.loop = asyncio.get_running_loop()
        self.task = asyncio.current_task()
        self.ready.set_result("ws://localhost:1234")
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    monkeypatch.setattr(worker_module, "STOP_TIMEOUT", 0.05)
    monkeypatch.setattr(Worker, "_serve", waiting)
    worker = Worker(tmp_path, "token", "http://localhost")
    worker.start()
    worker.close()
    assert cancelled.is_set()
    assert not worker.thread.is_alive()


def test_project_ownership_error_is_preserved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("VOPS_RUNNER_CONFIG_DIR", str(tmp_path / "config"))
    first = Worker(tmp_path, secrets.token_urlsafe(32), "http://localhost")
    second = Worker(tmp_path, secrets.token_urlsafe(32), "http://localhost")
    first.start()
    try:
        with pytest.raises(RuntimeError, match="another runner owns this project"):
            second.start()
    finally:
        second.close(raise_failure=False)
        first.close()
