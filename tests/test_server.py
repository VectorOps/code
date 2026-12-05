import asyncio
import json
from pathlib import Path
import secrets
from typing import Optional

import pytest
from pydantic import JsonValue
from websockets.asyncio.client import connect, ClientConnection
from websockets.exceptions import ConnectionClosed, InvalidStatus
from websockets.typing import Origin

from vectorops.runner.control import protocol
from vectorops.runner.control.service import RunnerService

from vectorops_code.server import websocket_server
from vectorops_code.assets import AssetServer
from vectorops_code.worker import Worker

ORIGIN = Origin("http://127.0.0.1:5173")


@pytest.fixture
def waiting_workflow(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    monkeypatch.setenv("VOPS_RUNNER_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.setenv("VOPS_RUNNER_WORKSPACE_DIRECTORY", ".voc")
    workflows = tmp_path / ".voc" / "workflows"
    workflows.mkdir(parents=True)
    (workflows / "wait.py").write_text(
        "from vectorops.runner.api.mailbox import request_input\n"
        "from vectorops.runner.runner.context import WorkflowExecutionContext\n"
        "async def workflow(ctx: WorkflowExecutionContext):\n"
        '    return await request_input("user.message", "Hello")\n'
    )
    return "wait:workflow"


@pytest.mark.asyncio
async def test_default_origins_allow_multiple_ephemeral_desktops(
    tmp_path: Path,
) -> None:
    token = secrets.token_urlsafe(32)
    (tmp_path / "index.html").write_text("ready")
    with AssetServer(tmp_path) as first, AssetServer(tmp_path) as second:
        async with RunnerService(tmp_path) as service:
            async with websocket_server(service, token) as listener:
                url = f"ws://127.0.0.1:{next(iter(listener.sockets)).getsockname()[1]}"
                assert first.origin != second.origin
                async with (
                    connect(url, origin=Origin(first.origin)) as one,
                    connect(url, origin=Origin(second.origin)) as two,
                ):
                    await authenticate(one, token)
                    await authenticate(two, token)
                for origin in [
                    None,
                    "null",
                    "http://evil.example",
                    "http://127.0.0.1.evil:1234",
                    "http://127.0.0.1:1234/",
                    "http://127.0.0.1:1234.evil",
                    "http://localhost:1234",
                ]:
                    with pytest.raises(InvalidStatus):
                        async with connect(
                            url, origin=Origin(origin) if origin is not None else None
                        ):
                            pass
                async with connect(url, origin=Origin(first.origin)) as socket:
                    await socket.send(
                        json.dumps(
                            {
                                "kind": "authenticate",
                                "version": 2,
                                "token": secrets.token_urlsafe(32),
                            }
                        )
                    )
                    with pytest.raises(ConnectionClosed):
                        await socket.recv()


@pytest.mark.asyncio
async def test_owned_worker_cancels_pending_workflow(
    tmp_path: Path, waiting_workflow: str
) -> None:
    token = secrets.token_urlsafe(32)
    worker = Worker(tmp_path, token, ORIGIN)
    endpoint = await asyncio.to_thread(worker.start)
    try:
        async with connect(endpoint, origin=ORIGIN) as socket:
            await authenticate(socket, token)
            accepted = await request(
                socket,
                "executions.start",
                {
                    "reference": waiting_workflow,
                    "idempotency_key": "owned-start",
                },
            )
            selected = {"execution_id": accepted["execution_id"]}
            async with asyncio.timeout(5):
                while not (await request(socket, "executions.summary", selected))[
                    "pending_inputs"
                ]:
                    await asyncio.sleep(0.02)
    finally:
        await asyncio.to_thread(worker.close)
    async with RunnerService(tmp_path) as service:
        summary = await service.dispatch("executions.summary", selected)
        assert isinstance(summary, dict)
        assert summary["status"] == "cancelled"
        assert summary["active"] is False


async def authenticate(socket: ClientConnection, token: str) -> None:
    await socket.send(
        json.dumps({"kind": "authenticate", "version": 2, "token": token})
    )
    packet = json.loads(await socket.recv())
    assert packet["kind"] == "authenticated"


async def request(
    socket: ClientConnection,
    method: str,
    params: Optional[dict[str, JsonValue]] = None,
) -> dict[str, JsonValue]:
    await socket.send(
        protocol.Request(
            id="test", method=method, params=params or {}
        ).model_dump_json()
    )
    async with asyncio.timeout(5):
        while True:
            packet = json.loads(await socket.recv())
            if packet["kind"] != "event":
                assert packet["kind"] == "response", packet
                result = protocol.Response.model_validate(packet).result
                assert isinstance(result, dict)
                return result


@pytest.mark.asyncio
async def test_auth_origins_and_protocol(tmp_path: Path) -> None:
    token = secrets.token_urlsafe(32)
    async with RunnerService(tmp_path) as service:
        async with websocket_server(service, token, [ORIGIN]) as listener:
            url = f"ws://127.0.0.1:{next(iter(listener.sockets)).getsockname()[1]}"
            for origin in [
                None,
                "http://evil.example",
                "null",
                "http://127.0.0.1:1234",
            ]:
                with pytest.raises(InvalidStatus):
                    async with connect(
                        url, origin=Origin(origin) if origin is not None else None
                    ):
                        pass
            async with connect(url, origin=ORIGIN) as socket:
                await socket.send(
                    json.dumps(
                        {
                            "kind": "authenticate",
                            "version": 2,
                            "token": secrets.token_urlsafe(32),
                        }
                    )
                )
                with pytest.raises(ConnectionClosed):
                    await socket.recv()
            async with connect(url, origin=ORIGIN) as socket:
                await authenticate(socket, token)
                info = await request(socket, "runner.info")
                assert info["event_replay"] is False
                await socket.send(
                    json.dumps(
                        {"kind": "request", "id": "invalid", "method": "unknown"}
                    )
                )
                assert json.loads(await socket.recv())["code"] == "unsupported_method"
            async with connect(url, origin=ORIGIN) as socket:
                await socket.send(b"binary")
                with pytest.raises(ConnectionClosed):
                    await socket.recv()


@pytest.mark.asyncio
async def test_disconnect_preserves_workflow_and_idempotency(
    tmp_path: Path, waiting_workflow: str
) -> None:
    token = secrets.token_urlsafe(32)
    async with RunnerService(tmp_path) as service:
        async with websocket_server(service, token, [ORIGIN]) as listener:
            url = f"ws://127.0.0.1:{next(iter(listener.sockets)).getsockname()[1]}"
            params: dict[str, JsonValue] = {
                "reference": waiting_workflow,
                "idempotency_key": "start-test",
            }
            async with connect(url, origin=ORIGIN) as socket:
                await authenticate(socket, token)
                await request(socket, "events.subscribe")
                accepted = await request(socket, "executions.start", params)
            async with connect(url, origin=ORIGIN) as socket:
                await authenticate(socket, token)
                retry = await request(socket, "executions.start", params)
                assert retry == accepted
                selected = {"execution_id": accepted["execution_id"]}
                async with asyncio.timeout(5):
                    while (await request(socket, "executions.summary", selected))[
                        "status"
                    ] == "starting":
                        await asyncio.sleep(0.02)
                async with asyncio.timeout(5):
                    while True:
                        pending = await request(socket, "mailbox.list", selected)
                        requests = pending["requests"]
                        assert isinstance(requests, list)
                        if requests:
                            break
                        await asyncio.sleep(0.02)
                first_request = requests[0]
                assert isinstance(first_request, dict)
                await request(
                    socket,
                    "mailbox.respond",
                    {
                        **selected,
                        "request_id": first_request["request_id"],
                        "response": "Done",
                        "idempotency_key": "reply-test",
                    },
                )
                async with asyncio.timeout(5):
                    while (await request(socket, "executions.summary", selected))[
                        "active"
                    ]:
                        await asyncio.sleep(0.02)
                assert (await request(socket, "executions.summary", selected))[
                    "status"
                ] == "completed"
