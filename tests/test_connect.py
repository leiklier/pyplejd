"""Regression tests for the connect path (review round 1: C1 phantom bleak API
and P2 single-flight connect)."""

from types import SimpleNamespace

import asyncio

from pyplejd import ble as ble_mod
from pyplejd.ble import PlejdMesh, MeshDevice

KEY = "00112233445566778899aabbccddeeff"
GATEWAY = "112233445566"


class SpecFakeClient:
    """A deliberately spec'd fake exposing ONLY the bleak 3.x client methods
    pyplejd actually uses.

    Unlike MagicMock, accessing an unknown attribute (e.g. the removed
    ``set_disconnected_callback``) raises AttributeError - which is exactly the
    regression guard for finding C1.
    """

    def __init__(self):
        self.is_connected = True
        self.started = []

    async def start_notify(self, char, cb):
        self.started.append(char)

    async def write_gatt_char(self, char, data, response=True):
        pass

    async def disconnect(self):
        self.is_connected = False


class FakeManager:
    def __init__(self):
        self.connected_calls = []

    def connect_callback(self, connected):
        self.connected_calls.append(connected)


def _mesh_with_node():
    mesh = PlejdMesh(FakeManager())
    mesh.set_key(KEY)
    node = MeshDevice()
    node.connectable = True
    node.BLEaddress = GATEWAY
    node.bleDevice = SimpleNamespace(name="gw")
    node.see(-50, node.bleDevice, now=1000.0)
    mesh._mesh_devices = {GATEWAY: node}
    return mesh


async def test_connect_uses_only_available_bleak_api(monkeypatch):
    # C1: the connect path must not call the removed
    # BleakClient.set_disconnected_callback. The spec'd fake would raise
    # AttributeError if it were called.
    mesh = _mesh_with_node()
    fake = SpecFakeClient()
    assert not hasattr(fake, "set_disconnected_callback")

    captured = {}

    async def fake_establish(cls, device, name, disconnected_callback=None, **kwargs):
        captured["cb"] = disconnected_callback
        return fake

    monkeypatch.setattr(ble_mod, "establish_connection", fake_establish)

    async def fake_auth(client):
        return True

    monkeypatch.setattr(mesh, "_authenticate", fake_auth)

    ok = await mesh.connect()
    assert ok is True
    assert mesh.connected is True
    # The disconnect callback is supplied at connection time, not via the
    # removed setter.
    assert callable(captured["cb"])


async def test_connect_is_single_flight(monkeypatch):
    # P2: concurrent connect attempts must collapse into a single _connect().
    mesh = PlejdMesh(FakeManager())
    calls = 0

    async def slow_connect():
        nonlocal calls
        calls += 1
        await asyncio.sleep(0.05)
        mesh._client = SpecFakeClient()
        return True

    monkeypatch.setattr(mesh, "_connect", slow_connect)

    results = await asyncio.gather(mesh.connect(), mesh.connect(), mesh.connect())
    assert results == [True, True, True]
    assert calls == 1
