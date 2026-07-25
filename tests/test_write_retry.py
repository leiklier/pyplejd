"""Tests for connected-liveness and the write reconnect-retry (patches 1 & 2)."""

import pytest
from bleak import BleakError

from pyplejd.ble import PlejdMesh, MeshDevice
from pyplejd.errors import PlejdWriteError

KEY = "00112233445566778899aabbccddeeff"  # 16-byte AES key as hex
GATEWAY = "112233445566"
# LastData(address=1, command=0x0097, payload=[1]) -> group ON command.
PAYLOAD = "010110009701"


class FakeClient:
    def __init__(self, connected=True, fail=0):
        self.is_connected = connected
        self._fail = fail
        self.writes = []

    async def write_gatt_char(self, char, payload, response=True):
        if self._fail > 0:
            self._fail -= 1
            raise BleakError("simulated write failure")
        self.writes.append(payload)


class FakeManager:
    def connect_callback(self, connected):
        pass


def make_mesh(client):
    mesh = PlejdMesh(FakeManager())
    mesh.set_key(KEY)
    gw = MeshDevice()
    gw.BLEaddress = GATEWAY
    mesh._gateway_node = gw
    mesh._client = client
    return mesh


def test_connected_requires_live_link():
    mesh = make_mesh(FakeClient(connected=False))
    assert mesh.connected is False
    mesh._client = FakeClient(connected=True)
    assert mesh.connected is True
    mesh._client = None
    assert mesh.connected is False


async def test_write_once_raises_when_disconnected():
    mesh = make_mesh(FakeClient(connected=False))
    with pytest.raises(PlejdWriteError):
        await mesh._write_once([PAYLOAD])


async def test_write_succeeds_without_retry():
    client = FakeClient(connected=True)
    mesh = make_mesh(client)
    await mesh.write(PAYLOAD)
    assert len(client.writes) == 1


async def test_write_retries_after_transient_failure():
    bad = FakeClient(connected=True, fail=1)
    good = FakeClient(connected=True)
    mesh = make_mesh(bad)

    async def fake_connect():
        mesh._client = good
        return True

    mesh.connect = fake_connect
    await mesh.write(PAYLOAD)
    # First (failing) attempt wrote nothing; retry after reconnect succeeded.
    assert bad.writes == []
    assert len(good.writes) == 1


async def test_write_reconnects_when_initially_disconnected():
    good = FakeClient(connected=True)
    mesh = make_mesh(FakeClient(connected=False))

    async def fake_connect():
        mesh._client = good
        return True

    mesh.connect = fake_connect
    await mesh.write(PAYLOAD)
    assert len(good.writes) == 1


async def test_write_raises_after_retry_also_fails():
    bad = FakeClient(connected=True, fail=2)
    mesh = make_mesh(bad)

    async def fake_connect():
        return True  # client stays broken

    mesh.connect = fake_connect
    with pytest.raises(PlejdWriteError):
        await mesh.write(PAYLOAD)
