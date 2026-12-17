"""Tests for whose turn it is on the link, and what its writes cost."""

import asyncio

import pytest
from bleak import BleakError

from pyplejd.ble import MeshDevice, PlejdMesh
from pyplejd.ble.crypto import encrypt_decrypt
from pyplejd.ble.link import Link, Priority, Timing
from pyplejd.errors import PlejdWriteError

KEY = "00112233445566778899aabbccddeeff"
GATEWAY = "112233445566"


async def settle():
    for _ in range(5):
        await asyncio.sleep(0)


async def take(link, order, name, priority=Priority.COMMAND):
    async with link.turn(priority):
        order.append(name)
        await asyncio.sleep(0)


async def test_commands_go_before_fades_and_each_in_turn():
    link, order = Link(), []
    async with link.turn():
        waiting = []
        for name, priority in [
            ("fade 1", Priority.FADE),
            ("fade 2", Priority.FADE),
            ("command 1", Priority.COMMAND),
            ("command 2", Priority.COMMAND),
        ]:
            waiting.append(asyncio.create_task(take(link, order, name, priority)))
            await settle()
        assert order == []
    await asyncio.gather(*waiting)
    assert order == ["command 1", "command 2", "fade 1", "fade 2"]


async def test_fades_keep_a_share_however_many_commands_come():
    link, order = Link(), []
    async with link.turn():
        waiting = [
            asyncio.create_task(take(link, order, name, priority))
            for name, priority in [("F", Priority.FADE)] * 2
            + [("c", Priority.COMMAND)] * 12
        ]
        await settle()
    await asyncio.gather(*waiting)
    assert "".join(order) == "ccccFccccFcccc"


async def test_one_at_a_time():
    link, inside, most = Link(), 0, 0

    async def use(priority):
        nonlocal inside, most
        async with link.turn(priority):
            inside += 1
            most = max(most, inside)
            await asyncio.sleep(0)
            inside -= 1

    await asyncio.gather(*(use(Priority(i % 2)) for i in range(20)))
    assert most == 1


async def test_one_that_gives_up_waiting_is_passed_over():
    link, order = Link(), []
    async with link.turn():
        gone = asyncio.create_task(take(link, order, "gone"))
        stays = asyncio.create_task(take(link, order, "stays"))
        await settle()
        gone.cancel()
        await settle()
    await asyncio.wait_for(stays, 1)
    assert order == ["stays"]


async def test_one_cancelled_as_its_turn_comes_hands_it_on():
    link, order = Link(), []
    async with link.turn():
        gone = asyncio.create_task(take(link, order, "gone"))
        stays = asyncio.create_task(take(link, order, "stays"))
        await settle()
    # The turn is `gone`'s now, and it has not run since.
    gone.cancel()
    await asyncio.wait_for(stays, 1)
    assert order == ["stays"]
    # And the link is free again.
    await asyncio.wait_for(take(link, order, "after"), 1)


async def test_the_link_is_freed_when_a_write_fails():
    link = Link()
    with pytest.raises(BleakError):
        async with link.turn():
            raise BleakError("lost")
    await asyncio.wait_for(take(link, [], "next"), 1)


def test_timing_summary():
    timing = Timing()
    assert timing.summary() == {"writes": 0}
    for ms in range(1, 101):
        timing.add(ms / 1000)
    assert timing.summary() == {
        "writes": 100,
        "median_ms": 50,
        "p90_ms": 90,
        "max_ms": 100,
    }


class SlowClient:
    """A gateway that takes `cost` seconds over every write."""

    def __init__(self, cost=0.02, fail=0):
        self.is_connected = True
        self.cost = cost
        self.fail = fail
        self.writes = []

    async def write_gatt_char(self, char, payload, response=True):
        await asyncio.sleep(self.cost)
        if self.fail > 0:
            self.fail -= 1
            raise BleakError("simulated write failure")
        self.writes.append(encrypt_decrypt(KEY, GATEWAY, payload).hex())


class FakeManager:
    def connect_callback(self, connected):
        pass


def make_mesh(client):
    mesh = PlejdMesh(FakeManager())
    mesh.set_key(KEY)
    mesh._gateway_node = MeshDevice()
    mesh._gateway_node.BLEaddress = GATEWAY
    mesh._client = client
    return mesh


async def test_a_command_waits_for_one_write_not_for_every_fade():
    client = SlowClient()
    mesh = make_mesh(client)
    fades = [
        asyncio.create_task(mesh.write_fade(lambda i=i: f"{i:02x}0110009701"))
        for i in range(1, 7)
    ]
    await asyncio.sleep(client.cost / 2)  # the first is on its way
    await mesh.write("ff0110009701")
    assert [w[:2] for w in client.writes] == ["01", "ff"]
    await asyncio.gather(*fades)
    assert [w[:2] for w in client.writes[2:]] == ["02", "03", "04", "05", "06"]


async def test_a_fade_step_is_asked_for_again_when_it_is_retried():
    client = SlowClient(fail=1)
    mesh = make_mesh(client)
    levels = iter(["010110009801" + "1010", "010110009801" + "2020"])
    await mesh.write_fade(lambda: next(levels))
    assert client.writes == ["0101100098012020"]


async def test_a_wait_that_ends_with_the_link_gone_fails():
    client = SlowClient()
    mesh = make_mesh(client)

    async def no_luck():
        return False

    mesh.connect = no_luck
    async with mesh._link.turn():
        write = asyncio.create_task(mesh.write("010110009701"))
        await settle()
        client.is_connected = False
    with pytest.raises(PlejdWriteError):
        await write
    assert client.writes == []


async def test_writes_are_timed():
    mesh = make_mesh(SlowClient(cost=0.02))
    await mesh.write("010110009701")
    await mesh.write_fade(lambda: "010110009701")
    timings = mesh.timings
    assert timings["ping"] == {"writes": 0}
    assert timings["write"]["writes"] == 2
    assert 18 <= timings["write"]["median_ms"] <= 60
