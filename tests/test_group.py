"""Tests for the experimental group (room) dim command construction (patch 6)."""

from pyplejd import PlejdManager


class CaptureMesh:
    def __init__(self):
        self.writes = []

    async def write(self, *payloads):
        self.writes.extend(payloads)


def make_manager():
    mgr = PlejdManager("user", "pass", "site")
    mgr.mesh = CaptureMesh()
    return mgr


async def test_dim_group_sets_level():
    mgr = make_manager()
    await mgr.dim_group(5, 128)
    # address 05, version 01, cmd_type 10, command 0098, payload 01 80 80
    assert mgr.mesh.writes == ["0501100098018080"]


async def test_dim_group_none_turns_on():
    mgr = make_manager()
    await mgr.dim_group(5)
    # command 0097 (group output state), payload 01 (on)
    assert mgr.mesh.writes == ["050110009701"]


async def test_dim_group_zero_turns_off():
    mgr = make_manager()
    await mgr.dim_group(5, 0)
    # command 0097 (group output state), payload 00 (off)
    assert mgr.mesh.writes == ["050110009700"]
