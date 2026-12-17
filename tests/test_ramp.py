"""Tests for the deadline-paced software transition, cancellation and error
containment (patch 5 + review round 1 C2/C3 + fork.3 deadline pacing)."""

import logging

import pytest

from pyplejd.errors import PlejdWriteError
from pyplejd.interface.plejd_light import ramp_level, PlejdLight, RAMP_INTERVAL


def test_ramp_level_endpoints():
    assert ramp_level(0, 255, 1.0, 0.0) == 0
    assert ramp_level(0, 255, 1.0, 1.0) == 255
    assert ramp_level(0, 255, 1.0, 5.0) == 255  # past the deadline -> target


def test_ramp_level_is_monotonic_up():
    levels = [ramp_level(10, 200, 2.0, t / 10) for t in range(0, 21)]
    assert levels == sorted(levels)
    assert levels[-1] == 200


def test_ramp_level_is_monotonic_down():
    levels = [ramp_level(200, 10, 2.0, t / 10) for t in range(0, 21)]
    assert levels == sorted(levels, reverse=True)
    assert levels[-1] == 10


def test_ramp_level_skips_when_behind():
    # A slow writer sampling sparsely still lands on schedule: whatever the
    # elapsed time, the level is where the fade SHOULD be.
    assert ramp_level(0, 100, 10.0, 5.0) == 50
    assert ramp_level(0, 100, 10.0, 9.7) == 97


def test_ramp_level_equal_start_target():
    assert ramp_level(100, 100, 1.0, 0.5) == 100


def test_ramp_level_zero_duration_is_target():
    assert ramp_level(0, 128, 0.0, 0.0) == 128


class _FakeMesh:
    def __init__(self, fail_at=None):
        # fail_at: raise PlejdWriteError once the Nth payload (1-indexed) is
        # reached.
        self.writes = []
        self.fail_at = fail_at

    async def write(self, *payloads):
        for p in payloads:
            self.writes.append(p)
            if self.fail_at is not None and len(self.writes) >= self.fail_at:
                raise PlejdWriteError("simulated write failure")

    async def write_fade(self, step):
        await self.write(step())


def _make_light(fail_at=None, state=True, dim=0):
    light = PlejdLight.__new__(PlejdLight)
    light._mesh = _FakeMesh(fail_at=fail_at)
    light._state = {"state": state, "dim": dim}
    light._ramp_task = None
    light.address = 1
    return light


@pytest.mark.asyncio
async def test_ramp_task_runs_and_reaches_target():
    light = _make_light()
    await light.turn_on(dim=255, transition=0.5)
    assert light._ramp_task is not None
    await light._ramp_task
    # Final write is the target dim command (0xff appears in the payload).
    assert "ff" in light._mesh.writes[-1]


@pytest.mark.asyncio
async def test_first_step_written_synchronously_and_failure_raises():
    # C2: an immediate failure on the first step must raise to the caller.
    light = _make_light(fail_at=1)
    with pytest.raises(PlejdWriteError):
        await light.turn_on(dim=255, transition=0.5)
    # No detached task is left behind.
    assert light._ramp_task is None


@pytest.mark.asyncio
async def test_mid_ramp_failure_is_contained(caplog):
    # C2: a failure during the async part of the ramp is logged once and does
    # not escape the task (no "exception was never retrieved").
    caplog.set_level(logging.WARNING)
    light = _make_light(fail_at=2)  # first (sync) step ok, next step fails
    await light.turn_on(dim=255, transition=0.5)
    task = light._ramp_task
    assert task is not None
    await task  # must not raise
    assert task.done()
    assert task.exception() is None
    assert any("Transition aborted" in r.getMessage() for r in caplog.records)


@pytest.mark.asyncio
async def test_latest_command_cancels_previous_ramp():
    light = _make_light()
    await light.turn_on(dim=255, transition=5.0)
    first = light._ramp_task
    # New command supersedes and awaits cancellation of the running transition.
    await light.turn_on(dim=100, transition=5.0)
    assert first.cancelled()
    assert light._ramp_task is not first
    await light._cancel_ramp()


@pytest.mark.asyncio
async def test_turn_off_cancels_ramp():
    light = _make_light()
    await light.turn_on(dim=255, transition=5.0)
    task = light._ramp_task
    await light.turn_off()
    assert task.cancelled()
    assert light._ramp_task is None


@pytest.mark.asyncio
async def test_turn_off_with_transition_fades_then_off():
    light = _make_light(state=True, dim=255)
    await light.turn_off(transition=0.5)
    task = light._ramp_task
    assert task is not None
    await task
    # Final write is the explicit off command (group output state, payload 00).
    assert light._mesh.writes[-1] == "010110009700"


@pytest.mark.asyncio
async def test_turn_off_without_transition_is_immediate():
    light = _make_light(state=True, dim=255)
    await light.turn_off()
    assert light._ramp_task is None
    assert light._mesh.writes == ["010110009700"]


@pytest.mark.asyncio
async def test_slow_writes_do_not_stretch_the_fade():
    """fork.3 regression: with ~100 ms per write through a BLE proxy, the old
    fixed-step ramp stretched a fade to ~1.8x its duration. Deadline pacing
    must land on target at ~duration and emit fewer writes instead."""
    import asyncio, time

    class SlowMesh(_FakeMesh):
        async def write(self, *payloads):
            await asyncio.sleep(0.1)  # simulated proxy write latency
            await super().write(*payloads)

    light = _make_light(dim=0)
    light._mesh = SlowMesh()
    t0 = time.monotonic()
    await light.turn_on(200, None, transition=1.0)
    await light._ramp_task
    took = time.monotonic() - t0
    # Lands close to the requested duration, not stretched ~1.8x.
    assert took < 1.5, f"fade took {took:.2f}s for a 1.0s transition"
    # The last dim write is exactly the target.
    dim_writes = [w for w in light._mesh.writes]
    assert dim_writes[-1].endswith("c8c8")  # 200 = 0xc8 duplicated
    # Far fewer writes than the naive 1.0/0.15 = 7 steps + latency stacking:
    assert len(dim_writes) <= 8


async def test_a_fade_to_off_does_not_switch_off_before_its_time():
    """Rounding puts a slow fade on its last level well before the deadline."""
    import time

    light = _make_light(state=True, dim=1)
    t0 = time.monotonic()
    await light.turn_off(transition=0.8)
    await light._ramp_task
    assert light._mesh.writes[-1] == "010110009700"
    assert time.monotonic() - t0 >= 0.8


async def test_a_step_that_waited_writes_where_the_fade_is_by_then():
    import asyncio

    class BusyMesh(_FakeMesh):
        """Commands keep the link for half a second before the first step's turn."""

        waited = False

        async def write_fade(self, step):
            if not self.waited:
                self.waited = True
                await asyncio.sleep(0.5)
            await super().write_fade(step)

    light = _make_light(dim=0)
    light._mesh = BusyMesh()
    await light.turn_on(200, None, transition=1.0)
    await light._ramp_task
    levels = [int(w[-2:], 16) for w in light._mesh.writes]
    # Asked for at 0.15 s (level 30), sent at 0.65 s (level 130).
    assert levels[1] > 120
    assert levels[-1] == 200


def _levels(light):
    return [int(w[-2:], 16) for w in light._mesh.writes]


async def test_a_fade_that_replaces_another_goes_on_from_where_the_lamp_is():
    """The lamp has reported nothing since before the first fade: it is not back there."""
    import asyncio

    light = _make_light(state=False)
    await light.turn_on(dim=200, transition=1.0)
    await asyncio.sleep(0.7)
    reached = _levels(light)[-1]
    assert reached > 80
    await light.turn_on(dim=250, transition=0.5)
    await light._ramp_task
    assert _levels(light) == sorted(_levels(light))
    assert _levels(light)[-1] == 250


async def test_a_lamp_just_lit_fades_off_from_there():
    light = _make_light(state=False)
    await light.turn_on(dim=100)
    await light.turn_off(transition=0.5)
    await light._ramp_task
    levels = _levels(light)[:-1]
    assert levels[0] == 100
    assert 50 < levels[1] < 100


async def test_a_lamp_that_has_reported_since_is_where_it_says(monkeypatch):
    from pyplejd.interface import plejd_light

    light = _make_light(state=False)
    await light.turn_on(dim=100)
    assert light._current_level() == 100
    light._state.update(state=True, dim=40)  # turned down at the wall
    assert light._current_level() == 100
    monkeypatch.setattr(plejd_light, "REPORT_LAG", 0.0)
    assert light._current_level() == 40
