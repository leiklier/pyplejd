"""Tests for software-transition ramp generation, cancellation and error
containment (patch 5 + review round 1 C2/C3)."""

import logging

import pytest

from pyplejd.errors import PlejdWriteError
from pyplejd.interface.plejd_light import ramp_steps, PlejdLight, RAMP_INTERVAL


def test_ramp_finishes_exactly_on_target():
    steps = ramp_steps(0, 255, transition=1.0)
    assert steps[-1] == 255


def test_ramp_is_monotonic_up():
    steps = ramp_steps(10, 200, transition=2.0)
    assert steps == sorted(steps)
    assert steps[-1] == 200


def test_ramp_is_monotonic_down():
    steps = ramp_steps(200, 10, transition=2.0)
    assert steps == sorted(steps, reverse=True)
    assert steps[-1] == 10


def test_ramp_step_count_matches_duration():
    # ~150 ms per step -> a 1.5 s transition is about 10 steps.
    steps = ramp_steps(0, 100, transition=1.5)
    expected = round(1.5 / RAMP_INTERVAL)
    assert 1 <= len(steps) <= expected + 1
    assert steps[-1] == 100


def test_ramp_no_redundant_duplicates():
    steps = ramp_steps(50, 55, transition=5.0)
    assert all(a != b for a, b in zip(steps, steps[1:]))
    assert steps[-1] == 55


def test_ramp_equal_start_target_still_writes_target():
    steps = ramp_steps(100, 100, transition=1.0)
    assert steps == [100]


def test_ramp_tiny_transition_is_single_step():
    steps = ramp_steps(0, 128, transition=0.01)
    assert steps == [128]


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
