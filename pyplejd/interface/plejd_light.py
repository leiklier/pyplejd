import asyncio
import contextlib
import logging
import time

from .plejd_device import PlejdOutput, PlejdTraits, PlejdDeviceType
from ..ble import LastData, MiniPkg, LightLevel
from ..ble.debug import rec_log
from ..errors import PlejdWriteError

_LOGGER = logging.getLogger(__name__)

# Interval between individual dim writes when performing a software transition.
# Plejd allows roughly 5-20 writes/s, so ~150 ms keeps well within budget.
RAMP_INTERVAL = 0.15

# How long after a write the level written is known better than the level reported: a lamp
# reports about a second after the last write to it, and not at all while more keep coming.
REPORT_LAG = 2.0


def ramp_level(start, target, duration, elapsed):
    """The dim level a linear fade should be at after ``elapsed`` seconds.

    Pure function used by the deadline-paced ramp: the level derives from
    wall-clock progress toward ``duration``, not from a precomputed step
    list, so slow writes (e.g. a BLE proxy adding ~100 ms per write) skip
    intermediate levels instead of stretching the fade — the ramp always
    lands on ``target`` at ~``duration`` seconds.
    """
    start = int(start)
    target = int(target)
    if duration <= 0 or elapsed >= duration:
        return target
    frac = max(0.0, elapsed / duration)
    return round(start + (target - start) * frac)


class PlejdLight(PlejdOutput):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        self.outputType = PlejdDeviceType.LIGHT
        self.dimmable = PlejdTraits.DIM in self.capabilities

        self.colortemp = None
        if PlejdTraits.TEMP in self.capabilities and (
            ct := self.settings.colorTemperature
        ):
            self.colortemp = [ct.minTemperature, ct.maxTemperature]

        # Currently running software-transition task, if any.
        self._ramp_task: asyncio.Task | None = None

    # The level last written to the lamp, and when.
    _written: tuple[int, float] | None = None

    async def parse_lightlevel(self, level: LightLevel):
        state = self._state
        state.update(
            {
                "state": level.state,
                "dim": level.dim / 256,
            }
        )
        for listener in self._listeners:
            listener(self._state)

    async def parse_lastdata(self, data: LastData):
        state = self._state
        match data.command:
            case LastData.CMD_GROUP_OUTPUT_STATE:
                state["state"] = bool(data.payload[0])
            case (
                LastData.CMD_GROUP_OUTPUT_STATE_AND_LEVEL
                | LastData.CMD_OUTPUT_STATE_AND_LEVEL
            ):
                state["state"] = bool(data.payload[0])
                if state["state"]:
                    if len(data.payload) > 2:
                        state["dim"] = data.payload[2]
                    else:
                        rec_log(f"Short payload for command 0x{data.command:04x}: {data.hex}", self.address)
            case LastData.CMD_OUTPUT_SET:
                for p in data.minipkgs:
                    if p.type == MiniPkg.TPE_WHITEBALANCE:
                        state["colortemp"] = int.from_bytes(p.payload, byteorder="big")

                rec_log(f"MiniPkg:", self.address)
                rec_log(f"{list(data.minipkgs)}", self.address)
            case _:
                if data.address in [self.address, self.rxAddress]:
                    rec_log(f"Unknown command received: {data.command}", self.address)
                    rec_log(f"    {data.hex}", self.address)
                return

        for listener in self._listeners:
            listener(self._state)

    def _current_level(self) -> int:
        """Best known current brightness (0 when the light is off).

        A fade that replaces another, or follows a write closely, starts here: from the
        level last reported the lamp would jump back to where it was before.
        """
        if self._written is not None:
            level, at = self._written
            if time.monotonic() - at < REPORT_LAG:
                return level
        if not self._state.get("state"):
            return 0
        return int(self._state.get("dim") or 0)

    def _wrote(self, level: int):
        self._written = (int(level), time.monotonic())

    def _dim_command(self, dim: int) -> LastData:
        dim = int(dim)
        return LastData(
            address=self.address,
            command=LastData.CMD_GROUP_OUTPUT_STATE_AND_LEVEL,
            payload=[0x1, dim, dim],
        )

    def _on_command(self) -> LastData:
        return LastData(
            address=self.address,
            command=LastData.CMD_GROUP_OUTPUT_STATE,
            payload=[0x1],
        )

    def _off_command(self) -> LastData:
        return LastData(
            address=self.address,
            command=LastData.CMD_GROUP_OUTPUT_STATE,
            payload=[0x0],
        )

    def _colortemp_command(self, colortemp: float) -> LastData:
        colortemp = int(1e6 / colortemp)
        return LastData(
            address=self.address,
            command=LastData.CMD_OUTPUT_SET,
            payload=[
                MiniPkg(type=MiniPkg.TPE_SOURCE, payload=[MiniPkg.SRC_MANUAL]),
                MiniPkg(
                    type=MiniPkg.TPE_WHITEBALANCE,
                    payload=colortemp.to_bytes(2, byteorder="big"),
                ),
            ],
        )

    async def _cancel_ramp(self):
        """Cancel any in-flight software transition (latest command wins).

        Awaits the cancelled task so a new ramp cannot briefly overlap writes
        with the old one.
        """
        task = self._ramp_task
        self._ramp_task = None
        if task is not None and not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task

    async def _run_ramp(self, start, target, duration, t0, final_off=False):
        """Deadline-paced fade: write the level the fade should be at *now*.

        Each tick sleeps RAMP_INTERVAL, derives the level from elapsed time
        (ramp_level), and writes only when it changed — slow writes skip
        levels rather than stretching the fade, so the ramp lands on
        ``target`` at ~``duration`` seconds regardless of per-write latency.
        A step lets every waiting command go first (PlejdMesh.write_fade), and
        takes its level when its turn comes.
        Never lets an exception escape the task: a write failure mid-fade is
        logged once (with device context) and stops the ramp, and cancellation
        propagates so the awaiting canceller can settle.
        """
        written = None
        sent = None

        def elapsed():
            return time.monotonic() - t0

        def level_now():
            return ramp_level(start, target, duration, elapsed())

        def step():
            nonlocal sent
            sent = level_now()
            # Now, not once it is written: a command that cancels the fade meanwhile
            # cannot recall this step.
            self._wrote(sent)
            return self._dim_command(sent).hex

        try:
            while True:
                await asyncio.sleep(RAMP_INTERVAL)
                if level_now() != written:
                    await self._mesh.write_fade(step)
                    written = sent
                # Both: rounding reaches the target before the deadline, and a step
                # that went out just before the deadline is not the target yet.
                if written == int(target) and elapsed() >= duration:
                    break
            if final_off:
                await self._mesh.write_fade(lambda: self._off_command().hex)
        except asyncio.CancelledError:
            raise
        except PlejdWriteError as err:
            _LOGGER.warning(
                "Transition aborted for Plejd device %s: %s", self.address, err
            )

    async def turn_on(self, dim=None, colortemp=None, transition=None):
        if not self._mesh:
            return

        # A new command always supersedes a running transition.
        await self._cancel_ramp()

        # Software transition: only meaningful when ramping brightness to a
        # known target. Fall through to the immediate path otherwise.
        if transition and dim is not None:
            start = self._current_level()
            target = int(dim)
            duration = float(transition)
            t0 = time.monotonic()
            # The colour temperature and the first brightness step are written
            # synchronously so an immediate failure raises to the caller (and
            # is surfaced by Home Assistant); remaining steps run in the task.
            if colortemp is not None:
                await self._mesh.write(self._colortemp_command(colortemp).hex)
            first = ramp_level(start, target, duration, RAMP_INTERVAL)
            if first == start and target != start:
                first += 1 if target > start else -1
            await self._mesh.write(self._dim_command(first).hex)
            self._wrote(first)
            self._ramp_task = asyncio.ensure_future(
                self._run_ramp(start, target, duration, t0)
            )
            return

        commands: list[LastData] = []
        if dim is not None:
            commands.append(self._dim_command(dim))
        else:
            commands.append(self._on_command())
        if colortemp is not None:
            commands.append(self._colortemp_command(colortemp))

        await self._mesh.write(*(c.hex for c in commands))
        if dim is not None:
            self._wrote(dim)
        else:
            self._written = None  # at whatever level it remembers: it will report it

    async def turn_off(self, transition=None):
        if not self._mesh:
            return

        await self._cancel_ramp()

        # Fade to off when a transition is requested and the light is currently
        # on, then send an explicit off command as the final step.
        if transition and self._current_level() > 0:
            start = self._current_level()
            duration = float(transition)
            t0 = time.monotonic()
            first = ramp_level(start, 0, duration, RAMP_INTERVAL)
            if first == start:
                first -= 1
            await self._mesh.write(self._dim_command(first).hex)
            self._wrote(first)
            self._ramp_task = asyncio.ensure_future(
                self._run_ramp(start, 0, duration, t0, final_off=True)
            )
            return

        await self._mesh.write(self._off_command().hex)
        self._wrote(0)
