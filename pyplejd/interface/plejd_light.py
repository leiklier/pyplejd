import asyncio
import contextlib
import logging

from .plejd_device import PlejdOutput, PlejdTraits, PlejdDeviceType
from ..ble import LastData, MiniPkg, LightLevel
from ..ble.debug import rec_log
from ..errors import PlejdWriteError

_LOGGER = logging.getLogger(__name__)

# Interval between individual dim writes when performing a software transition.
# Plejd allows roughly 5-20 writes/s, so ~150 ms keeps well within budget.
RAMP_INTERVAL = 0.15


def ramp_steps(start, target, transition, interval=RAMP_INTERVAL):
    """Generate the sequence of dim levels for a software transition.

    Pure function: returns the intermediate brightness levels (0-255) to write,
    stepping linearly from `start` to `target` over `transition` seconds at
    roughly `interval`-second spacing. The returned list always finishes
    exactly on `target` and never contains a redundant leading duplicate of the
    starting level. Consecutive duplicate levels are collapsed so a slow ramp
    over a small range does not emit dozens of identical writes.
    """
    start = int(start)
    target = int(target)
    n = max(1, round(transition / interval))
    steps = []
    prev = start
    for i in range(1, n + 1):
        level = round(start + (target - start) * i / n)
        if level != prev:
            steps.append(level)
            prev = level
    # Always finish exactly on target (also covers start == target, where the
    # loop produces no movement).
    if not steps or steps[-1] != target:
        steps.append(target)
    return steps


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
        """Best known current brightness (0 when the light is off)."""
        if not self._state.get("state"):
            return 0
        return int(self._state.get("dim") or 0)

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

    async def _run_ramp(self, commands: list[LastData]):
        """Write the remaining ramp steps, one every RAMP_INTERVAL seconds.

        Never lets an exception escape the task: a write failure mid-fade is
        logged once (with device context) and stops the ramp, and cancellation
        propagates so the awaiting canceller can settle.
        """
        try:
            for cmd in commands:
                await asyncio.sleep(RAMP_INTERVAL)
                await self._mesh.write(cmd.hex)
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
            levels = ramp_steps(self._current_level(), int(dim), float(transition))
            # The colour temperature and the first brightness step are written
            # synchronously so an immediate failure raises to the caller (and
            # is surfaced by Home Assistant); remaining steps run in the task.
            if colortemp is not None:
                await self._mesh.write(self._colortemp_command(colortemp).hex)
            await self._mesh.write(self._dim_command(levels[0]).hex)
            remaining = [self._dim_command(level) for level in levels[1:]]
            if remaining:
                self._ramp_task = asyncio.ensure_future(self._run_ramp(remaining))
            return

        commands: list[LastData] = []
        if dim is not None:
            commands.append(self._dim_command(dim))
        else:
            commands.append(self._on_command())
        if colortemp is not None:
            commands.append(self._colortemp_command(colortemp))

        await self._mesh.write(*(c.hex for c in commands))

    async def turn_off(self, transition=None):
        if not self._mesh:
            return

        await self._cancel_ramp()

        # Fade to off when a transition is requested and the light is currently
        # on, then send an explicit off command as the final step.
        if transition and self._current_level() > 0:
            levels = ramp_steps(self._current_level(), 0, float(transition))
            await self._mesh.write(self._dim_command(levels[0]).hex)
            remaining = [self._dim_command(level) for level in levels[1:]]
            remaining.append(self._off_command())
            self._ramp_task = asyncio.ensure_future(self._run_ramp(remaining))
            return

        await self._mesh.write(self._off_command().hex)
