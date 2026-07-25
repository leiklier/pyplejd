import asyncio

from .plejd_device import PlejdOutput, PlejdTraits, PlejdDeviceType
from ..ble import LastData, MiniPkg, LightLevel
from ..ble.debug import rec_log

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

    def _dim_command(self, dim: int) -> LastData:
        dim = int(dim)
        return LastData(
            address=self.address,
            command=LastData.CMD_GROUP_OUTPUT_STATE_AND_LEVEL,
            payload=[0x1, dim, dim],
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
                    payload=colortemp.to_bytes(2),
                ),
            ],
        )

    def _cancel_ramp(self):
        """Cancel any in-flight software transition (latest command wins)."""
        if self._ramp_task is not None and not self._ramp_task.done():
            self._ramp_task.cancel()
        self._ramp_task = None

    async def _run_ramp(self, start: int, target: int, transition: float, colortemp):
        try:
            # Apply colour temperature once up front, before ramping brightness.
            if colortemp is not None:
                await self._mesh.write(self._colortemp_command(colortemp).hex)
            for level in ramp_steps(start, target, transition):
                await self._mesh.write(self._dim_command(level).hex)
                await asyncio.sleep(RAMP_INTERVAL)
        except asyncio.CancelledError:
            raise

    async def turn_on(self, dim=None, colortemp=None, transition=None):
        if not self._mesh:
            return

        # A new command always supersedes a running transition.
        self._cancel_ramp()

        # Software transition: only meaningful when ramping brightness to a
        # known target. Fall through to the immediate path otherwise.
        if transition and dim is not None:
            start = self._state.get("dim") or 0
            if not self._state.get("state"):
                start = 0
            self._ramp_task = asyncio.ensure_future(
                self._run_ramp(int(start), int(dim), float(transition), colortemp)
            )
            return

        commands: list[LastData] = []
        if dim is not None:
            commands.append(self._dim_command(dim))
        else:
            commands.append(
                LastData(
                    address=self.address,
                    command=LastData.CMD_GROUP_OUTPUT_STATE,
                    payload=[0x1],
                )
            )
        if colortemp is not None:
            commands.append(self._colortemp_command(colortemp))

        await self._mesh.write(*(c.hex for c in commands))

    async def turn_off(self):
        if not self._mesh:
            return

        self._cancel_ramp()

        cmd = LastData(
            address=self.address,
            command=LastData.CMD_GROUP_OUTPUT_STATE,
            payload=[0x0],
        )
        await self._mesh.write(cmd.hex)
