import asyncio
import binascii
import logging
import os
from datetime import datetime, timedelta
from typing import Callable
import time

from bleak import BleakClient, BleakError
from bleak.backends.device import BLEDevice
from bleak_retry_connector import establish_connection, BleakClientWithServiceCache

from ..errors import PlejdWriteError
from .crypto import auth_response, encrypt_decrypt
from . import ble_characteristics as gatt
from . import payload_encode
from .lastdata import LastData, MiniPkg
from .lightlevel import parse_lightlevels, LightLevel
from .link import Link, Priority, Timing
from .ble_characteristics import PLEJD_SERVICE
from .debug import rec_log

_LOGGER = logging.getLogger(__name__)
_CONNECTION_LOG = logging.getLogger("pyplejd.ble.connection")


class MeshDevice:
    BLEaddress: str
    connectable: bool
    last_seen: datetime = None
    rssi: int = None
    bleDevice: BLEDevice = None
    is_gateway: bool = False

    # RSSI is decayed toward this floor between sightings so that a gateway
    # candidate that has gone quiet loses its ranking instead of holding a
    # historical-max value forever.
    RSSI_FLOOR = -100
    RSSI_HALFLIFE_S = 300.0  # 5 minutes

    # Monotonic timestamp (seconds) of the last sighting, used solely for RSSI
    # decay math. Kept separate from `last_seen` (a wall-clock datetime that is
    # surfaced to users via the last-seen sensor) so that an NTP step does not
    # over- or under-decay the stored RSSI.
    _rssi_ts: float = None

    def current_rssi(self, now: float = None) -> float | None:
        """RSSI as of monotonic time `now`, decayed toward RSSI_FLOOR."""
        if self.rssi is None or self._rssi_ts is None:
            return self.rssi
        now = time.monotonic() if now is None else now
        elapsed = max(0.0, now - self._rssi_ts)
        factor = 0.5 ** (elapsed / self.RSSI_HALFLIFE_S)
        return self.RSSI_FLOOR + (self.rssi - self.RSSI_FLOOR) * factor

    def see(self, rssi, bleDevice: BLEDevice, now: float = None) -> bool:
        # Returns true if first seen
        now = time.monotonic() if now is None else now
        first_seen = self.rssi is None

        # Always refresh the BLEDevice handle - the connectable proxy, MAC
        # details or advertisement backing it may have changed since we last
        # saw this node. Keeping the first-ever handle led to connecting
        # through a proxy that is no longer the best (or is gone).
        self.bleDevice = bleDevice

        decayed = self.current_rssi(now)
        self.rssi = rssi if decayed is None else max(decayed, rssi)
        self._rssi_ts = now
        self.last_seen = datetime.now()

        return first_seen

    def update(self):
        pass


def normalize_address(addr: str) -> str:
    return addr.replace(":", "").upper()


class PlejdMesh:
    def __init__(self, manager, connect_workaround: bool = False):
        self.manager = manager
        self._mesh_devices: dict[str, MeshDevice] = {}
        self._gateway_node: MeshDevice | None = None
        self._crypto_key: bytearray = None
        self._client: BleakClient = None

        # When True, always perform the connect->disconnect->sleep(5)->connect
        # "BT proxy workaround" up front. When False (default) we try a direct
        # connect+authenticate first and only fall back to the workaround if
        # that first authentication attempt fails. See connect().
        self._connect_workaround = connect_workaround

        self._link = Link()
        # What a write costs, by how far it goes: a ping ends at the gateway, anything
        # else is for the mesh. Pings about as slow as writes say the cost is in the
        # Bluetooth connection, which a better one, or several at once, would cut; much
        # faster ones say it is in the mesh, which every connection shares.
        self._ping_timing = Timing()
        self._write_timing = Timing()
        # Serialises connect attempts so that a burst of failed writes (each
        # trying to reconnect) results in a single establish_connection storm,
        # not N concurrent ones.
        self._connect_lock = asyncio.Lock()

    @property
    def connected(self):
        # A stored client handle is not enough - the underlying link may have
        # dropped without the disconnect callback firing (see hass_plejd #162,
        # #125, #147). Require the client to actually report a live connection.
        return self._client is not None and self._client.is_connected

    def expect_device(self, node: MeshDevice = None):
        self._mesh_devices[node.BLEaddress] = node

    def see_device(self, node: BLEDevice, rssi: int) -> bool:
        _CONNECTION_LOG.debug(f"Saw device {node} (rssi: {rssi})")
        addr = normalize_address(node.address)
        if hw := self._mesh_devices.get(addr):
            return hw.see(rssi, node)
        return False

    def set_key(self, key: str):
        self._crypto_key = key

    async def disconnect(self):
        # Use the raw handle rather than `self.connected` so that a stale
        # client (handle set but link already dropped) is still torn down and
        # cleared, instead of being leaked.
        if self._client is None:
            return False

        try:
            await self._client.stop_notify(gatt.PLEJD_LASTDATA)
            await self._client.stop_notify(gatt.PLEJD_LIGHTLEVEL)
            await self._client.disconnect()
        except BleakError:
            pass

        self._client = None
        self.manager.connect_callback(False)

    async def connect(self):
        # Single-flight: if a connect is already in progress, wait for it and
        # reuse its result instead of launching a competing establish_connection.
        if self.connected:
            return True
        async with self._connect_lock:
            if self.connected:
                return True
            return await self._connect()

    async def _connect(self):
        _CONNECTION_LOG.debug("Trying to connect to BLE mesh")

        def _disconnect(client: BleakClient):
            _CONNECTION_LOG.debug("Disconected from BLE mesh (%s)", client)
            self._client = None
            if self._gateway_node:
                self._gateway_node.is_gateway = False
                self._gateway_node.update()
                self._gateway_node = None
            self.manager.connect_callback(False)

        # Try to connect to nodes in order of decreasing (time-decayed) RSSI
        # so a node that has recently gone quiet is deprioritised.
        now = time.monotonic()
        filtered_nodes = filter(
            lambda n: n.connectable and n.current_rssi(now) is not None,
            self._mesh_devices.values(),
        )
        sorted_nodes = sorted(
            filtered_nodes, key=lambda n: n.current_rssi(now), reverse=True
        )

        if not sorted_nodes:
            return False
        client = None
        for node in sorted_nodes:
            try:
                _CONNECTION_LOG.debug("Attempting to connect to %s", node)
                # Pass the disconnect callback to establish_connection; bleak
                # 3.x has no BleakClient.set_disconnected_callback (removed in
                # ~0.19), so it must be supplied at connection time.
                client = await establish_connection(
                    BleakClientWithServiceCache,
                    node.bleDevice,
                    node.bleDevice.name,
                    _disconnect,
                    max_attempts=2,
                )

                authenticated = False
                if not self._connect_workaround:
                    # Fast path: try to authenticate on the first connection.
                    authenticated = await self._authenticate(client)
                    if not authenticated:
                        _CONNECTION_LOG.debug(
                            "Direct authentication failed; "
                            "falling back to BT Proxy workaround"
                        )

                if not authenticated:
                    # Workaround for problem in plejd firmware 2026-05-20:
                    # disconnect, wait, and connect again before authenticating.
                    _CONNECTION_LOG.debug(
                        "BT Proxy workaround - Disconnecting for 5 seconds."
                    )
                    await client.disconnect()
                    await asyncio.sleep(5)
                    _CONNECTION_LOG.debug("BT Proxy workaround - Reconnecting")
                    client = await establish_connection(
                        BleakClientWithServiceCache,
                        node.bleDevice,
                        node.bleDevice.name,
                        _disconnect,
                    )
                    authenticated = await self._authenticate(client)

                if not authenticated:
                    await client.disconnect()
                    continue
                self._gateway_node = node
                node.is_gateway = True
                self._gateway_node.update()
                break

            except (BleakError, asyncio.TimeoutError) as e:
                _CONNECTION_LOG.warning("Failed to connect to %s: %s", node, str(e))

        else:
            _CONNECTION_LOG.warning(
                "Failed to connect to plejd mesh - %s", sorted_nodes
            )
            return False

        async def _lastdata_listener(_arg, lastdata: bytearray):
            if not self.connected:
                return

            data = encrypt_decrypt(
                self._crypto_key, self._gateway_node.BLEaddress, lastdata
            )

            ld = LastData(data)
            rec_log(f"lastdata {ld}")
            await self.manager.lastdata_callback(ld)

            if ld.command == LastData.CMD_EVENT_FIRED:
                await self.poll_buttons()
            return True

        async def _lightlevel_listener(_, lightlevel: bytearray):
            if not self.connected:
                return

            rec_log(f"lightlevel {lightlevel}")
            await self.manager.lightlevel_callback(parse_lightlevels(lightlevel))

        await client.start_notify(gatt.PLEJD_LASTDATA, _lastdata_listener)
        await client.start_notify(gatt.PLEJD_LIGHTLEVEL, _lightlevel_listener)
        self._client = client

        self.manager.connect_callback(True)

        await self.poll()
        return True

    async def poll(self):
        if not self.connected:
            return

        _LOGGER.debug("Polling mesh for current state")
        await self._client.write_gatt_char(
            gatt.PLEJD_LIGHTLEVEL, b"\x01", response=True
        )

    async def poll_buttons(self):
        # Best-effort maintenance traffic - don't propagate write failures.
        try:
            await self.write(LastData(command=LastData.CMD_EVENT_PREPARE).hex)
        except PlejdWriteError as e:
            _LOGGER.debug("poll_buttons write failed: %s", e)

    async def ping(self):
        async with self._link.turn():
            if not await self.connect():
                return False
            if not await self._ping(self._client):
                return False

        await self.poll()
        await self.poll_buttons()
        return True

    async def poll_time(self, address: int):
        if not self.connected:
            return

        payloads = payload_encode.request_time(self, address)
        try:
            await self.write(payloads)
        except PlejdWriteError as e:
            _LOGGER.debug("poll_time write failed: %s", e)
            return

        retval = await self._client.read_gatt_char(gatt.PLEJD_LASTDATA)
        data = encrypt_decrypt(self._crypto_key, self._gateway_node.BLEaddress, retval)
        ts = int.from_bytes(data[5:9], "little")
        dt = datetime.fromtimestamp(ts)

        now = datetime.now() + timedelta(seconds=3600 * time.daylight)
        if abs(dt - now) > timedelta(seconds=60):
            _LOGGER.debug(f"Device {address} repported the wrong time {dt} ({now=})")
            return True
        return False

    async def broadcast_time(self):
        payloads = payload_encode.set_time(self)
        try:
            await self.write(payloads)
        except PlejdWriteError as e:
            _LOGGER.debug("broadcast_time write failed: %s", e)

    async def write(self, *payloads: list[str]):
        """Write one or more hex command payloads to the mesh.

        Raises PlejdWriteError if the command could not be delivered, even
        after a single quick reconnect-and-retry. Callers that treat writes
        as best-effort maintenance traffic should catch PlejdWriteError.
        """
        _LOGGER.debug(f"Write: {payloads}")
        await self._write(payloads)

    async def write_fade(self, step: Callable[[], str]):
        """Write one step of a fade, once no command is waiting for the link.

        `step` gives the payload, and is asked when the step goes out: one that has
        waited writes where the fade should be by then, not where it was.

        Raises PlejdWriteError as `write` does.
        """
        await self._write([step], Priority.FADE)

    @property
    def timings(self) -> dict:
        """What the latest writes cost (see `_ping_timing`)."""
        return {
            "ping": self._ping_timing.summary(),
            "write": self._write_timing.summary(),
        }

    async def _write(self, payloads, priority=Priority.COMMAND):
        # Raw hex payloads are kept unencrypted until the moment of writing so
        # that a retry after reconnecting re-encrypts against the (possibly
        # new) gateway address.
        try:
            await self._write_once(payloads, priority)
            return True
        except (PlejdWriteError, BleakError, asyncio.TimeoutError) as e:
            _LOGGER.warning(
                "Writing to plejd mesh failed (%s); reconnecting and retrying once",
                str(e),
            )

        try:
            await self.connect()
            await self._write_once(payloads, priority)
            return True
        except (PlejdWriteError, BleakError, asyncio.TimeoutError) as e:
            raise PlejdWriteError(
                f"Failed to write to plejd mesh after retry: {e}"
            ) from e

    async def _write_once(self, payloads, priority=Priority.COMMAND):
        async with self._link.turn(priority):
            # Checked when the turn comes: the link may have dropped during the wait.
            if not self.connected:
                raise PlejdWriteError("Not connected to plejd mesh")
            for payload in payloads:
                if callable(payload):
                    payload = payload()
                encrypted = encrypt_decrypt(
                    self._crypto_key,
                    self._gateway_node.BLEaddress,
                    binascii.a2b_hex(payload.replace(" ", "")),
                )
                _LOGGER.debug("Writing to plejd mesh: %s", encrypted.hex())
                started = time.monotonic()
                await self._client.write_gatt_char(
                    gatt.PLEJD_DATA, encrypted, response=True
                )
                self._write_timing.add(time.monotonic() - started)

    async def _ping(self, client):
        if client is None:
            return False
        try:
            ping = bytearray(os.urandom(1))
            _LOGGER.debug("Ping(%s)", int.from_bytes(ping, "little"))
            started = time.monotonic()
            await client.write_gatt_char(gatt.PLEJD_PING, ping, response=True)
            self._ping_timing.add(time.monotonic() - started)
            pong = await client.read_gatt_char(gatt.PLEJD_PING)
            _LOGGER.debug("Pong(%s)", int.from_bytes(pong, "little"))
            if (ping[0] + 1) & 0xFF == pong[0]:
                return True
        except (BleakError, asyncio.TimeoutError) as e:
            _LOGGER.warning("Plejd mesh keepalive signal failed: %s", str(e))
        return False

    async def _authenticate(self, client: BleakClient):
        if client is None:
            return False
        try:
            _CONNECTION_LOG.debug("Authenticating with plejd mesh")
            await client.write_gatt_char(gatt.PLEJD_AUTH, b"\x00", response=True)
            _CONNECTION_LOG.debug("Requested auth")
            challenge = await client.read_gatt_char(gatt.PLEJD_AUTH)
            _CONNECTION_LOG.debug("Got challenge")
            response = auth_response(self._crypto_key, challenge)
            await client.write_gatt_char(gatt.PLEJD_AUTH, response, response=True)
            _CONNECTION_LOG.debug("Wrote response")
            if not await self._ping(client):
                _CONNECTION_LOG.debug("Authentication failed!")
                return False
            _CONNECTION_LOG.debug("Authentication successful")
            return True
        except (BleakError, asyncio.TimeoutError) as e:
            _CONNECTION_LOG.warning("Plejd mesh authentication failed: %s", str(e))
        return False
