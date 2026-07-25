"""Tests for MeshDevice RSSI decay and BLEDevice handle refresh (patch 3).

Time is expressed as a monotonic-clock float (seconds), matching the
production code which uses time.monotonic() for decay math.
"""

from datetime import datetime

from pyplejd.ble import MeshDevice

T0 = 1000.0  # arbitrary monotonic base


def _dev():
    d = MeshDevice()
    d.connectable = True
    return d


def test_first_sighting_stores_rssi_and_handle():
    d = _dev()
    first = d.see(-50, "handle-1", now=T0)
    assert first is True
    assert d.rssi == -50
    assert d.bleDevice == "handle-1"
    # last_seen is a wall-clock datetime for the user-facing sensor.
    assert isinstance(d.last_seen, datetime)


def test_handle_refreshed_on_every_advertisement():
    d = _dev()
    d.see(-50, "handle-1", now=T0)
    second = d.see(-60, "handle-2", now=T0 + 1)
    assert second is False
    # Handle is always refreshed to the most recent advertisement.
    assert d.bleDevice == "handle-2"


def test_current_rssi_decays_toward_floor():
    d = _dev()
    d.see(-40, "h", now=T0)
    # After exactly one half-life, value should be halfway to the -100 floor.
    half = T0 + MeshDevice.RSSI_HALFLIFE_S
    expected = MeshDevice.RSSI_FLOOR + (-40 - MeshDevice.RSSI_FLOOR) * 0.5
    assert abs(d.current_rssi(half) - expected) < 1e-6
    # Far in the future it approaches, but never passes, the floor.
    far = T0 + 3600
    assert d.current_rssi(far) > MeshDevice.RSSI_FLOOR
    assert d.current_rssi(far) < -95


def test_stronger_recent_sighting_beats_decayed_value():
    d = _dev()
    d.see(-40, "h", now=T0)
    # Long silence, then a weak sighting: stored value should not be the old
    # historical max, but the fresh (weak) reading, since decay dropped below.
    d.see(-70, "h", now=T0 + 1800)
    assert d.rssi == -70


def test_strong_sighting_after_short_gap_keeps_max():
    d = _dev()
    d.see(-40, "h", now=T0)
    # Almost no decay after 1s; a weaker reading keeps the decayed strong one.
    d.see(-55, "h", now=T0 + 1)
    assert d.rssi > -55


def test_current_rssi_none_when_never_seen():
    d = _dev()
    assert d.current_rssi() is None
