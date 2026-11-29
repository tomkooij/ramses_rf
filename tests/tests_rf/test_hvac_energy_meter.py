"""Unit and integration tests for Itho / Klimaatgarant RF kWh energy meters (VMS-02J52, 2401)."""

from __future__ import annotations

from datetime import UTC, datetime as dt, timedelta as td
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from ramses_rf.address import Address
from ramses_rf.commands.builders import build_dto
from ramses_rf.commands.core import Command as Intent
from ramses_rf.const import (
    DEV_TYPE_MAP,
    SZ_ENERGY_E1,
    SZ_ENERGY_E2,
    SZ_ENERGY_E3,
    SZ_HEAT_DEMAND,
    DevType,
)
from ramses_rf.devices import (
    CLASS_BY_SLUG,
    HvacEnergyMeter,
    best_dev_role,
    class_dev_hvac,
)
from ramses_rf.devices.helpers import build_rq_cmd
from ramses_rf.enums import Action, Topic, TopologyAction
from ramses_rf.messages import Message
from ramses_rf.messages.core import Message as CoreMessage
from ramses_rf.models import HvacState, TopologyChangedEvent
from ramses_rf.payloads import (
    HvacEnergyMeterPayload,
    Opcode2401Payload,
    OpenThermParamsPayload,
    get_payload_class,
)
from ramses_rf.pipeline.polling import INTERVAL_DAILY, PollingManager
from ramses_rf.pipeline.topology_handlers.hvac import HvacTopologyHandler
from ramses_rf.protocol.fingerprints import check_signature
from ramses_rf.protocol.ramses import (
    _CODES_OF_BOTH_DOMAINS,
    _CODES_OF_NO_DOMAIN,
    CODES_OF_HEAT_DOMAIN_ONLY,
    CODES_OF_HVAC_DOMAIN_ONLY,
)
from ramses_rf.routing import StateHeader
from ramses_rf.state_projector import _update_hvac_state
from ramses_tx.const import Code, Verb
from ramses_tx.packet import Packet

# ---------------------------------------------------------------------------
# Payload decoding tests (live field testvectors)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    (
        "hex_payload",
        "expected_e1",
        "expected_e2",
        "expected_e3",
        "expected_tail",
    ),
    [
        # Type 29 (13B) - Heat pump (3 counters)
        ("000064E57400431DBD004BD1B0", 6612.340, 4398.525, 4968.880, None),
        # Type 29 (13B) - WTW (1 counter)
        ("00002B8FB40000000000000000", 2854.836, 0.0, 0.0, None),
        # Type 37 (14B) - PV inverter
        ("00016EADA0000000000000000000", 24030.624, 0.0, 0.0, 0x00),
        ("00016EC04B000000000000000000", 24035.403, 0.0, 0.0, 0x00),
        # Type 37 (14B) - WTW
        ("000010D614000000000000000000", 1103.380, 0.0, 0.0, 0x00),
        ("000010D8D1000000000000000000", 1104.081, 0.0, 0.0, 0x00),
        # Type 37 (14B) - 4-byte alignment proof (E2=1 Wh, E3=1 Wh, tail=00)
        ("00000C94B9000000010000000100", 824.505, 0.001, 0.001, 0x00),
    ],
)
def test_energy_meter_2401_payload_vectors(
    hex_payload: str,
    expected_e1: float,
    expected_e2: float,
    expected_e3: float,
    expected_tail: int | None,
) -> None:
    """All captured 13B and 14B 2401 vectors decode accurately and round-trip."""
    raw = bytes.fromhex(hex_payload)

    # Dispatched via the registered Code._2401 master payload dispatcher
    payload_cls = get_payload_class(Code._2401)
    assert payload_cls is Opcode2401Payload

    decoded = payload_cls.from_bytes(raw)
    assert isinstance(decoded, HvacEnergyMeterPayload)
    assert decoded.energy_e1 == pytest.approx(expected_e1)
    assert decoded.energy_e2 == pytest.approx(expected_e2)
    assert decoded.energy_e3 == pytest.approx(expected_e3)
    assert decoded.tail == expected_tail

    assert decoded.to_dict() == {
        SZ_ENERGY_E1: expected_e1,
        SZ_ENERGY_E2: expected_e2,
        SZ_ENERGY_E3: expected_e3,
    }
    assert decoded.to_bytes() == raw


def test_opentherm_2401_regression() -> None:
    """Existing 2-byte and 4-byte OpenTherm 2401 payloads remain unchanged."""
    p2 = OpenThermParamsPayload.from_bytes(bytes.fromhex("00CA"))
    assert isinstance(p2, OpenThermParamsPayload)
    assert p2.parameter_index == 0
    assert p2.parameter_value == 202
    assert p2.to_dict() == {SZ_HEAT_DEMAND: 1.0}

    p4 = OpenThermParamsPayload.from_bytes(bytes.fromhex("0000040A"))
    assert isinstance(p4, OpenThermParamsPayload)
    assert p4.parameter_index == 0
    assert p4.parameter_value == 0


@pytest.mark.parametrize(
    "bad_hex",
    [
        "00" * 12,  # too short (12B)
        "00" * 15,  # too long (15B)
        "01" + "00" * 12,  # 13B but index byte != 0x00
        "01" + "00" * 13,  # 14B but index byte != 0x00
    ],
)
def test_energy_meter_2401_rejects_invalid_frames(bad_hex: str) -> None:
    """Invalid lengths (12B, 15B) or non-zero index byte raise ValueError."""
    raw = bytes.fromhex(bad_hex)
    with pytest.raises(ValueError):
        HvacEnergyMeterPayload.from_bytes(raw)

    # Registry dispatcher must also not misclassify them as HvacEnergyMeterPayload
    decoded = Opcode2401Payload.from_bytes(raw)
    assert isinstance(decoded, OpenThermParamsPayload)


# ---------------------------------------------------------------------------
# Full Message parsing tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("frame", "expected_e1", "expected_e2", "expected_e3"),
    [
        (
            "000 RP --- 29:261197 20:233821 --:------ 2401 013 000064E57400431DBD004BD1B0",
            6612.340,
            4398.525,
            4968.880,
        ),
        (
            "000 RP --- 37:245360 20:257336 --:------ 2401 014 00016EADA0000000000000000000",
            24030.624,
            0.0,
            0.0,
        ),
        (
            "000 RP --- 37:249697 20:257400 --:------ 2401 014 00000C94B9000000010000000100",
            824.505,
            0.001,
            0.001,
        ),
    ],
)
def test_message_decodes_2401_energy_meter(
    frame: str, expected_e1: float, expected_e2: float, expected_e3: float
) -> None:
    """End-to-end Packet -> Message decoding yields energy_e1..e3 in kWh."""
    pkt = Packet(dt.now(tz=UTC), frame)
    msg = Message(pkt.to_dto())
    assert isinstance(msg.payload, dict)
    assert msg.payload[SZ_ENERGY_E1] == pytest.approx(expected_e1)
    assert msg.payload[SZ_ENERGY_E2] == pytest.approx(expected_e2)
    assert msg.payload[SZ_ENERGY_E3] == pytest.approx(expected_e3)


# ---------------------------------------------------------------------------
# Fingerprint & Device Class / Factory tests
# ---------------------------------------------------------------------------


def test_fingerprint_vms_02j52_supports_type_29_and_37() -> None:
    """VMS-02J52 signature is valid for both device types 29 and 37."""
    check_signature("29", "00010021030200FFFF")
    check_signature("37", "00010021030200FFFF")


def test_dev_type_emr_registration() -> None:
    """DevType.EMR is registered in DEV_TYPE_MAP, HVAC_SLUGS, and CLASS_BY_SLUG."""
    assert DevType.EMR == "EMR"
    assert DEV_TYPE_MAP.HVAC_SLUGS[DevType.EMR] == "energy_meter"
    assert CLASS_BY_SLUG[DevType.EMR] is HvacEnergyMeter


def test_domain_classification_2401_and_10e2() -> None:
    """Pin domain sets: 2401 is shared (HEAT+HVAC); 10E2 stays unassigned."""
    assert Code._2401 in _CODES_OF_BOTH_DOMAINS
    assert Code._2401 not in CODES_OF_HEAT_DOMAIN_ONLY
    assert Code._10E2 in _CODES_OF_NO_DOMAIN
    assert Code._10E2 not in CODES_OF_HVAC_DOMAIN_ONLY


@pytest.mark.parametrize(
    ("dev_id", "frame"),
    [
        (
            "29:261197",
            "000 RP --- 29:261197 20:233821 --:------ 2401 013 000064E57400431DBD004BD1B0",
        ),
        (
            "37:245360",
            "000 RP --- 37:245360 20:257336 --:------ 2401 014 00016EADA0000000000000000000",
        ),
        (
            "37:245360",
            "000  I --- 37:245360 63:262142 --:------ 10E0 028 0000010021030200FFFFFFFFFFFFFFFFFFFF564D532D30324A353200",
        ),
    ],
)
def test_class_dev_hvac_eavesdrops_energy_meter(
    dev_id: str, frame: str
) -> None:
    """Eavesdropping RP 2401 (13/14B) or I 10E0 (VMS-02J52) resolves HvacEnergyMeter."""
    pkt = Packet(dt.now(tz=UTC), frame)
    msg = Message(pkt.to_dto())
    addr = Address(dev_id)

    assert class_dev_hvac(addr, msg=msg, eavesdrop=True) is HvacEnergyMeter
    assert best_dev_role(addr, msg=msg, eavesdrop=True) is HvacEnergyMeter


# ---------------------------------------------------------------------------
# State projection & HvacEnergyMeter status tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_state_projector_updates_meter_but_not_destination_wpu() -> None:
    """2401 energy counters update the sending meter's HvacState, not the destination WPU."""
    pkt = Packet(
        dt.now(tz=UTC),
        "000 RP --- 37:245360 20:257336 --:------ 2401 014 00016EADA0000000000000000000",
    )
    msg = Message(pkt.to_dto())
    assert isinstance(msg.payload, dict)

    meter = MagicMock(spec=HvacEnergyMeter)
    meter.id = "37:245360"
    meter._SLUG = DevType.EMR
    meter.hvac_state = HvacState()
    meter.get_configured_strategy.return_value = None

    wpu = MagicMock()
    wpu.id = "20:257336"
    wpu._SLUG = DevType.HVC
    wpu.hvac_state = HvacState()
    wpu.get_configured_strategy.return_value = None

    _update_hvac_state(meter, msg.payload, msg)
    _update_hvac_state(wpu, msg.payload, msg)

    assert meter.hvac_state.energy_e1 == pytest.approx(24030.624)
    assert meter.hvac_state.energy_e2 == pytest.approx(0.0)
    assert meter.hvac_state.energy_e3 == pytest.approx(0.0)

    # Destination WPU must not be polluted by a meter's energy counters
    assert wpu.hvac_state.energy_e1 is None
    assert wpu.hvac_state.energy_e2 is None
    assert wpu.hvac_state.energy_e3 is None


# ---------------------------------------------------------------------------
# HvacTopologyHandler promotion & legacy CO2 -> EMR migration tests
# ---------------------------------------------------------------------------


def _make_core_msg(frame: str) -> CoreMessage:
    """Build a real L7 CoreMessage from a raw RAMSES-II packet frame."""
    now = dt.now(tz=UTC)
    pkt = Packet(now, frame)
    dto = pkt.to_dto()
    legacy_msg = Message(dto)
    data = legacy_msg.payload if isinstance(legacy_msg.payload, dict) else {}
    return CoreMessage(
        topic=Topic.STATE_UPDATE,
        header=StateHeader.create(
            code=legacy_msg.code,
            verb=legacy_msg.verb,
            source_id=legacy_msg.src.id,
            context_value=None,
        ),
        src=legacy_msg.src,
        dst=legacy_msg.dst,
        data=data,
        packets=(dto,),
        timestamp=now,
    )


def _make_handler(
    emitted: list[TopologyChangedEvent],
    class_map: dict[str, dict[str, Any]] | None = None,
) -> HvacTopologyHandler:
    lookup = (
        (lambda dev_id: class_map.get(dev_id))
        if class_map is not None
        else None
    )
    return HvacTopologyHandler(
        emitted.append,
        enable_eavesdrop=True,
        device_class_lookup_cb=lookup,
    )


@pytest.mark.parametrize(
    ("frame", "expected_causation"),
    [
        (
            "000 RP --- 29:261197 20:233821 --:------ 2401 013 000064E57400431DBD004BD1B0",
            "Rule_HVAC_2401_EnergyMeter_to_EMR",
        ),
        (
            "000 RP --- 37:245360 20:257336 --:------ 2401 014 00016EADA0000000000000000000",
            "Rule_HVAC_2401_EnergyMeter_to_EMR",
        ),
        (
            "000  I --- 37:245360 63:262142 --:------ 10E0 028 0000010021030200FFFFFFFFFFFFFFFFFFFF564D532D30324A353200",
            "Rule_HVAC_10E0_VMS02J52_to_EMR",
        ),
    ],
)
def test_topology_handler_promotes_and_migrates_to_emr(
    frame: str, expected_causation: str
) -> None:
    """2401 (13/14B) and 10E0 (VMS-02J52) promote unknown or legacy CO2 devices to EMR."""
    core_msg = _make_core_msg(frame)

    emitted: list[TopologyChangedEvent] = []
    handler = _make_handler(emitted, {core_msg.src.id: {"class": DevType.CO2}})
    handler.consume(core_msg)

    assert len(emitted) == 1
    assert emitted[0].action == TopologyAction.UPDATE_DEVICE_CLASS
    assert emitted[0].device_id == core_msg.src.id
    assert emitted[0].metadata == {"device_class": DevType.EMR}
    assert emitted[0].causation == expected_causation


def test_topology_handler_respects_locked_and_ignores_otb_2401() -> None:
    """Locked devices are not reclassified; OTB 10: 2401 never triggers EMR."""
    meter_msg = _make_core_msg(
        "000 RP --- 37:245360 20:257336 --:------ 2401 014 00016EADA0000000000000000000"
    )

    emitted: list[TopologyChangedEvent] = []
    handler = _make_handler(
        emitted, {"37:245360": {"class": DevType.CO2, "locked": True}}
    )
    handler.consume(meter_msg)
    assert emitted == []

    otb_msg = _make_core_msg(
        "000 RP --- 10:048122 18:013393 --:------ 2401 004 00000100"
    )
    handler.consume(otb_msg)
    assert emitted == []


@pytest.mark.parametrize(
    "existing_class", [DevType.FAN, DevType.REM, DevType.DIS]
)
def test_topology_handler_does_not_convert_non_promotable_classes_to_emr(
    existing_class: DevType,
) -> None:
    """Specific non-CO2 HVAC classes (e.g. FAN, REM, DIS) are never converted to EMR."""
    meter_msg = _make_core_msg(
        "000 RP --- 37:245360 20:257336 --:------ 2401 014 00016EADA0000000000000000000"
    )
    emitted: list[TopologyChangedEvent] = []
    handler = _make_handler(emitted, {"37:245360": {"class": existing_class}})
    handler.consume(meter_msg)
    assert emitted == []


# ---------------------------------------------------------------------------
# Polling schedule test (passive 2401 only)
# ---------------------------------------------------------------------------


def test_emr_polling_schedule_is_passive_for_2401() -> None:
    """EMR polls 10E0 daily and does not actively poll 2401 by default."""
    meter = MagicMock()
    meter._SLUG = DevType.EMR
    meter.is_faked = False
    meter.is_battery = False
    meter.polling_interval = None
    meter._polling_interval_scalar = None

    schedule = PollingManager.resolve_schedule_for_device(meter)
    assert schedule == {Code._10E0: INTERVAL_DAILY}
    assert Code._2401 not in schedule


def test_emr_scalar_polling_interval_does_not_enable_2401() -> None:
    """A scalar polling_interval only adjusts active defaults (10E0), not opt-in 2401."""
    meter = MagicMock()
    meter._SLUG = DevType.EMR
    meter.is_faked = False
    meter.is_battery = False
    meter.polling_interval = None
    meter._polling_interval_scalar = 3600

    schedule = PollingManager.resolve_schedule_for_device(meter)
    assert schedule == {Code._10E0: 3600}
    assert Code._2401 not in schedule


# ---------------------------------------------------------------------------
# Active polling tests (RQ 2401 with num_repeats=0)
# ---------------------------------------------------------------------------


def test_build_get_energy_meter_command_single_frame_no_repeats() -> None:
    """GET_ENERGY_METER builds RQ 2401 001 00 with num_repeats=0."""
    intent = Intent(
        src=Address("18:069132"),
        dst=Address("29:261197"),
        action=Action.GET_ENERGY_METER,
        data={},
    )
    dto = build_dto(intent)

    assert dto.verb == Verb.RQ
    assert dto.addr1 == "18:069132"
    assert dto.addr2 == "29:261197"
    assert dto.addr3 == "--:------"
    assert dto.code == Code._2401
    assert dto.payload == "00"
    assert dto.num_repeats == 0
    assert str(dto) == "RQ --- 18:069132 29:261197 --:------ 2401 001 00"


def test_build_rq_cmd_respects_optional_num_repeats() -> None:
    """build_rq_cmd preserves default num_repeats=1 unless explicitly overridden."""
    default_dto = build_rq_cmd("29:261197", Code._10E0)
    assert default_dto.num_repeats == 1

    single_dto = build_rq_cmd("29:261197", Code._2401, num_repeats=0)
    assert single_dto.num_repeats == 0
    assert single_dto.payload == "00"


@pytest.mark.asyncio
async def test_emr_opt_in_active_polling_sends_num_repeats_zero() -> None:
    """Opting into 2401 polling on an EMR schedules and transmits with num_repeats=0."""
    meter = MagicMock()
    meter.id = "29:261197"
    meter._SLUG = DevType.EMR
    meter.is_faked = False
    meter.is_battery = False
    meter.polling_interval = {Code._2401: 900}
    meter._polling_interval_scalar = None

    schedule = PollingManager.resolve_schedule_for_device(meter)
    assert schedule == {Code._10E0: INTERVAL_DAILY, Code._2401: 900}

    gateway = MagicMock()
    gateway.config.disable_polling = False
    gateway.device_registry.devices = [meter]
    gateway.device_registry.device_by_id = {meter.id: meter}
    gateway._async_send_dto = AsyncMock()

    pm = PollingManager(gateway, shadow_mode=False)
    pm.update_device_tasks(meter)

    task_2401 = pm._tasks[(meter.id, Code._2401)]
    task_10e0 = pm._tasks[(meter.id, Code._10E0)]
    assert task_2401.num_repeats == 0
    assert task_10e0.num_repeats is None

    # Force only the 2401 task due and run a poll cycle
    task_2401.next_due = dt.now(UTC) - td(seconds=1)
    task_10e0.next_due = dt.now(UTC) + td(hours=1)

    processed = await pm.poll_due_commands()
    assert processed == 1
    gateway._async_send_dto.assert_awaited_once()
    sent_dto = gateway._async_send_dto.call_args.args[0]
    assert sent_dto.verb == Verb.RQ
    assert sent_dto.addr2 == "29:261197"
    assert sent_dto.code == Code._2401
    assert sent_dto.payload == "00"
    assert sent_dto.num_repeats == 0


@pytest.mark.asyncio
async def test_hvac_energy_meter_poll_energy_dispatches_intent() -> None:
    """HvacEnergyMeter.poll_energy() sends a GET_ENERGY_METER intent via dispatcher."""
    meter = HvacEnergyMeter.__new__(HvacEnergyMeter)
    meter.id = "29:261197"  # type: ignore[assignment]
    gateway = MagicMock()
    gateway.hgi = MagicMock(id="18:069132")
    gateway.dispatcher.send = AsyncMock(return_value=None)
    meter._gateway = gateway

    await meter.poll_energy()

    gateway.dispatcher.send.assert_awaited_once()
    sent_intent = gateway.dispatcher.send.call_args.args[0]
    assert sent_intent.action == Action.GET_ENERGY_METER
    assert sent_intent.src == Address("18:069132")
    assert sent_intent.dst == Address("29:261197")
