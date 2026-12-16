"""Bluetooth LE packets between the Jetson's live runtime (``live_runtime.py``) and the laptop GUI (``live_gui.py``).

Jetson -> laptop, notifications on STATUS_UUID, 10 Hz:
    0xAA | 0x21 | STATUS_FIELDS as little-endian float32 | 0xBB                       (54 bytes; frozen: legacy, its
                                                                                       moment_l/r = filtered JME)
    0xAA | 0x22 | TRACE_ROWS x TRACE_FIELDS as little-endian float32 | 0xBB           (every control tick, batched 10
                                                                                       ticks a frame; TCP link only)
Laptop -> Jetson, writes on COMMAND_UUID, the HM-10 GUI's frame (lab ``ble_comm.send_typed_floats``):
    0xAA 0xAA | uint16 header LE | 8 x float32 LE | 0xBB 0xBB                         (38 bytes, sent in 20-byte chunks)

Both directions can arrive split or merged across BLE packets, so both parsers buffer and resynchronize on the markers.
"""
from dataclasses import dataclass
import struct

DEVICE_NAME = 'HIP_EXO_JETSON'
SERVICE_UUID = '7a3f0001-4b1e-4c55-9d1a-6b2f6e0e5a11'
STATUS_UUID = '7a3f0002-4b1e-4c55-9d1a-6b2f6e0e5a11'          # notify
COMMAND_UUID = '7a3f0003-4b1e-4c55-9d1a-6b2f6e0e5a11'         # write

STATUS_FIELDS = ('t_s', 'u', 'p_id', 'p_safe', 'p_danger', 'regime', 'jme', 'moment_l', 'moment_r', 'sent_l', 'sent_r',
                 'state', 'late_ticks')
STATUS_ID = 0x21
STATUS_SIZE = 2 + 4 * len(STATUS_FIELDS) + 1
STATES = ('not calibrated', 'calibrating: stand still', 'calibrating: walk', 'ready, output off', 'output on', 'error')
NO_REGIME = -1.0                                         # 'regime' when the awareness layer has no fresh decision

# One row per 100 Hz control tick (live_runtime.build_trace_row; the session CSV on the Jetson has the same columns,
# and data_processing/python/deployed_replay.py writes them offline). NaN = not available (e.g. no feedback in mode 1).
TRACE_FIELDS = ('tick', 'sample', 'stm_time_ms', 'angle_fw_l', 'angle_fw_r', 'hip_flex_l', 'hip_flex_r', 'jme',
                'jme_raw_l', 'jme_raw_r', 'u', 'regime', 'decision_end', 'gain', 'sign_check', 'cmd_l', 'cmd_r',
                'applied_l', 'applied_r', 'measured_l', 'measured_r', 'bio_l', 'bio_r', 'standing_l', 'standing_r',
                'g_l', 'g_r', 'firmware_mode', 'control_law', 'board_source',   # board_source: 0x218's torque source
                'calib_kind', 'calib_result',   # live_inputs.CALIB_KINDS (in use) / CALIB_RESULTS (last Calibrate)
                'apply_u',                      # 1: the awareness gain ramp scales the command (SET_AWARENESS), 0: not
                'mass_kg')                      # the body mass the mode-2 law multiplies N m/kg by (SET_MASS)
TRACE_ID = 0x22
TRACE_ROWS = 10
TRACE_SIZE = 2 + 4 * len(TRACE_FIELDS) * TRACE_ROWS + 1
FRAMES = {STATUS_ID: (STATUS_FIELDS, 1), TRACE_ID: (TRACE_FIELDS, TRACE_ROWS)}   # frame id -> (fields, rows a frame)

SELECT_JME, CALIBRATE, SET_OUTPUT = 0x10, 0x11, 0x12      # command headers; payload[0]: JME index / unused / 0 or 1
RESET = 0x13                                             # output off, calibration deleted, every stream and filter emptied
SET_LAW = 0x14                                           # payload[0]: live_runtime.CONTROL_LAWS index; turns the output off
SET_MODE = 0x15                                          # payload[0]: firmware mode 1 or 2; turns the output off
SET_AWARENESS = 0x16                                     # payload[0]: 1 scale the command by the awareness gain, 0 not; turns the output off
SET_MASS = 0x17                                          # payload[0]: body mass kg (MASS_RANGE_KG); turns the output off
MASS_RANGE_KG = (30.0, 150.0)
SIM_SEEK, SIM_PAUSE, SIM_SPEED = 0x30, 0x31, 0x32        # sim_jetson.py only (recording s / 1 pause, 0 play / x real time)
COMMAND_FLOATS = 8
COMMAND_SIZE = 2 + 2 + 4 * COMMAND_FLOATS + 2


@dataclass(frozen = True)
class Command:
    header: int
    values: tuple


def pack_status(values: dict[str, float]) -> bytes:
    return bytes([0xAA, STATUS_ID]) + struct.pack(f'<{len(STATUS_FIELDS)}f', *(values[k] for k in STATUS_FIELDS)) + b'\xbb'


def pack_trace(rows: list[dict[str, float]]) -> bytes:
    """TRACE_ROWS trace rows -> one 0x22 frame."""
    if len(rows) != TRACE_ROWS:
        raise ValueError(f'a trace frame holds {TRACE_ROWS} rows, got {len(rows)}')
    values = [float(r[k]) for r in rows for k in TRACE_FIELDS]
    return bytes([0xAA, TRACE_ID]) + struct.pack(f'<{len(values)}f', *values) + b'\xbb'


def get_frame_size(frame_id: int) -> int:
    fields, rows = FRAMES[frame_id]
    return 2 + 4 * len(fields) * rows + 1


def pack_command(header: int, values: list[float] | None = None) -> bytes:
    values = list(values or [])
    if len(values) > COMMAND_FLOATS:
        raise ValueError(f'at most {COMMAND_FLOATS} floats, got {len(values)}')
    padded = values + [0.0] * (COMMAND_FLOATS - len(values))
    return b'\xaa\xaa' + struct.pack('<H', header) + struct.pack(f'<{COMMAND_FLOATS}f', *padded) + b'\xbb\xbb'


class StatusParser:
    """Notification bytes in, complete status dicts out; skips to the next marker on a bad frame."""

    def __init__(self) -> None:
        self.buffer = bytearray()

    def feed(self, data: bytes) -> list[dict[str, float]]:
        self.buffer += data
        out = []
        for _ in range(len(self.buffer)):                                 # bounded: every pass consumes >= 1 byte
            start = self.buffer.find(bytes([0xAA, STATUS_ID]))
            if start < 0 or start + STATUS_SIZE > len(self.buffer):
                break
            frame = self.buffer[start:start + STATUS_SIZE]
            if frame[-1] == 0xBB:
                out.append(dict(zip(STATUS_FIELDS, struct.unpack(f'<{len(STATUS_FIELDS)}f', frame[2:-1]))))
                del self.buffer[:start + STATUS_SIZE]
            else:
                del self.buffer[:start + 1]
        if len(self.buffer) > 4 * STATUS_SIZE:                            # no marker in a long run: drop the junk
            del self.buffer[:-STATUS_SIZE]
        return out


class FrameParser:
    """Notification bytes in, (frame id, rows) out for every frame in ``FRAMES`` (0x21 status: one row; 0x22 trace:
    TRACE_ROWS rows); skips to the next marker on a bad frame."""

    def __init__(self) -> None:
        self.buffer = bytearray()

    def feed(self, data: bytes) -> list[tuple[int, list[dict[str, float]]]]:
        self.buffer += data
        out = []
        for _ in range(len(self.buffer)):                                 # bounded: every pass consumes >= 1 byte
            starts = {i: self.buffer.find(bytes([0xAA, i])) for i in FRAMES}
            found = {i: k for i, k in starts.items() if k >= 0}
            frame_id = min(found, key = found.get) if found else None
            start = found.get(frame_id, -1)
            size = get_frame_size(frame_id) if frame_id is not None else 0
            if start < 0 or start + size > len(self.buffer):
                break
            frame = self.buffer[start:start + size]
            if frame[-1] == 0xBB:
                fields, n_rows = FRAMES[frame_id]
                values = struct.unpack(f'<{len(fields) * n_rows}f', frame[2:-1])
                out.append((frame_id, [dict(zip(fields, values[k * len(fields):(k + 1) * len(fields)]))
                                       for k in range(n_rows)]))
                del self.buffer[:start + size]
            else:
                del self.buffer[:start + 1]
        if len(self.buffer) > 4 * TRACE_SIZE:                             # no marker in a long run: drop the junk
            del self.buffer[:-TRACE_SIZE]
        return out


class CommandParser:
    """Written bytes in, complete commands out (frames split into 20-byte chunks by the sender)."""

    def __init__(self) -> None:
        self.buffer = bytearray()

    def feed(self, data: bytes) -> list[Command]:
        self.buffer += data
        out = []
        for _ in range(len(self.buffer)):
            start = self.buffer.find(b'\xaa\xaa')
            if start < 0 or start + COMMAND_SIZE > len(self.buffer):
                break
            frame = self.buffer[start:start + COMMAND_SIZE]
            if frame[-2:] == b'\xbb\xbb':
                header = struct.unpack('<H', frame[2:4])[0]
                out.append(Command(header, struct.unpack(f'<{COMMAND_FLOATS}f', frame[4:-2])))
                del self.buffer[:start + COMMAND_SIZE]
            else:
                del self.buffer[:start + 1]
        if len(self.buffer) > 4 * COMMAND_SIZE:
            del self.buffer[:-COMMAND_SIZE]
        return out


def check_protocol() -> None:
    """Round trips through split, merged and corrupted byte streams."""
    status = {k: float(i) for i, k in enumerate(STATUS_FIELDS)}
    stream = b'\x01\xaa' + pack_status(status)[:-1] + b'\x00' + pack_status(status) + pack_status(status)
    parser, got = StatusParser(), []
    for i in range(0, len(stream), 7):                                    # 7-byte chunks: frames split anywhere
        got += parser.feed(stream[i:i + 7])
    assert got == [status, status], got
    trace = [{k: float(10 * r + i) for i, k in enumerate(TRACE_FIELDS)} for r in range(TRACE_ROWS)]
    mixed = pack_status(status) + b'\x00\xaa' + pack_trace(trace) + pack_status(status)[:-1] + b'\x01' + pack_trace(trace) + pack_status(status)
    frames, fparser = [], FrameParser()
    for i in range(0, len(mixed), 13):                                    # 13-byte chunks
        frames += fparser.feed(mixed[i:i + 13])
    assert [f for f, _ in frames] == [STATUS_ID, TRACE_ID, TRACE_ID, STATUS_ID], [f for f, _ in frames]
    assert frames[0][1] == [status] and frames[1][1] == trace and frames[2][1] == trace, 'trace round trip'
    command = pack_command(SELECT_JME, [2.0])
    commands, cparser = [], CommandParser()
    for chunk in (b'\xaa' + command[:15], command[15:], command + command[:3], command[3:]):
        commands += cparser.feed(chunk)
    assert [c.header for c in commands] == [SELECT_JME] * 3 and commands[0].values[0] == 2.0, commands
    print('ble_protocol: status, trace (mixed 0x21 / 0x22, one corrupted) and command round trips OK')


if __name__ == '__main__':
    check_protocol()
