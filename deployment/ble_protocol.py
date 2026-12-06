"""Bluetooth LE packets between the Jetson's live runtime (``live_runtime.py``) and the laptop GUI (``live_gui.py``).

Jetson -> laptop, notifications on STATUS_UUID, 10 Hz:
    0xAA | 0x21 | STATUS_FIELDS as little-endian float32 | 0xBB                       (54 bytes)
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

SELECT_JME, CALIBRATE, SET_OUTPUT = 0x10, 0x11, 0x12      # command headers; payload[0]: JME index / unused / 0 or 1
RESET = 0x13                                             # output off, calibration deleted, every stream and filter emptied
COMMAND_FLOATS = 8
COMMAND_SIZE = 2 + 2 + 4 * COMMAND_FLOATS + 2


@dataclass(frozen = True)
class Command:
    header: int
    values: tuple


def pack_status(values: dict[str, float]) -> bytes:
    return bytes([0xAA, STATUS_ID]) + struct.pack(f'<{len(STATUS_FIELDS)}f', *(values[k] for k in STATUS_FIELDS)) + b'\xbb'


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
    command = pack_command(SELECT_JME, [2.0])
    commands, cparser = [], CommandParser()
    for chunk in (b'\xaa' + command[:15], command[15:], command + command[:3], command[3:]):
        commands += cparser.feed(chunk)
    assert [c.header for c in commands] == [SELECT_JME] * 3 and commands[0].values[0] == 2.0, commands
    print('ble_protocol: status and command round trips OK')


if __name__ == '__main__':
    check_protocol()
