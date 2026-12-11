"""Read one lab-exo recording, check it, put it on a gap-free grid and find its still and walking bouts.

Two sources, one record layout (firmware field names and units):
- ``.bin``: the STM32's SD log (HipExoController ``main.c``). Every 10 ms the MCU appends 0xAA 0xAA | N little-endian
  float32 | 0xBB 0xBB. Two layouts, told apart by the record spacing:
  160 bytes, 39 floats (Sep-Nov 2025 firmware): time_ms, right leg, left leg; no momentPredicted, no pelvis IMU.
  208 bytes, 51 floats (7ae7593 onward): each leg adds moment_predicted, and the pelvis IMU follows the legs.
- ``.csv``: Jae's export of the 51-float layout (``time`` s, ``right_motorAngle`` ... ``pelvis_IMUgyroZ``, plus
  ``new_session``). Renamed to the SD names; ``motorVelocity`` is ERPM / 32 there (its ratio to d(angle)/dt is 0.99,
  the SD log's is 32), so it is multiplied back.

Firmware units: motor position deg (flexion-negative; the right one sign-flipped in ``can_rx_callback.c``), motor
speed ERPM, thigh / pelvis accel m/s^2 and gyro rad/s (checked against the encoder on 2026-11-05, D09).

    python data_processing/python/exo_log.py data/exo_walk/<date>/raw/HIP014.bin            # summary + checks
    python data_processing/python/exo_log.py <file> --mat <dir>                              # for MATLAB
    python data_processing/python/exo_log.py --check                                         # self-test
"""
import argparse
import re
import sys
import tempfile
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pandas as pd

MOTOR_FIELDS = ['pos', 'speed', 'current', 'temp']
IMU_FIELDS = ['load', 'roll', 'pitch', 'yaw', 'acc_x', 'acc_y', 'acc_z', 'gyro_x', 'gyro_y', 'gyro_z']
LEG_EXTRA = ['gait_cycle', 'torque_desired', 'torque_measured', 'motor_command', 'trailing_limb_angle']
PERIOD_MS = 10.0
SIDES = ('l', 'r')                                       # left, right: the order of every (.., 2) leg axis
CSV_SIDES = {'right': 'r', 'left': 'l', 'pelvis': 'pelvis'}
CSV_LEG = {'motorAngle': 'motor_pos', 'motorVelocity': 'motor_speed', 'motorCurrent': 'motor_current',
           'motorTemp': 'motor_temp', 'load': 'imu_load', 'gaitCycle': 'gait_cycle', 'torqueDesired': 'torque_desired',
           'torqueMeasured': 'torque_measured', 'motorCommand': 'motor_command',
           'trailingLimbAngle': 'trailing_limb_angle', 'momentPredicted': 'moment_predicted'}
CSV_VELOCITY_SCALE = 32.0                                # CSV motorVelocity = ERPM / 32
WALK_SD_DEG = 3.0                                        # rolling 2 s hip-angle SD above this = walking
MIN_BOUT_S = {'walk': 20.0, 'stand': 3.0}
CALIB_WALK_S = 30.0                                      # walking used for the IMU heading


def build_field_names(with_pelvis: bool) -> list[str]:
    """Column names in TxData memory order: 39 floats (Sep-Nov 2025 firmware) or 51 (Jul 2026 onward)."""
    leg = ([f'motor_{f}' for f in MOTOR_FIELDS] + [f'imu_{f}' for f in IMU_FIELDS] + LEG_EXTRA
           + (['moment_predicted'] if with_pelvis else []))
    return (['time_ms'] + [f'r_{f}' for f in leg] + [f'l_{f}' for f in leg]
            + ([f'pelvis_{f}' for f in IMU_FIELDS] if with_pelvis else []))


def build_record_dtype(fields: list[str]) -> np.dtype:
    """Sync bytes around the packed float32 payload."""
    return np.dtype([('head', 'u1', 2)] + [(name, '<f4') for name in fields] + [('foot', 'u1', 2)])


# Layout 5201 (Nov 2026 firmware, globals.h LOG_FIELD_COUNT 52): the pelvis IMU without load, then status and meta.
FIELDS_5201 = ([f for f in build_field_names(True) if f != 'pelvis_load'] + ['status', 'meta'])
LAYOUTS = {dtype.itemsize: (fields, dtype) for fields, dtype in
           [(f, build_record_dtype(f)) for f in (build_field_names(False), build_field_names(True), FIELDS_5201)]}
assert sorted(LAYOUTS) == [160, 208, 212], 'TxData layout changed: update build_field_names from globals.h'


# ----------------------------------------------------------------------------- reading

def resolve_layout(raw: npt.NDArray[np.uint8]) -> tuple[list[str], np.dtype]:
    """The layout whose record spacing frames most records (by majority, so a damaged start still parses)."""
    def get_framed_fraction(size: int) -> float:
        starts = np.arange(0, raw.size - size + 1, size)
        framed = ((raw[starts] == 0xAA) & (raw[starts + 1] == 0xAA)
                  & (raw[starts + size - 2] == 0xBB) & (raw[starts + size - 1] == 0xBB))
        return float(framed.mean()) if starts.size else 0.0

    matches = [size for size in LAYOUTS if get_framed_fraction(size) > 0.5]
    if len(matches) != 1:
        raise ValueError(f"cannot tell the record layout ({raw.size} bytes, candidates {matches}); "
                         "check the firmware's globals.h TxData")
    return LAYOUTS[matches[0]]


def read_sd_log(path: Path) -> tuple[npt.NDArray[np.void], int]:
    """One hipNNN.bin -> records (N,) with bad-sync records dropped, and how many were dropped. A partial trailing
    record (file cut mid-block) is ignored."""
    raw = np.frombuffer(path.read_bytes(), dtype = np.uint8)
    _, dtype = resolve_layout(raw)
    n_records = raw.size // dtype.itemsize
    records = raw[: n_records * dtype.itemsize].view(dtype)                               # (bytes,) -> (N,)
    in_sync = (records['head'] == 0xAA).all(axis = 1) & (records['foot'] == 0xBB).all(axis = 1)
    return records[in_sync], int(np.sum(~in_sync))


def parse_csv_column(column: str) -> str:
    """Jae's column -> SD field: 'right_IMUaccX' -> 'r_imu_acc_x', 'pelvis_IMUgyroZ' -> 'pelvis_gyro_z'."""
    side, name = column.split('_', 1)
    field = ('imu_' + re.sub(r'([XYZ])$', lambda m: '_' + m.group(1).lower(), name[3:])) if name.startswith('IMU') \
        else CSV_LEG[name]
    return f'{CSV_SIDES[side]}_{field.removeprefix("imu_") if side == "pelvis" else field}'


def read_csv_log(path: Path) -> npt.NDArray[np.void]:
    """Jae's CSV -> records with the SD field names and firmware units (51-float layout)."""
    d = pd.read_csv(path)
    d.columns = [c.lower() if c.lower() == 'time' else c for c in d.columns]
    fields = {'time_ms': d['time'].to_numpy(np.float64) * 1e3}
    fields.update({parse_csv_column(c): d[c].to_numpy(np.float64) for c in d.columns if c not in ('time', 'new_session')})
    for s in SIDES:
        fields[f'{s}_motor_speed'] = fields[f'{s}_motor_speed'] * CSV_VELOCITY_SCALE
    expected = build_field_names(True)
    if sorted(fields) != sorted(expected):
        raise ValueError(f'{path.name}: columns do not map onto the 51-float layout: missing '
                         f'{sorted(set(expected) - set(fields))}, extra {sorted(set(fields) - set(expected))}')
    if not np.all(np.diff(fields['time_ms']) > 0):
        raise ValueError(f'{path.name}: time is not strictly increasing')
    records = np.zeros(len(d), dtype = [(k, '<f8') for k in expected])
    for k in expected:
        records[k] = fields[k]
    return records


def read_log(path: Path) -> tuple[npt.NDArray[np.void], int]:
    """A .bin or .csv recording -> records and the number of dropped (unframed) records."""
    suffix = path.suffix.lower()
    if suffix == '.bin':
        out = read_sd_log(path)
    elif suffix == '.csv':
        out = read_csv_log(path), 0
    else:
        raise ValueError(f'{path}: expected a .bin SD log or a .csv export')
    return out


def get_fields(records: npt.NDArray[np.void]) -> list[str]:
    return [name for name in records.dtype.names if name not in ('head', 'foot')]


def has_pelvis(records: npt.NDArray[np.void]) -> bool:
    """The pelvis IMU is logged (51-float layout) and not stuck at one value."""
    return 'pelvis_acc_x' in records.dtype.names and bool(np.ptp(records['pelvis_acc_x']) > 0)


# ----------------------------------------------------------------------------- checks and export

def get_dead_legs(records: npt.NDArray[np.void], min_range_deg: float = 0.5) -> list[str]:
    """Legs whose motor position never moves over the recording (no CAN from that motor, e.g. HIP014 and Jae's HIP009
    right). Every model that reads that hip angle (the bilateral JMEs, the Lab Model, the awareness layer) and that
    leg's own estimate are then meaningless; only the other leg's single-leg models are not."""
    return [side for s, side in (('l', 'left'), ('r', 'right')) if np.ptp(records[f'{s}_motor_pos']) < min_range_deg]


def summarize_log(records: npt.NDArray[np.void], n_dropped: int) -> dict[str, float]:
    """Checks that matter before replay: sync, timing gaps, non-finite values, frozen sensors."""
    t_ms = records['time_ms'].astype(np.float64)
    dt_ms = np.diff(t_ms)
    fields = get_fields(records)
    values = np.stack([records[name] for name in fields[1:]], axis = 1)                     # (N, 38 or 50)
    watched = ['l_motor_pos', 'r_motor_pos', 'l_imu_gyro_x', 'r_imu_gyro_x', 'l_imu_load', 'pelvis_gyro_x']
    summary = {
        'floats_per_record': float(len(fields)),
        'records': float(records.size),
        'dropped_bad_sync': float(n_dropped),
        'duration_s': float((t_ms[-1] - t_ms[0]) / 1e3) if records.size else 0.0,
        'gaps_over_10ms': float(np.sum(dt_ms > PERIOD_MS + 0.5)),
        'missing_samples': float(np.sum(np.maximum(np.round(dt_ms / PERIOD_MS) - 1, 0))),
        'nonfinite_values': float(np.sum(~np.isfinite(values))),
        'peak_abs_torque_measured_nm': float(np.nanmax(np.abs(np.concatenate(
            [records['l_torque_measured'], records['r_torque_measured']])))) if records.size else 0.0,
        'max_motor_temp': float(np.nanmax(np.concatenate(
            [records['l_motor_temp'], records['r_motor_temp']]))) if records.size else 0.0,
    }
    summary.update({f'range_{name}': float(np.ptp(records[name])) for name in ['l_motor_pos', 'r_motor_pos']})
    summary.update({f'frozen_frac_{name}': float(np.mean(np.diff(records[name]) == 0)) for name in watched if name in fields})
    return summary


def write_csv(records: npt.NDArray[np.void], out_path: Path) -> None:
    """One row per 10 ms tick, firmware units; the raw file stays untouched."""
    fields = get_fields(records)
    table = np.stack([records[name] for name in fields], axis = 1)                        # (N, 39 or 51)
    out_path.parent.mkdir(parents = True, exist_ok = True)
    np.savetxt(out_path, table, delimiter = ',', header = ','.join(fields), comments = '', fmt = '%.7g')


def write_mat(records: npt.NDArray[np.void], out_path: Path, source: Path) -> None:
    """MATLAB file: one (N, 1) double per field, named as the CSV header; plus ``t_s``, ``fields``, ``source``."""
    from scipy.io import savemat
    fields = get_fields(records)
    data = {name: records[name].astype(np.float64)[:, None] for name in fields}           # (N, 1) each
    data.update(t_s = data['time_ms'] / 1e3, fields = np.array(fields, dtype = object), source = source.name,
                n_floats = len(fields))
    out_path.parent.mkdir(parents = True, exist_ok = True)
    savemat(out_path, data, do_compression = True)


# ----------------------------------------------------------------------------- grid and bouts

def get_uniform(records: npt.NDArray[np.void]) -> tuple[npt.NDArray[np.float64], dict[str, npt.NDArray], npt.NDArray[np.bool_]]:
    """Records on a gap-free 10 ms grid: time (n,) s, every field (n,) interpolated over gaps, and which were filled."""
    t_ms = records['time_ms'].astype(np.float64)
    grid = np.arange(t_ms[0], t_ms[-1] + 1, PERIOD_MS)                                     # (n,)
    fields = {k: np.interp(grid, t_ms, records[k].astype(np.float64)) for k in get_fields(records)}
    filled = ~np.isin(np.round(grid), np.round(t_ms))             # whole ms: CSV seconds x 1000 are not exact integers
    return grid / 1e3, fields, filled


def get_bouts(t_s: npt.NDArray, angle_deg: npt.NDArray) -> list[tuple[str, float, float]]:
    """(label, start s, end s) of still and walking bouts in time order, from the rolling 2 s SD of each hip angle
    (n, 2) at 100 Hz, averaged over legs (the legs swing in antiphase, so the SD of their mean would cancel)."""
    w = 2 * 100
    sd = pd.DataFrame(angle_deg).rolling(w, center = True, min_periods = w // 2).std().mean(axis = 1).to_numpy()
    walking = sd > WALK_SD_DEG
    bounds = np.r_[0, np.flatnonzero(np.diff(walking.astype(int))) + 1, len(t_s)]
    bouts = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        label = 'walk' if walking[a] else 'stand'
        if t_s[b - 1] - t_s[a] >= MIN_BOUT_S[label]:
            bouts.append((label, float(t_s[a]), float(t_s[b - 1])))
    return bouts


def get_calibration_windows(bouts: list[tuple[str, float, float]]) -> dict[str, tuple[float, float] | None]:
    """The calibration windows (s): the first still bout, 1 s in and at most 4 s long (standing at the start of a
    recording: the IMUs' gravity "up"), and the first ``CALIB_WALK_S`` of the first walk (the rotation about
    gravity, which standing cannot fix). None where no such bout was found (e.g. a recording shorter than a 20 s walk)."""
    stands = [(a, b) for label, a, b in bouts if label == 'stand']
    walks = [(a, b) for label, a, b in bouts if label == 'walk']
    stand = (round(stands[0][0] + 1.0, 1), round(min(stands[0][1] - 0.5, stands[0][0] + 5.0), 1)) if stands else None
    walk = (round(walks[0][0], 1), round(min(walks[0][0] + CALIB_WALK_S, walks[0][1]), 1)) if walks else None
    return {'stand': stand, 'walk': walk}


# ----------------------------------------------------------------------------- self-test and CLI

def check_exo_log() -> None:
    """Per layout: 4 records, one corrupted, a truncated tail; the layout is detected and a 20 ms gap counted. And a
    51-float CSV header maps back onto the layout."""
    for size, (fields, dtype) in LAYOUTS.items():
        good = np.zeros(4, dtype = dtype)
        good['head'], good['foot'] = 0xAA, 0xBB
        good['time_ms'] = [5000, 5010, 5030, 5040]
        good['l_imu_gyro_x'] = [1.5, -2.0, 3.25, 0.0]
        good['foot'][2] = 0                       # corrupted record (head kept so layout detection still sees 3 marks)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'hip000.bin'
            path.write_bytes(good.tobytes() + b'\xaa\xaa\x00')
            records, n_dropped = read_sd_log(path)
            summary = summarize_log(records, n_dropped)
        assert records.dtype.itemsize == size
        np.testing.assert_allclose(records['time_ms'], [5000, 5010, 5040])
        np.testing.assert_allclose(records['l_imu_gyro_x'], [1.5, -2.0, 0.0])
        assert summary['dropped_bad_sync'] == 1 and summary['missing_samples'] == 2, summary
    cases = {'right_motorAngle': 'r_motor_pos', 'left_IMUgyroZ': 'l_imu_gyro_z', 'right_IMUroll': 'r_imu_roll',
             'left_load': 'l_imu_load', 'right_momentPredicted': 'r_moment_predicted', 'pelvis_load': 'pelvis_load',
             'pelvis_IMUaccX': 'pelvis_acc_x'}
    assert {c: parse_csv_column(c) for c in cases} == cases, 'CSV column mapping broke'
    print('check_exo_log: OK')


def main() -> None:
    parser = argparse.ArgumentParser(description = __doc__, formatter_class = argparse.RawDescriptionHelpFormatter)
    parser.add_argument('paths', nargs = '*', type = Path, help = '.bin or .csv recordings')
    parser.add_argument('--csv', type = Path, help = 'write <dir>/<name>.csv per file, SD field names (never beside the raw file)')
    parser.add_argument('--mat', type = Path, help = 'write <dir>/<name>.mat per file for MATLAB')
    parser.add_argument('--check', action = 'store_true', help = 'run the self-test')
    args = parser.parse_args()
    if args.check:
        check_exo_log()
    for path in args.paths:
        records, n_dropped = read_log(path)
        print(f'\n{path.name}')
        for key, value in summarize_log(records, n_dropped).items():
            print(f'  {key:<34} {value:g}')
        if args.csv is not None:
            write_csv(records, args.csv / f'{path.stem}.csv')
        if args.mat is not None:
            write_mat(records, args.mat / f'{path.stem}.mat', path)
    if not args.check and not args.paths:
        parser.print_help(sys.stderr)


if __name__ == '__main__':
    main()
