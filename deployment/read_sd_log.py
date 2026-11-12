"""Read the STM32's SD-card logs (`hipNNN.bin`) and check them right after a trial.

Firmware: HipExoController `main.c`. Every 10 ms (100 Hz) once start-up calibration is done, the MCU copies `TxData`
into `paddedTxData` = 0xAA 0xAA | N little-endian float32 | 0xBB 0xBB and appends it to the open file. Two layouts
exist (`globals.h`), told apart by the record spacing:
- 160 bytes, 39 floats (commits 61d53e8..7b6d329, Sep-Nov 2025; what the lab exo ran on 2026-11-05): timeMsec,
  rightLeg, leftLeg; LegData has no momentPredicted, and there is no pelvis IMU.
- 208 bytes, 51 floats (7ae7593 onward, Jul 2026): LegData adds momentPredicted, TxData adds pelvisImu.
Units are the firmware's own (motor Position/Speed as the AK80 driver reports them, right Position sign-flipped in
`can_rx_callback.c`; IMU as the IMUs send them); conversion to model inputs belongs to the replay converter.

    python deployment/read_sd_log.py /Volumes/SD/hip003.bin            # summary + checks
    python deployment/read_sd_log.py /Volumes/SD/*.bin --csv data/exo_walk/2026-11-05
    python deployment/read_sd_log.py data/exo_walk/<date>/raw/HIP014.bin --mat data/exo_walk/<date>   # for MATLAB
    python deployment/read_sd_log.py --check                           # self-test on a synthetic file
"""
import argparse
import sys
import tempfile
from pathlib import Path

import numpy as np
import numpy.typing as npt

MOTOR_FIELDS = ["pos", "speed", "current", "temp"]
IMU_FIELDS = ["load", "roll", "pitch", "yaw", "acc_x", "acc_y", "acc_z", "gyro_x", "gyro_y", "gyro_z"]
LEG_EXTRA = ["gait_cycle", "torque_desired", "torque_measured", "motor_command", "trailing_limb_angle"]


def build_field_names(with_jetson: bool) -> list[str]:
    """Column names in TxData memory order: 39 floats (Sep-Nov 2025 firmware) or 51 (Jul 2026 onward)."""
    leg = ([f"motor_{f}" for f in MOTOR_FIELDS] + [f"imu_{f}" for f in IMU_FIELDS] + LEG_EXTRA
           + (["moment_predicted"] if with_jetson else []))
    names = (["time_ms"] + [f"r_{f}" for f in leg] + [f"l_{f}" for f in leg]
             + ([f"pelvis_{f}" for f in IMU_FIELDS] if with_jetson else []))
    return names


def build_record_dtype(fields: list[str]) -> np.dtype:
    """Sync bytes around the packed float32 payload."""
    return np.dtype([("head", "u1", 2)] + [(name, "<f4") for name in fields] + [("foot", "u1", 2)])


LAYOUTS = {dtype.itemsize: (fields, dtype) for fields, dtype in
           [(f, build_record_dtype(f)) for f in (build_field_names(False), build_field_names(True))]}
assert sorted(LAYOUTS) == [160, 208], "TxData layout changed: update build_field_names from globals.h"
PERIOD_MS = 10.0


def resolve_layout(raw: npt.NDArray[np.uint8]) -> tuple[list[str], np.dtype]:
    """Pick the layout whose record spacing frames most records (0xAA 0xAA head, 0xBB 0xBB foot).

    By majority rather than the first records, so a file with a damaged start (e.g. one rebuilt from raw clusters)
    still parses.
    """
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
    """Parse one hipNNN.bin into a structured array (N,), dropping records with bad sync bytes.

    Returns the records and how many were dropped. A file cut mid-block leaves a partial trailing record; ignored.
    """
    raw = np.frombuffer(path.read_bytes(), dtype = np.uint8)
    _, dtype = resolve_layout(raw)
    n_records = raw.size // dtype.itemsize
    records = raw[: n_records * dtype.itemsize].view(dtype)  # (bytes,) -> (N,)
    in_sync = (records["head"] == 0xAA).all(axis = 1) & (records["foot"] == 0xBB).all(axis = 1)
    return records[in_sync], int(np.sum(~in_sync))


def summarize_log(records: npt.NDArray[np.void], n_dropped: int) -> dict[str, float]:
    """Checks that matter before replay: sync, timing gaps, non-finite values, frozen sensors."""
    t_ms = records["time_ms"].astype(np.float64)
    dt_ms = np.diff(t_ms)
    fields = [name for name in records.dtype.names if name not in ("head", "foot")]
    values = np.stack([records[name] for name in fields[1:]], axis = 1)  # (N, 38 or 50)
    watched = ["l_motor_pos", "r_motor_pos", "l_imu_gyro_x", "r_imu_gyro_x", "l_imu_load", "pelvis_gyro_x"]
    frozen = {name: float(np.mean(np.diff(records[name]) == 0)) for name in watched if name in fields}
    span = {f"range_{name}": float(np.ptp(records[name])) for name in ["l_motor_pos", "r_motor_pos"]}
    summary = {
        "floats_per_record": float(len(fields)),
        "records": float(records.size),
        "dropped_bad_sync": float(n_dropped),
        "duration_s": float((t_ms[-1] - t_ms[0]) / 1e3) if records.size else 0.0,
        "gaps_over_10ms": float(np.sum(dt_ms > PERIOD_MS + 0.5)),
        "missing_samples": float(np.sum(np.maximum(np.round(dt_ms / PERIOD_MS) - 1, 0))),
        "nonfinite_values": float(np.sum(~np.isfinite(values))),
        "peak_abs_torque_measured_nm": float(np.nanmax(np.abs(np.concatenate(
            [records["l_torque_measured"], records["r_torque_measured"]])))) if records.size else 0.0,
        "max_motor_temp": float(np.nanmax(np.concatenate(
            [records["l_motor_temp"], records["r_motor_temp"]]))) if records.size else 0.0,
    }
    summary.update(span)
    summary.update({f"frozen_frac_{k}": v for k, v in frozen.items()})
    return summary


def write_csv(records: npt.NDArray[np.void], out_path: Path) -> None:
    """One row per 10 ms tick, firmware units; raw .bin stays untouched."""
    fields = [name for name in records.dtype.names if name not in ("head", "foot")]
    table = np.stack([records[name] for name in fields], axis = 1)  # (N, 39 or 51)
    out_path.parent.mkdir(parents = True, exist_ok = True)
    np.savetxt(out_path, table, delimiter = ",", header = ",".join(fields), comments = "", fmt = "%.7g")


def write_mat(records: npt.NDArray[np.void], out_path: Path, source: Path) -> None:
    """MATLAB file: one (N, 1) double column per firmware field, firmware units, named as the CSV header; plus ``t_s``
    (time_ms / 1000, seconds after power-on), ``fields`` (memory order) and ``source`` / ``n_floats``."""
    from scipy.io import savemat
    fields = [name for name in records.dtype.names if name not in ("head", "foot")]
    data = {name: records[name].astype(np.float64)[:, None] for name in fields}           # (N, 1) each
    data.update(t_s = data["time_ms"] / 1e3, fields = np.array(fields, dtype = object), source = source.name,
                n_floats = len(fields))
    out_path.parent.mkdir(parents = True, exist_ok = True)
    savemat(out_path, data, do_compression = True)


def check_read_sd_log() -> None:
    """Per layout: 4 records, one corrupted, a truncated tail; the layout is detected and a 20 ms gap counted."""
    for size, (_, dtype) in LAYOUTS.items():
        good = np.zeros(4, dtype = dtype)
        good["head"], good["foot"] = 0xAA, 0xBB
        good["time_ms"] = [5000, 5010, 5030, 5040]
        good["l_imu_gyro_x"] = [1.5, -2.0, 3.25, 0.0]
        good["foot"][2] = 0  # corrupted record (head kept so layout detection still sees 3 sync marks)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "hip000.bin"
            path.write_bytes(good.tobytes() + b"\xaa\xaa\x00")
            records, n_dropped = read_sd_log(path)
            summary = summarize_log(records, n_dropped)
        assert records.dtype.itemsize == size
        np.testing.assert_allclose(records["time_ms"], [5000, 5010, 5040])
        np.testing.assert_allclose(records["l_imu_gyro_x"], [1.5, -2.0, 0.0])
        assert summary["dropped_bad_sync"] == 1 and summary["missing_samples"] == 2, summary
    print("check_read_sd_log: OK")


def main() -> None:
    parser = argparse.ArgumentParser(description = __doc__, formatter_class = argparse.RawDescriptionHelpFormatter)
    parser.add_argument("paths", nargs = "*", type = Path)
    parser.add_argument("--csv", type = Path, help = "write <dir>/<name>.csv per file (never beside the raw .bin)")
    parser.add_argument("--mat", type = Path, help = "write <dir>/<name>.mat per file for MATLAB (never beside the raw .bin)")
    parser.add_argument("--check", action = "store_true", help = "run the self-test")
    args = parser.parse_args()
    if args.check:
        check_read_sd_log()
    for path in args.paths:
        records, n_dropped = read_sd_log(path)
        summary = summarize_log(records, n_dropped)
        print(f"\n{path.name}")
        for key, value in summary.items():
            print(f"  {key:<34} {value:g}")
        if args.csv is not None:
            write_csv(records, args.csv / f"{path.stem}.csv")
        if args.mat is not None:
            write_mat(records, args.mat / f"{path.stem}.mat", path)
    if not args.check and not args.paths:
        parser.print_help(sys.stderr)


if __name__ == "__main__":
    main()
