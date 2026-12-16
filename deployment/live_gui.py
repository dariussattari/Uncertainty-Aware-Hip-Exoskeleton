"""Laptop GUI for the Jetson's live runtime: what the JME outputs, what is actually commanded, and why (the awareness
layer, the gain, the sign monitor); the model switch, calibration and the output switch.

    .venv/bin/python deployment/live_gui.py           # over the USB-C cable (TCP to the Jetson, live_config.json)
    .venv/bin/python deployment/live_gui.py --ble     # over Bluetooth (the runtime's "link": "ble")
    .venv/bin/python deployment/live_gui.py --replay data/replay/live_sessions/session_<time>.csv \
        [--log live_runtime.log] [--speed 4] [--start 300]   # a Jetson session trace, offline, with its log events
    .venv/bin/python deployment/live_gui.py --sim     # data_processing/python/sim_jetson.py on localhost: an SD log
                                                      # through the runtime, every button live, plus time controls

Connects to ``ble_protocol.DEVICE_NAME`` (``HIP_EXO_JETSON``; the board's own HM-10, ``HIP_EXO_MAIN``, is a separate
link). Plots the last 20 s, three panels, the colours of ``plot_model_output.py --view deployed``:

1-2. the left and right legs (one y scale): the raw JME output (unfiltered, the quantity of the offline p01 figure, one seed), the command
   actually put on the bus and, when the firmware sends feedback, the applied and measured torque: mode 1 the command
   in N m/kg on the JME's axis (the firmware's lab mapping follows), mode 2 the torques in N m on a right axis;
3. u at its window end with the deployed seed's cutoffs, the regime strip, the gain applied, both hip angles.

Above the plots, the calibration banner (``get_calibration_banner``): which calibration the selected model runs on
(``live_inputs.CALIB_KINDS``: power-on zero, standing, standing + per-person IMU) and, in red or amber, why the last
Calibrate was refused or only partly saved (``live_inputs.CALIB_RESULTS``).

Every 0x22 trace row (one per control tick, TCP link) is appended to ``data/replay/live_sessions/gui_<time>.csv`` as it
arrives, and every 0x21 status to ``..._status.csv``. Over Bluetooth only 0x21 arrives: the panels then show the
10 Hz status (filtered JME, command). Model names come from ``live_config.json`` (same order as on the Jetson).
"""
import argparse
import asyncio
import csv
import datetime
import os
from collections import deque
from pathlib import Path
import sys
import threading
import time
import tkinter as tk

from bleak import BleakClient, BleakScanner
from bleak.exc import BleakError
import matplotlib
matplotlib.use('TkAgg')
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / 'deployment'))
sys.path.insert(0, str(REPO / 'data_processing' / 'python'))
import awareness as aw  # noqa: E402
import ble_protocol as bp  # noqa: E402
import live_inputs as li  # noqa: E402
from plot_model_output import HIP_COLORS, INK, MUTED, REGIME_STYLE, STYLE, get_regime_labels  # noqa: E402

HISTORY_S = 20.0
SCAN_TIMEOUT_S = 10.0
RETRY_S = 2.0
TRACE_STALE_S = 2.0                                      # no 0x22 for this long: plot the 0x21 status instead
SESSIONS = REPO / 'data' / 'replay' / 'live_sessions'


def open_log(path: Path, fields: list[str]) -> tuple[object, csv.DictWriter]:
    """A CSV for rows as they arrive (header written now)."""
    fh = path.open('w', newline = '')
    writer = csv.DictWriter(fh, fieldnames = fields)
    writer.writeheader()
    return fh, writer


BANNER_COLORS = {'ok': ('#1f7a3a', 'white'), 'warn': ('#f2a600', 'black'), 'bad': ('#d64545', 'white')}   # bg, fg


def get_calibration_banner(kind: float, result: float, pelvis_model: bool) -> tuple[str, str]:
    """The trace's ``calib_kind`` / ``calib_result`` -> the banner's text and its ``BANNER_COLORS`` level. NaN (a trace
    from before D12): no banner text."""
    text, level = '', 'ok'
    if np.isfinite(kind) and np.isfinite(result):
        kind, result = int(kind), int(result)
        text = f'Calibration status: {li.CALIB_KINDS[kind]}'
        if kind == 0:
            level = 'bad'
            text += ('\nThis pelvis model needs a full Calibrate (standing + IMU): no output until then'
                     if pelvis_model else '\nExo not identified yet (no 0x218 status): no output')
        elif kind == 1:
            level = 'warn'
            text += '\nAssumes the board was powered on standing upright. Calibrate to use the standing angle'
        if result >= li.CALIB_REFUSED:
            level = 'bad'
            text += f'\nLast Calibrate {li.CALIB_RESULTS[result]}  (nothing saved)'
        elif result > li.CALIB_OK:
            level = 'bad' if pelvis_model else 'warn'
            text += f'\nLast Calibrate: standing angle saved, {li.CALIB_RESULTS[result]}. Pelvis models are blocked'
    return text, level


def get_series(rows: list[dict], key: str) -> np.ndarray:
    return np.array([r.get(key, np.nan) for r in rows], dtype = float)


class LiveGui:
    """Tk window plus the link client (TCP or BLE) on an asyncio loop in a background thread."""

    def __init__(self, root: tk.Tk, config: dict, cutoffs: list[float], tcp: tuple[str, int] | None,
                 replay: argparse.Namespace | None = None, sim: bool = False) -> None:
        self.root, self.config, self.cutoffs, self.tcp, self.sim = root, config, cutoffs, tcp, sim
        self.names = [j.get('label', j['name']) for j in config['jmes']]
        self.groups = [j.get('group', '') for j in config['jmes']]
        self.writer: asyncio.StreamWriter | None = None
        self.trace: deque = deque()                                                 # last HISTORY_S of trace rows
        self.status_rows: deque = deque()                                           # last HISTORY_S of 0x21 status
        self.last_trace_s = -np.inf                                                 # time.time() of the last 0x22
        self.lock = threading.Lock()
        self.parser = bp.FrameParser()
        SESSIONS.mkdir(parents = True, exist_ok = True)
        stem = SESSIONS / f'gui_{time.strftime("%Y%m%d_%H%M%S")}'
        logs = (stem.with_suffix('.csv'), stem.with_name(f'{stem.name}_status.csv')) if replay is None \
            else (Path(os.devnull), Path(os.devnull))                               # a replay writes nothing
        self.trace_log = open_log(logs[0], [*bp.TRACE_FIELDS, 'received_s'])
        self.status_log = open_log(logs[1], [*bp.STATUS_FIELDS, 'received_s'])
        self.log_name = stem.name
        self.client: BleakClient | None = None
        self.closing = False
        self.loop = asyncio.new_event_loop()
        threading.Thread(target = self.loop.run_forever, daemon = True).start()
        self.build_window()
        if replay is None:
            asyncio.run_coroutine_threadsafe(self.connect(), self.loop)
        else:
            events = get_replay_events(replay.log, replay.path, self.names) if replay.log else []
            threading.Thread(target = self.run_replay, args = (replay.path, replay.speed, replay.start, events),
                             daemon = True).start()
        self.root.after(200, self.refresh)

    # ------------------------------------------------------------------ replay (its own thread)
    def run_replay(self, path: Path, speed: float, start_s: float, events: list[tuple[float, str]]) -> None:
        """The session trace into the plot history at ``speed`` x real time, from ``start_s`` (tick / 100); each log
        event shows in the info line as its tick passes. Buttons send nothing (not connected)."""
        with path.open() as fh:
            rows = [{k: float(v or 'nan') for k, v in r.items()} for r in csv.DictReader(fh)]   # '' = NaN (pandas)
        rows = [r for r in rows if r['tick'] / 100 >= start_s]
        if not rows:
            raise ValueError(f'{path}: no trace rows after {start_s} s')
        tick0, wall0, pending = rows[0]['tick'], time.time(), [e for e in events if e[0] >= rows[0]['tick']]
        for row in rows:                                                            # paced by the trace's own ticks
            time.sleep(max(0.0, (row['tick'] - tick0) / 100 / speed - (time.time() - wall0)))
            with self.lock:
                self.trace.append(row)
                while (self.trace[-1]['tick'] - self.trace[0]['tick']) / 100 > HISTORY_S:
                    self.trace.popleft()
                self.last_trace_s = time.time()
            passed = [e for e in pending if e[0] <= row['tick']]
            pending = pending[len(passed):]
            if passed:
                self.set_text('  |  '.join(f'replay {e[0] / 100:.0f} s (tick): {e[1]}' for e in passed[-2:]))
        self.set_text(f'replay finished at tick {rows[-1]["tick"]:.0f}')

    # ------------------------------------------------------------------ link (asyncio thread)
    async def connect(self) -> None:
        """Scan and connect; on a drop (e.g. the runtime restarted) or a failed scan, try again after RETRY_S."""
        try:
            await self.connect_once()
        except (BleakError, asyncio.TimeoutError, OSError) as error:
            self.set_text(f'connection failed ({error}); retrying in {RETRY_S:.0f} s')
            self.loop.call_later(RETRY_S, lambda: asyncio.ensure_future(self.connect()))

    def on_disconnect(self, _client: BleakClient) -> None:
        if not self.closing:                                                         # not on window close
            self.set_text(f'disconnected; reconnecting in {RETRY_S:.0f} s')
            self.loop.call_later(RETRY_S, lambda: asyncio.ensure_future(self.connect()))

    async def connect_once(self) -> None:
        if self.tcp is not None:
            await self.connect_tcp()
        else:
            await self.connect_ble()

    async def connect_tcp(self) -> None:
        """Connect over the USB-C network and read status until the runtime closes the link."""
        host, port = self.tcp
        self.set_text(f'connecting to {host}:{port} ...')
        reader, self.writer = await asyncio.wait_for(asyncio.open_connection(host, port), SCAN_TIMEOUT_S)
        self.set_text(f'connected to {host}:{port} (USB-C); logging to {self.log_name}')
        if not self.sim:
            asyncio.ensure_future(self.sync_clock())
        data = await reader.read(4096)
        while data:                                                                 # b'' = runtime closed the link
            self.on_notify(None, bytearray(data))
            data = await reader.read(4096)
        self.writer = None
        self.on_disconnect(None)

    async def sync_clock(self) -> None:
        """Send this laptop's time to the Jetson (no clock battery, no network: it boots at the last time it saved).

        Runs ``clock_sync_command`` + [unix epoch] (ssh to the Jetson's hipexo-clock-set); a failure only shows in the
        status line. The runtime's loop timing is monotonic, so the wall-clock step does not disturb it.
        """
        command = self.config.get('clock_sync_command')
        if command:
            try:
                process = await asyncio.create_subprocess_exec(
                    *command, str(int(time.time())), stdin = asyncio.subprocess.DEVNULL,
                    stdout = asyncio.subprocess.DEVNULL, stderr = asyncio.subprocess.PIPE)
                _, stderr = await asyncio.wait_for(process.communicate(), SCAN_TIMEOUT_S)
                if process.returncode != 0:
                    self.set_text(f'Jetson clock NOT set ({stderr.decode(errors = "replace").strip()[-120:]})')
            except (OSError, asyncio.TimeoutError) as error:
                self.set_text(f'Jetson clock NOT set ({error!r})')

    async def connect_ble(self) -> None:
        self.set_text(f'scanning for {bp.DEVICE_NAME} ...')
        device = await BleakScanner.find_device_by_filter(
            lambda d, adv: bp.DEVICE_NAME in (d.name, adv.local_name) or bp.SERVICE_UUID in adv.service_uuids,
            timeout = SCAN_TIMEOUT_S)
        if device is None:
            raise BleakError(f'{bp.DEVICE_NAME} not found: is live_runtime.py running on the Jetson?')
        self.client = BleakClient(device, disconnected_callback = self.on_disconnect)
        await self.client.connect(timeout = SCAN_TIMEOUT_S)
        await self.client.start_notify(bp.STATUS_UUID, self.on_notify)
        self.set_text(f'connected to {device.name} ({device.address}); status only over BLE; logging to {self.log_name}')

    def on_notify(self, _sender: object, data: bytearray) -> None:
        """Every frame to its CSV as it arrives, and into the plot history."""
        now = time.time()
        frames = [] if self.closing else self.parser.feed(bytes(data))           # the logs are closed on exit
        for frame_id, rows in frames:
            fh, writer = self.trace_log if frame_id == bp.TRACE_ID else self.status_log
            history = self.trace if frame_id == bp.TRACE_ID else self.status_rows
            clock = 'tick' if frame_id == bp.TRACE_ID else 't_s'
            scale = 1.0 / 100 if frame_id == bp.TRACE_ID else 1.0                     # ticks -> s
            with self.lock:
                for row in rows:
                    writer.writerow({**row, 'received_s': now})
                    jump = (frame_id == bp.TRACE_ID and history and np.isfinite(row['stm_time_ms'])
                            and not 0 <= row['stm_time_ms'] - history[-1]['stm_time_ms'] <= 1e3)
                    if jump:                                                        # a seek (sim) or a board restart
                        history.clear()
                    history.append(row)
                while history and (history[-1][clock] - history[0][clock]) * scale > HISTORY_S:
                    history.popleft()
                self.last_trace_s = now if frame_id == bp.TRACE_ID else self.last_trace_s

    async def write(self, packet: bytes) -> None:
        if self.writer is not None:
            self.writer.write(packet)
            await self.writer.drain()
        elif self.client is not None and self.client.is_connected:
            for i in range(0, len(packet), 20):                                     # the HM-10 GUI's chunking
                await self.client.write_gatt_char(bp.COMMAND_UUID, packet[i:i + 20], response = True)
        else:
            self.set_text('not connected: command not sent')

    def send(self, header: int, value: float = 0.0) -> None:
        asyncio.run_coroutine_threadsafe(self.write(bp.pack_command(header, [value])), self.loop)

    # ------------------------------------------------------------------ Tk (main thread)
    def build_window(self) -> None:
        self.root.title('Hip exo: uncertainty-aware controller (Jetson)')
        bar = tk.Frame(self.root)
        bar.pack(side = tk.TOP, fill = tk.X)
        boxes = {'': 'Models (FT = fine-tuned; perturbed IMU = trained across random IMU fits)',
                 'pelvis': 'Pelvis models (need the pelvis IMU connected and calibrated; 0 otherwise)'}
        self.jme_var = tk.IntVar(value = 0)                                         # one choice across both boxes
        for group, title in boxes.items():
            box = tk.LabelFrame(self.root, text = title)
            box.pack(side = tk.TOP, fill = tk.X, padx = 4)
            members = [i for i, g in enumerate(self.groups) if g == group]
            for slot, i in enumerate(members):
                tk.Radiobutton(box, text = self.names[i], variable = self.jme_var, value = i,
                               command = lambda i = i: self.send(bp.SELECT_JME, float(i))).grid(
                    row = slot // 3, column = slot % 3, sticky = 'w', padx = 6)
        tk.Button(bar, text = 'Reset (clear all)', command = self.reset).pack(side = tk.RIGHT, padx = 4)
        self.output_button = tk.Button(bar, text = 'output is off: click to turn ON', command = self.toggle_output)
        self.output_button.pack(side = tk.RIGHT, padx = 4)
        self.default_bg = self.output_button.cget('bg')
        tk.Button(bar, text = 'Calibrate (stand upright and still 5 s)',
                  command = lambda: self.send(bp.CALIBRATE)).pack(side = tk.RIGHT, padx = 4)
        if self.sim:
            self.build_sim_bar()
        modes = tk.LabelFrame(self.root, text = 'Firmware mode and control law (a switch turns the output off; the '
                                                'board follows the mode over CAN while its control switch is OFF)')
        modes.pack(side = tk.TOP, fill = tk.X, padx = 4)
        self.mode_var = tk.IntVar(value = self.config['firmware_mode'])
        for mode, text in ((1, 'mode 1: JME N m/kg -> firmware lab mapping'), (2, 'mode 2: Jetson torque (N m)')):
            tk.Radiobutton(modes, text = text, variable = self.mode_var, value = mode,
                           command = lambda m = mode: self.send(bp.SET_MODE, float(m))).pack(side = tk.LEFT, padx = 6)
        self.law_var = tk.StringVar(value = self.config['control_law'])
        tk.Label(modes, text = '   law (mode 2):').pack(side = tk.LEFT)
        for i, law in enumerate(('nature', 'scirob')):
            tk.Radiobutton(modes, text = law, variable = self.law_var, value = law,
                           command = lambda i = i: self.send(bp.SET_LAW, float(i))).pack(side = tk.LEFT, padx = 4)
        self.apply_var = tk.BooleanVar(value = bool(self.config['apply_uncertainty']))
        tk.Checkbutton(modes, text = 'scale the torque by the uncertainty score (both modes)', variable = self.apply_var,
                       command = lambda: self.send(bp.SET_AWARENESS, float(self.apply_var.get()))
                       ).pack(side = tk.LEFT, padx = 12)
        tk.Label(modes, text = 'weight (kg):').pack(side = tk.LEFT)
        self.mass_var = tk.StringVar(value = f'{self.config["body_mass_kg"] or 0:g}')
        entry = tk.Entry(modes, textvariable = self.mass_var, width = 6)
        entry.pack(side = tk.LEFT)
        entry.bind('<Return>', lambda _event: self.set_mass())
        tk.Button(modes, text = 'Set', command = self.set_mass).pack(side = tk.LEFT, padx = 2)
        self.mass_label = tk.Label(modes, text = 'runtime: ?')                 # what the runtime multiplies by (trace)
        self.mass_label.pack(side = tk.LEFT, padx = 4)
        self.status = tk.Label(self.root, text = '', anchor = 'w', font = ('Helvetica', 14))
        self.status.pack(side = tk.TOP, fill = tk.X, padx = 6)
        self.banner = tk.Label(self.root, text = 'Calibration status: waiting for the runtime', anchor = 'w',
                               justify = tk.LEFT, font = ('Helvetica', 16, 'bold'), padx = 8, pady = 4)
        self.banner.pack(side = tk.TOP, fill = tk.X, padx = 4, pady = 2)
        self.banner.bind('<Configure>', lambda event: self.banner.config(wraplength = max(200, event.width - 20)))
        self.checks = tk.Label(self.root, text = '', anchor = 'w')
        self.checks.pack(side = tk.TOP, fill = tk.X, padx = 6)
        self.info = tk.Label(self.root, text = '', anchor = 'w')
        self.info.pack(side = tk.TOP, fill = tk.X, padx = 6)

        self.fig = Figure(figsize = (11, 9), layout = 'constrained')
        self.ax_l, self.ax_r, self.ax_u = self.fig.subplots(3, 1, sharex = True, height_ratios = (2.0, 2.0, 1.4))
        self.ax_angle = self.ax_u.twinx()
        self.ax_nm = {self.ax_l: self.ax_l.twinx(), self.ax_r: self.ax_r.twinx()}   # mode 2: torques in N m, right
        self.canvas = FigureCanvasTkAgg(self.fig, master = self.root)
        self.canvas.get_tk_widget().pack(side = tk.TOP, fill = tk.BOTH, expand = True)
        self.output_on = False

    def build_sim_bar(self) -> None:
        """sim_jetson.py's time controls: go to a recording time, step +-10 s, pause / play, speed."""
        bar = tk.LabelFrame(self.root, text = 'Simulated Jetson: SD log time (s)')
        bar.pack(side = tk.TOP, fill = tk.X, padx = 4)
        self.seek_var, self.speed_var, self.paused = tk.StringVar(value = '10.5'), tk.StringVar(value = '1'), False
        tk.Entry(bar, textvariable = self.seek_var, width = 8).pack(side = tk.LEFT, padx = 4)
        tk.Button(bar, text = 'Go to', command = lambda: self.seek(float(self.seek_var.get()))).pack(side = tk.LEFT)
        tk.Button(bar, text = '-10 s', command = lambda: self.seek(self.get_recording_s() - 10)).pack(side = tk.LEFT)
        tk.Button(bar, text = '+10 s', command = lambda: self.seek(self.get_recording_s() + 10)).pack(side = tk.LEFT)
        self.pause_button = tk.Button(bar, text = 'Pause', command = self.toggle_pause)
        self.pause_button.pack(side = tk.LEFT, padx = 8)
        tk.Label(bar, text = 'speed x').pack(side = tk.LEFT)
        tk.OptionMenu(bar, self.speed_var, '0.25', '0.5', '1', '2', '4',
                      command = lambda v: self.send(bp.SIM_SPEED, float(v))).pack(side = tk.LEFT)
        tk.Label(bar, text = 'still bouts to calibrate on: HIP006 0-4, 11-15, 398-410 s', fg = MUTED).pack(
            side = tk.LEFT, padx = 8)

    def get_recording_s(self) -> float:
        with self.lock:
            last = self.trace[-1]['stm_time_ms'] / 1e3 if self.trace else 0.0
        return last

    def seek(self, t_s: float) -> None:
        self.send(bp.SIM_SEEK, max(0.0, t_s))
        self.set_text(f'sim: going to {max(0.0, t_s):.1f} s (stream restarts: 3 s until u, the JME window first)')

    def toggle_pause(self) -> None:
        self.paused = not self.paused
        self.send(bp.SIM_PAUSE, float(self.paused))
        self.pause_button.config(text = 'Play' if self.paused else 'Pause')

    def set_text(self, text: str) -> None:
        self.root.after(0, lambda: self.info.config(text = text))

    def reset(self) -> None:
        """Jetson: output off, calibration deleted, every stream emptied. Here: the plots (the logs keep everything)."""
        self.send(bp.RESET)
        with self.lock:
            self.trace.clear()
            self.status_rows.clear()
        self.set_text('reset: Calibrate result deleted (models without a pelvis IMU are back on the power-on zero)')

    def set_mass(self) -> None:
        """The weight box -> SET_MASS (mode 2: N m = N m/kg x mass; the runtime turns the output off). Mode 1's mass is
        the firmware's own weight (lab app), which the Jetson cannot set."""
        lo, hi = bp.MASS_RANGE_KG
        try:
            mass = float(self.mass_var.get())
        except ValueError:
            mass = np.nan
        if lo <= mass <= hi:
            self.send(bp.SET_MASS, mass)
        else:
            self.set_text(f'weight not sent: type a number from {lo:g} to {hi:g} kg')

    def toggle_output(self) -> None:
        self.send(bp.SET_OUTPUT, 0.0 if self.output_on else 1.0)                   # the Jetson's state confirms it

    def get_rows(self) -> tuple[list[dict], bool]:
        """The plot rows: trace rows (with t, t_u in s) while 0x22 arrives, else the 0x21 status mapped onto them."""
        with self.lock:
            trace, status = list(self.trace), list(self.status_rows)
            fresh = self.sim or time.time() - self.last_trace_s < TRACE_STALE_S          # sim: paused keeps the plot
        if fresh and trace:
            on_sd = np.isfinite(trace[-1]['stm_time_ms'])
            for r in trace:
                r['t'] = r['stm_time_ms'] / 1e3 if on_sd else r['tick'] / 100
                r['t_u'] = r['t'] - (r['sample'] - r['decision_end']) / li.RATE_HZ
        else:
            trace = [{'t': r['t_s'], 't_u': r['t_s'], 'u': r['u'], 'regime': r['regime'], 'jme': r['jme'],
                      **{f'{k}_{s}': r[f'{m}_{s}'] for k, m in (('jme_raw', 'moment'), ('cmd', 'sent')) for s in 'lr'}}
                     for r in status]
        return trace, fresh and bool(trace)

    def draw(self, rows: list[dict], from_trace: bool) -> None:
        mode = int(rows[-1].get('firmware_mode', self.config['firmware_mode']))
        jme = int(rows[-1]['jme'])
        entry = self.config['jmes'][jme] if 0 <= jme < len(self.config['jmes']) else {'name': '?'}
        e = STYLE.get(entry['name'])
        t = get_series(rows, 't')
        ax_u = self.ax_u
        for a in (self.ax_l, self.ax_r, ax_u, self.ax_angle, *self.ax_nm.values()):
            a.clear()
        for a in (self.ax_angle, *self.ax_nm.values()):
            a.yaxis.tick_right()                                                    # clear() moves a twin to the left
            a.yaxis.set_label_position('right')
        # mode 1: the command is the low-passed JME (N m/kg), same axis; mode 2: the torques (N m) on their own right
        # axis, so the 20% command is as readable as the JME. One scale per axis across both legs, so they compare.
        torque_keys = ('cmd', 'applied', 'measured')
        jme_bound = max(0.2, 1.1 * np.nanmax(np.abs(np.concatenate(
            [get_series(rows, f'{k}_{s}') for k in ('jme_raw', *(('cmd',) if mode == 1 else ())) for s in 'lr'])),
            initial = 0.0))
        nm_bound = max(1.0, 1.1 * np.nanmax(np.abs(np.concatenate(
            [get_series(rows, f'{k}_{s}') for k in torque_keys for s in 'lr'])), initial = 0.0))
        for ax, s, side in ((self.ax_l, 'l', 'left'), (self.ax_r, 'r', 'right')):
            nm = self.ax_nm[ax]
            nm.set_visible(mode == 2)
            torque_ax = nm if mode == 2 else ax
            ax.plot(t, get_series(rows, f'jme_raw_{s}'), color = e.color if e else '#2a78d6', lw = 1.2,
                    label = 'JME raw output (seed s2), N m/kg' if from_trace else 'JME, 10 Hz low-passed (0x21 status)')
            torque_ax.plot(t, get_series(rows, f'cmd_{s}'), color = INK, lw = 2.0,
                           label = 'command, N m/kg (lab mapping downstream)' if mode == 1 else 'command, N m (right axis)')
            missing = []
            for key, ls, lw in (('applied', ':', 1.4), ('measured', '-', 0.7)):
                y = get_series(rows, f'{key}_{s}')
                if np.isfinite(y).any():
                    torque_ax.plot(t, y, color = INK, ls = ls, lw = lw, label = f'{key} torque, N m (right axis)')
                else:
                    missing.append(key)
            ax.text(0.005, 0.03, f'{" and ".join(missing)} torque: n/a (no firmware feedback)' if missing else '',
                    transform = ax.transAxes, color = MUTED, fontsize = 8)
            ax.axhline(0, color = MUTED, lw = 0.8)
            ax.set_ylim(-jme_bound, jme_bound)
            nm.set_ylim(-nm_bound, nm_bound)                                         # zero lines up with the left axis
            nm.set_ylabel(f'{side} hip torque (N m)', color = INK)
            ax.set_ylabel(f'{side} hip JME (N m/kg)\nflexion positive', color = INK)
            handles = [h for a in (ax, nm) for h in a.get_legend_handles_labels()[0]]
            ax.legend(handles, [h.get_label() for h in handles], loc = 'upper left', fontsize = 8, ncol = 2)
        self.ax_l.set_title(f'{entry.get("label", entry["name"])}  |  firmware mode {mode}', loc = 'left', fontsize = 10)
        ax_u.plot(get_series(rows, 't_u'), get_series(rows, 'u'), color = INK, lw = 1.2, label = 'u (at its window end)')
        for c, regime in zip(self.cutoffs, aw.REGIMES[1:]):
            ax_u.axhline(c, color = REGIME_STYLE[regime][0], ls = '--', lw = 0.9)
        labels, regime_k = get_regime_labels(mode), get_series(rows, 'regime')
        for k, regime in enumerate(aw.REGIMES):
            ax_u.fill_between(t, 1.03, 1.12, where = regime_k == k, color = REGIME_STYLE[regime][0], lw = 0,
                              label = labels[regime])
        if from_trace:
            ax_u.step(t, get_series(rows, 'gain'), where = 'post', color = '#2a78d6', lw = 1.0, label = 'gain applied')
            for i, color in enumerate(HIP_COLORS):
                self.ax_angle.plot(t, get_series(rows, f'hip_flex_{"lr"[i]}'), color = color, lw = 0.9, alpha = 0.8)
        ax_u.set_ylim(0, 1.12)
        ax_u.set_ylabel('u, gain')
        self.ax_angle.set_ylabel('hip flexion (deg)', color = MUTED)
        ax_u.set_zorder(self.ax_angle.get_zorder() + 1)
        ax_u.patch.set_visible(False)
        ax_u.legend(loc = 'upper left', fontsize = 8, ncol = 3)
        on_sd = from_trace and np.isfinite(rows[-1].get('stm_time_ms', np.nan))
        ax_u.set_xlabel('time (s, STM32 recording clock)' if on_sd else 'time (s, Jetson clock)')
        ax_u.set_xlim(max(t[-1] - HISTORY_S, t[0]), t[-1] + 0.1)
        self.canvas.draw_idle()

    def refresh(self) -> None:
        rows, from_trace = self.get_rows()
        if rows:
            self.draw(rows, from_trace)
            self.show_checks(rows[-1], from_trace)
        if rows and from_trace:                                              # the buttons show what the runtime runs
            self.mode_var.set(int(rows[-1]['firmware_mode']))
            self.law_var.set(('nature', 'scirob')[int(rows[-1]['control_law'])])
            if np.isfinite(rows[-1].get('apply_u', np.nan)):                 # traces before 2026-12-11 lack it
                self.apply_var.set(bool(rows[-1]['apply_u']))
            if np.isfinite(rows[-1].get('mass_kg', np.nan)):
                self.mass_label.config(text = f'runtime: {rows[-1]["mass_kg"]:g} kg')
        with self.lock:
            last_status = self.status_rows[-1] if self.status_rows else None
            for fh, _ in (self.trace_log, self.status_log):
                fh.flush()
        if last_status is not None:
            self.show_status(last_status)
        self.root.after(100, self.refresh)

    def show_checks(self, r: dict, from_trace: bool) -> None:
        """The sign monitor and the calibration in use (trace only)."""
        text = 'sign monitor / calibration: n/a (status only)'
        if from_trace:
            check = li.SIGN_CHECKS[int(r['sign_check'])]
            source, mode = r.get('board_source', np.nan), int(r['firmware_mode'])
            board = ('board source: n/a' if not np.isfinite(source) else f'board source {source:.0f} (matches)'
                     if source == mode else f'BOARD ON SOURCE {source:.0f}: switch control OFF so it takes mode {mode}')
            text = (f'sign monitor: {check}{" (walk to confirm; output stays 0 until ok)" if check == "pending" else ""}  |  '
                    f'{board}  |  standing angle L {r["standing_l"]:+.1f} R {r["standing_r"]:+.1f} deg  |  '
                    f'|g| L {r["g_l"]:.2f} R {r["g_r"]:.2f} m/s^2')
        bad = from_trace and (li.SIGN_CHECKS[int(r['sign_check'])] not in ('ok', 'pending')
                              or 'BOARD ON' in text)
        self.checks.config(text = text, fg = '#d64545' if bad else 'black')
        jme = int(r['jme'])
        pelvis = from_trace and 0 <= jme < len(self.config['jmes']) and self.config['jmes'][jme].get('group') == 'pelvis' \
            and self.config['jmes'][jme].get('kind') != 'lab'                       # the Lab Model reads raw frames
        banner, level = get_calibration_banner(r.get('calib_kind', np.nan), r.get('calib_result', np.nan), pelvis)
        if banner:
            self.banner.config(text = banner, bg = BANNER_COLORS[level][0], fg = BANNER_COLORS[level][1])

    def show_status(self, s: dict) -> None:
        state = bp.STATES[int(s['state'])] if 0 <= s['state'] < len(bp.STATES) else '?'
        regime = aw.REGIMES[int(s['regime'])] if s['regime'] >= 0 else 'no decision (exo at 0)'
        jme = int(s['jme'])
        self.output_on = int(s['state']) == 4
        self.output_button.config(text = 'OUTPUT IS ON: click to turn off' if self.output_on
                                  else 'output is off: click to turn ON',
                                  bg = '#d64545' if self.output_on else self.default_bg)
        if self.jme_var.get() != jme:
            self.jme_var.set(jme)                                                   # the Jetson's choice wins
        color = REGIME_STYLE[aw.REGIMES[int(s['regime'])]][0] if s['regime'] >= 0 else 'black'
        self.status.config(text = f'{state}  |  regime: {regime}  |  u = {s["u"]:.2f}  |  model: '
                                  f'{self.names[jme] if 0 <= jme < len(self.names) else jme}  |  late ticks {int(s["late_ticks"])}',
                           fg = color)

    def close(self) -> None:
        self.closing = True
        if self.writer is not None:
            self.loop.call_soon_threadsafe(self.writer.close)
        if self.client is not None and self.client.is_connected:
            asyncio.run_coroutine_threadsafe(self.client.disconnect(), self.loop).result(timeout = 5)
        with self.lock:
            for fh, _ in (self.trace_log, self.status_log):
                fh.close()
        self.root.destroy()


COMMAND_NAMES = {0x10: 'model', 0x11: 'Calibrate', 0x12: 'Output', 0x13: 'Reset', 0x14: 'control law', 0x15: 'firmware mode'}


def get_replay_events(log: Path, session: Path, names: list[str]) -> list[tuple[float, str]]:
    """The runtime log's events of one session as (tick, text). The tick is approximate: (log time - the session's
    start line) x 100, exact while the board streams; ticks pause while inputs are stale, so later events can lead."""
    events, t0 = [], None
    for line in log.read_text(errors = 'replace').splitlines():
        stamp = line[:23]
        if 'session trace: ' in line and line.rstrip().endswith(session.name):
            t0 = datetime.datetime.strptime(stamp, '%Y-%m-%d %H:%M:%S,%f')
        elif t0 is not None and ' start: ' in line:
            break                                                                   # the next runtime start
        elif t0 is not None and (' command 0x' in line or any(k in line for k in (
                'calibration saved', 'calibration refused', 'reset:', 'exo:', 'reopening', 'output refused'))):
            t = (datetime.datetime.strptime(stamp, '%Y-%m-%d %H:%M:%S,%f') - t0).total_seconds()
            text = line[24:].split(' ', 1)[1][:140]
            if ' command 0x' in line:
                header, value = int(line.split('0x')[1][:2], 16), float(line.rsplit(' ', 1)[1])
                text = (f'model -> {names[int(value)]}' if header == 0x10 and 0 <= value < len(names) else
                        f'Output {"ON" if value >= 0.5 else "OFF"}' if header == 0x12 else
                        COMMAND_NAMES.get(header, f'command 0x{header:02x}'))
            events.append((t * 100, text))
    return events


def main() -> None:
    parser = argparse.ArgumentParser(description = 'Live GUI for the Jetson runtime, or a replay of a session trace')
    parser.add_argument('--ble', action = 'store_true', help = 'connect over Bluetooth instead of TCP')
    parser.add_argument('--replay', dest = 'path', type = Path, help = 'a Jetson session_<time>.csv trace to replay')
    parser.add_argument('--log', type = Path, help = 'replay: the runtime log, for the event line')
    parser.add_argument('--speed', type = float, default = 1.0, help = 'replay: x real time')
    parser.add_argument('--start', type = float, default = 0.0, help = 'replay: start at this tick / 100 (s)')
    parser.add_argument('--sim', action = 'store_true', help = 'connect to sim_jetson.py on this laptop')
    args = parser.parse_args()
    config = li.read_config()
    bundle = aw.load_bundle(REPO / 'deployment' / 'artifacts' / f'awareness_s{config["awareness_seed"]}.npz')
    tcp = None if args.ble else ('127.0.0.1' if args.sim else config['tcp_host'], config['tcp_port'])
    root = tk.Tk()
    gui = LiveGui(root, config, list(bundle.cutoffs), tcp, args if args.path else None, args.sim)
    root.protocol('WM_DELETE_WINDOW', gui.close)
    root.lift()                                                     # macOS opens a terminal's Tk window behind it
    root.attributes('-topmost', True)
    root.after(1000, lambda: root.attributes('-topmost', False))
    root.focus_force()
    root.mainloop()


if __name__ == '__main__':
    main()
