"""Laptop GUI for the Jetson's live runtime: what the JME outputs, what is actually commanded, and why (the awareness
layer, the gain, the sign monitor); the model switch, calibration and the output switch.

    .venv/bin/python deployment/live_gui.py           # over the USB-C cable (TCP to the Jetson, live_config.json)
    .venv/bin/python deployment/live_gui.py --ble     # over Bluetooth (the runtime's "link": "ble")

Connects to ``ble_protocol.DEVICE_NAME`` (``HIP_EXO_JETSON``; the board's own HM-10, ``HIP_EXO_MAIN``, is a separate
link). Plots the last 20 s, three panels, the colours of ``plot_model_output.py --view deployed``:

1-2. the left and right legs (one y scale): the raw JME output (unfiltered, the quantity of the offline p01 figure, one seed), the command
   actually put on the bus (mode 1: N m/kg, the firmware's lab mapping follows; mode 2: N m / body mass) and, when the
   firmware sends feedback, the applied and measured torque / mass;
3. u at its window end with the deployed seed's cutoffs, the regime strip, the gain applied, both hip angles.

Every 0x22 trace row (one per control tick, TCP link) is appended to ``data/replay/live_sessions/gui_<time>.csv`` as it
arrives, and every 0x21 status to ``..._status.csv``. Over Bluetooth only 0x21 arrives: the panels then show the
10 Hz status (filtered JME, command). Model names come from ``live_config.json`` (same order as on the Jetson).
"""
import asyncio
import csv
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


def get_series(rows: list[dict], key: str) -> np.ndarray:
    return np.array([r.get(key, np.nan) for r in rows], dtype = float)


class LiveGui:
    """Tk window plus the link client (TCP or BLE) on an asyncio loop in a background thread."""

    def __init__(self, root: tk.Tk, config: dict, cutoffs: list[float], tcp: tuple[str, int] | None) -> None:
        self.root, self.config, self.cutoffs, self.tcp = root, config, cutoffs, tcp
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
        self.trace_log = open_log(stem.with_suffix('.csv'), [*bp.TRACE_FIELDS, 'received_s'])
        self.status_log = open_log(stem.with_name(f'{stem.name}_status.csv'), [*bp.STATUS_FIELDS, 'received_s'])
        self.log_name = stem.name
        self.client: BleakClient | None = None
        self.closing = False
        self.loop = asyncio.new_event_loop()
        threading.Thread(target = self.loop.run_forever, daemon = True).start()
        self.build_window()
        asyncio.run_coroutine_threadsafe(self.connect(), self.loop)
        self.root.after(200, self.refresh)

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
        data = await reader.read(4096)
        while data:                                                                 # b'' = runtime closed the link
            self.on_notify(None, bytearray(data))
            data = await reader.read(4096)
        self.writer = None
        self.on_disconnect(None)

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
        self.output_button = tk.Button(bar, text = 'Output ON', command = self.toggle_output)
        self.output_button.pack(side = tk.RIGHT, padx = 4)
        self.default_bg = self.output_button.cget('bg')
        tk.Button(bar, text = 'Calibrate (stand still 5 s)',
                  command = lambda: self.send(bp.CALIBRATE)).pack(side = tk.RIGHT, padx = 4)
        self.status = tk.Label(self.root, text = '', anchor = 'w', font = ('Helvetica', 14))
        self.status.pack(side = tk.TOP, fill = tk.X, padx = 6)
        self.checks = tk.Label(self.root, text = '', anchor = 'w')
        self.checks.pack(side = tk.TOP, fill = tk.X, padx = 6)
        self.info = tk.Label(self.root, text = '', anchor = 'w')
        self.info.pack(side = tk.TOP, fill = tk.X, padx = 6)

        self.fig = Figure(figsize = (11, 9), layout = 'constrained')
        self.ax_l, self.ax_r, self.ax_u = self.fig.subplots(3, 1, sharex = True, height_ratios = (2.0, 2.0, 1.4))
        self.ax_angle = self.ax_u.twinx()
        self.canvas = FigureCanvasTkAgg(self.fig, master = self.root)
        self.canvas.get_tk_widget().pack(side = tk.TOP, fill = tk.BOTH, expand = True)
        self.output_on = False

    def set_text(self, text: str) -> None:
        self.root.after(0, lambda: self.info.config(text = text))

    def reset(self) -> None:
        """Jetson: output off, calibration deleted, every stream emptied. Here: the plots (the logs keep everything)."""
        self.send(bp.RESET)
        with self.lock:
            self.trace.clear()
            self.status_rows.clear()
        self.set_text('reset: calibrate again before output')

    def toggle_output(self) -> None:
        self.send(bp.SET_OUTPUT, 0.0 if self.output_on else 1.0)                   # the Jetson's state confirms it

    def get_rows(self) -> tuple[list[dict], bool]:
        """The plot rows: trace rows (with t, t_u in s) while 0x22 arrives, else the 0x21 status mapped onto them."""
        with self.lock:
            trace, status, fresh = list(self.trace), list(self.status_rows), time.time() - self.last_trace_s < TRACE_STALE_S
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
        mass = (self.config['body_mass_kg'] or np.nan) if mode == 2 else 1.0
        jme = int(rows[-1]['jme'])
        entry = self.config['jmes'][jme] if 0 <= jme < len(self.config['jmes']) else {'name': '?'}
        e = STYLE.get(entry['name'])
        t = get_series(rows, 't')
        ax_u = self.ax_u
        for a in (self.ax_l, self.ax_r, ax_u, self.ax_angle):
            a.clear()
        self.ax_angle.yaxis.tick_right()                                            # clear() moves a twin to the left
        self.ax_angle.yaxis.set_label_position('right')
        values = np.concatenate([get_series(rows, f'{k}_{s}') for k in ('jme_raw', 'cmd') for s in 'lr'])
        bound = max(0.2, 1.1 * np.nanmax(np.abs(values), initial = 0.0))      # one scale for both legs, so they compare
        for ax, s, side in ((self.ax_l, 'l', 'left'), (self.ax_r, 'r', 'right')):
            ax.plot(t, get_series(rows, f'jme_raw_{s}'), color = e.color if e else '#2a78d6', lw = 1.2,
                    label = 'JME raw output (seed s2)' if from_trace else 'JME, 10 Hz low-passed (0x21 status)')
            ax.plot(t, get_series(rows, f'cmd_{s}') / mass, color = INK, lw = 2.0,
                    label = 'command (lab mapping downstream)' if mode == 1 else 'command / body mass')
            missing = []
            for key, ls, lw in (('applied', ':', 1.4), ('measured', '-', 0.7)):
                y = get_series(rows, f'{key}_{s}') / mass
                if np.isfinite(y).any():
                    ax.plot(t, y, color = INK, ls = ls, lw = lw, label = f'{key} torque / mass')
                else:
                    missing.append(key)
            ax.text(0.005, 0.03, f'{" and ".join(missing)} torque: n/a (no firmware feedback)' if missing else '',
                    transform = ax.transAxes, color = MUTED, fontsize = 8)
            ax.axhline(0, color = MUTED, lw = 0.8)
            ax.set_ylim(-bound, bound)
            ax.set_ylabel(f'{side} hip (N m/kg)\nflexion positive', color = INK)
            ax.legend(loc = 'upper left', fontsize = 8, ncol = 2)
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
            text = (f'sign monitor: {check}{" (walk to confirm; output stays 0 until ok)" if check == "pending" else ""}  |  '
                    f'standing angle L {r["standing_l"]:+.1f} R {r["standing_r"]:+.1f} deg  |  '
                    f'|g| L {r["g_l"]:.2f} R {r["g_r"]:.2f} m/s^2')
        bad = from_trace and li.SIGN_CHECKS[int(r['sign_check'])] not in ('ok', 'pending')
        self.checks.config(text = text, fg = '#d64545' if bad else 'black')

    def show_status(self, s: dict) -> None:
        state = bp.STATES[int(s['state'])] if 0 <= s['state'] < len(bp.STATES) else '?'
        regime = aw.REGIMES[int(s['regime'])] if s['regime'] >= 0 else 'no decision (exo at 0)'
        jme = int(s['jme'])
        self.output_on = int(s['state']) == 4
        self.output_button.config(text = 'Output OFF' if self.output_on else 'Output ON',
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


def main() -> None:
    config = li.read_config()
    bundle = aw.load_bundle(REPO / 'deployment' / 'artifacts' / f'awareness_s{config["awareness_seed"]}.npz')
    tcp = None if '--ble' in sys.argv[1:] else (config['tcp_host'], config['tcp_port'])
    root = tk.Tk()
    gui = LiveGui(root, config, list(bundle.cutoffs), tcp)
    root.protocol('WM_DELETE_WINDOW', gui.close)
    root.mainloop()


if __name__ == '__main__':
    main()
