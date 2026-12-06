"""Laptop GUI for the Jetson's live runtime over Bluetooth LE: the awareness layer's output live, the model switch,
calibration and the output switch.

    .venv/bin/python deployment/live_gui.py           # over the USB-C cable (TCP to the Jetson, live_config.json)
    .venv/bin/python deployment/live_gui.py --ble     # over Bluetooth (the runtime's "link": "ble")

Connects to ``ble_protocol.DEVICE_NAME`` (``HIP_EXO_JETSON``; the board's own HM-10, ``HIP_EXO_MAIN``, is a separate
link). Plots the last 20 s of u with the deployed seed's cutoffs, the regime probabilities, and per leg the selected
model's moment next to what was sent after the cutoff (N m/kg, flexion-positive). Model names come from
``live_config.json`` (same order as on the Jetson). "Save CSV" writes everything received since the start.
"""
import asyncio
import csv
from collections import deque
import json
from pathlib import Path
import sys
import threading
import time
import tkinter as tk
from tkinter import filedialog

from bleak import BleakClient, BleakScanner
from bleak.exc import BleakError
import matplotlib
matplotlib.use('TkAgg')
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import awareness as aw  # noqa: E402
import ble_protocol as bp  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
HISTORY_S = 20.0
SCAN_TIMEOUT_S = 10.0
RETRY_S = 2.0
REGIME_COLORS = ('#1baf7a', '#e8a33d', '#d64545')        # ID-safe, OOD-safe, OOD-dangerous


class LiveGui:
    """Tk window plus the link client (TCP or BLE) on an asyncio loop in a background thread."""

    def __init__(self, root: tk.Tk, names: list[str], groups: list[str], cutoffs: list[float],
                 tcp: tuple[str, int] | None) -> None:
        self.root, self.names, self.groups, self.cutoffs, self.tcp = root, names, groups, cutoffs, tcp
        self.writer: asyncio.StreamWriter | None = None
        self.rows: list[dict] = []                                                  # everything, for Save CSV
        self.recent: deque = deque()                                                # last HISTORY_S for the plots
        self.lock = threading.Lock()
        self.parser = bp.StatusParser()
        self.client: BleakClient | None = None
        self.closing = False
        self.loop = asyncio.new_event_loop()
        threading.Thread(target = self.loop.run_forever, daemon = True).start()
        self.build_window()
        asyncio.run_coroutine_threadsafe(self.connect(), self.loop)
        self.root.after(200, self.refresh)

    # ------------------------------------------------------------------ BLE (asyncio thread)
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
        self.set_text(f'connected to {host}:{port} (USB-C)')
        data = await reader.read(1024)
        while data:                                                                 # b'' = runtime closed the link
            self.on_notify(None, bytearray(data))
            data = await reader.read(1024)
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
        self.set_text(f'connected to {device.name} ({device.address})')

    def on_notify(self, _sender: object, data: bytearray) -> None:
        for status in self.parser.feed(bytes(data)):
            status['received_s'] = time.time()
            with self.lock:
                self.rows.append(status)
                self.recent.append(status)
                while self.recent and status['t_s'] - self.recent[0]['t_s'] > HISTORY_S:
                    self.recent.popleft()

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
        tk.Button(bar, text = 'Save CSV', command = self.save_csv).pack(side = tk.RIGHT, padx = 4)
        tk.Button(bar, text = 'Reset (clear all)', command = self.reset).pack(side = tk.RIGHT, padx = 4)
        self.output_button = tk.Button(bar, text = 'Output ON', command = self.toggle_output)
        self.output_button.pack(side = tk.RIGHT, padx = 4)
        self.default_bg = self.output_button.cget('bg')
        tk.Button(bar, text = 'Calibrate (stand still 5 s)',
                  command = lambda: self.send(bp.CALIBRATE)).pack(side = tk.RIGHT, padx = 4)
        self.status = tk.Label(self.root, text = '', anchor = 'w', font = ('Helvetica', 14))
        self.status.pack(side = tk.TOP, fill = tk.X, padx = 6)
        self.info = tk.Label(self.root, text = '', anchor = 'w')
        self.info.pack(side = tk.TOP, fill = tk.X, padx = 6)

        self.fig = Figure(figsize = (11, 7), layout = 'constrained')
        ax_u, ax_p, ax_l, ax_r = self.fig.subplots(4, 1, sharex = True)
        ax_u.set_ylabel('u')
        ax_u.set_ylim(-0.05, 1.05)
        for c in self.cutoffs:
            ax_u.axhline(c, color = '0.5', ls = '--', lw = 1)
        self.u_line, = ax_u.plot([], [], color = 'k')
        ax_p.set_ylabel('p(regime)')
        ax_p.set_ylim(-0.05, 1.05)
        self.p_lines = [ax_p.plot([], [], color = c, label = r)[0] for c, r in zip(REGIME_COLORS, aw.REGIMES)]
        ax_p.legend(loc = 'upper left', fontsize = 8, ncol = 3)
        self.m_lines = []
        for ax, leg in ((ax_l, 'l'), (ax_r, 'r')):
            ax.set_ylabel(f'{"left" if leg == "l" else "right"} N m/kg')
            self.m_lines.append((ax, ax.plot([], [], color = '#2a78d6', label = 'model')[0],
                                 ax.plot([], [], color = 'k', lw = 2, label = 'sent')[0], leg))
            ax.axhline(0, color = '0.7', lw = 0.8)
        ax_l.legend(loc = 'upper left', fontsize = 8, ncol = 2)
        ax_r.set_xlabel('time on the Jetson (s)')
        self.axes = (ax_u, ax_p, ax_l, ax_r)
        self.canvas = FigureCanvasTkAgg(self.fig, master = self.root)
        self.canvas.get_tk_widget().pack(side = tk.TOP, fill = tk.BOTH, expand = True)
        self.output_on = False

    def set_text(self, text: str) -> None:
        self.root.after(0, lambda: self.info.config(text = text))

    def reset(self) -> None:
        """Jetson: output off, calibration deleted, every stream emptied. Here: the plots and the CSV buffer."""
        self.send(bp.RESET)
        with self.lock:
            self.rows.clear()
            self.recent.clear()
        self.set_text('reset: calibrate again before output')

    def toggle_output(self) -> None:
        self.send(bp.SET_OUTPUT, 0.0 if self.output_on else 1.0)                   # the Jetson's state confirms it

    def refresh(self) -> None:
        with self.lock:
            recent = list(self.recent)
        if recent:
            last = recent[-1]
            t = np.array([r['t_s'] for r in recent])
            self.u_line.set_data(t, [r['u'] for r in recent])
            for line, key in zip(self.p_lines, ('p_id', 'p_safe', 'p_danger')):
                line.set_data(t, [r[key] for r in recent])
            for ax, model, sent, leg in self.m_lines:
                model.set_data(t, [r[f'moment_{leg}'] for r in recent])
                sent.set_data(t, [r[f'sent_{leg}'] for r in recent])
                values = [r[f'moment_{leg}'] for r in recent] + [r[f'sent_{leg}'] for r in recent]
                bound = max(0.2, 1.1 * np.nanmax(np.abs(values)))
                ax.set_ylim(-bound, bound)
            self.axes[0].set_xlim(max(t[-1] - HISTORY_S, t[0]), t[-1] + 0.1)
            self.canvas.draw_idle()
            self.show_status(last)
        self.root.after(100, self.refresh)

    def show_status(self, s: dict) -> None:
        state = bp.STATES[int(s['state'])] if 0 <= s['state'] < len(bp.STATES) else '?'
        regime = aw.REGIMES[int(s['regime'])] if s['regime'] >= 0 else 'no decision (exo at 0)'
        jme = int(s['jme'])
        self.output_on = int(s['state']) == 4
        self.output_button.config(text = 'Output OFF' if self.output_on else 'Output ON',
                                  bg = '#d64545' if self.output_on else self.default_bg)
        if self.jme_var.get() != jme:
            self.jme_var.set(jme)                                                   # the Jetson's choice wins
        color = REGIME_COLORS[int(s['regime'])] if s['regime'] >= 0 else '0.4'
        self.status.config(text = f'{state}  |  regime: {regime}  |  u = {s["u"]:.2f}  |  model: '
                                  f'{self.names[jme] if 0 <= jme < len(self.names) else jme}  |  late ticks {int(s["late_ticks"])}',
                           fg = color if isinstance(color, str) and color.startswith('#') else 'black')

    def save_csv(self) -> None:
        with self.lock:
            rows = list(self.rows)
        path = filedialog.asksaveasfilename(defaultextension = '.csv', initialfile = f'live_{time.strftime("%Y%m%d_%H%M%S")}.csv')
        if rows and path:
            with open(path, 'w', newline = '') as fh:
                writer = csv.DictWriter(fh, fieldnames = list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            self.set_text(f'saved {len(rows)} rows to {path}')

    def close(self) -> None:
        self.closing = True
        if self.writer is not None:
            self.loop.call_soon_threadsafe(self.writer.close)
        if self.client is not None and self.client.is_connected:
            asyncio.run_coroutine_threadsafe(self.client.disconnect(), self.loop).result(timeout = 5)
        self.root.destroy()


def main() -> None:
    config = json.loads((REPO / 'deployment' / 'live_config.json').read_text())
    bundle = aw.load_bundle(REPO / 'deployment' / 'artifacts' / f'awareness_s{config["awareness_seed"]}.npz')
    tcp = None if '--ble' in sys.argv[1:] else (config['tcp_host'], config['tcp_port'])
    root = tk.Tk()
    gui = LiveGui(root, [j.get('label', j['name']) for j in config['jmes']], [j.get('group', '') for j in config['jmes']],
                  list(bundle.cutoffs), tcp)
    root.protocol('WM_DELETE_WINDOW', gui.close)
    root.mainloop()


if __name__ == '__main__':
    main()
