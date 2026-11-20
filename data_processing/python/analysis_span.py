"""Which part of a recording the models run on: the requested span, moved to the nearest stretch without recording gaps,
or, with ``--interactive``, the calibration windows and the span drawn by hand on the whole recording.

Continuous means no sample was interpolated over a recording gap (``exo_log.get_uniform``'s ``filled``: lost SD
records, or the time jumps between sessions in Jae's CSVs), from ``lookback_s`` before the span's start to its end: a
model's first window in the span reaches back that far (awareness: 3 s window + 0.5 s causal median; JMEs: 1.245 s).
Frozen or dead sensors are not gaps and are not detected here.

Among all gap-free spans of the requested length, the one whose centre is closest to the requested centre wins.
"""
import numpy as np
import numpy.typing as npt
import matplotlib.pyplot as plt
from matplotlib.widgets import SpanSelector

QUICK_LOOK_S = 20.0                                       # the interactive picker's first span when none is given
INK_RUN = '#2b2b29'                                       # the bar marking the span that will run
WINDOWS = {'stand': ('#1baf7a', 'still bout (IMU gravity up)'),             # key 1
           'walk': ('#eda100', 'walk (thigh IMU heading)'),                 # key 2
           'span': ('#7a4fd0', 'analysis span')}                            # key 3


def get_requested_span(t: npt.NDArray, middle_s: float | None, span_s: list[float] | None) -> tuple[float, float] | None:
    """(start, end) s from ``--span`` or ``--middle``, or None for the whole recording."""
    out = None
    if span_s is not None:
        out = (float(span_s[0]), float(span_s[1]))
    elif middle_s is not None:
        mid = (t[0] + t[-1]) / 2
        out = (mid - middle_s / 2, mid + middle_s / 2)
    if out is not None and not out[0] < out[1]:
        raise ValueError(f'the span must end after it starts, got {out[0]:.1f}-{out[1]:.1f} s')
    return out


def get_gap_free_runs(t: npt.NDArray, filled: npt.NDArray[np.bool_]) -> list[tuple[float, float]]:
    """(start, end) s of every stretch without filled samples."""
    edges = np.flatnonzero(np.diff(np.r_[0, (~filled).astype(int), 0]))                # (2R,) starts, ends (exclusive)
    return [(float(t[a]), float(t[b - 1])) for a, b in zip(edges[0::2], edges[1::2])]


def find_continuous_span(t: npt.NDArray, filled: npt.NDArray[np.bool_], start_s: float, end_s: float,
                         lookback_s: float) -> tuple[float, float]:
    """The span as long as ``start_s``-``end_s``, gap-free from ``lookback_s`` before its start to its end, whose centre
    is closest to the requested centre. t (N,) s on a uniform grid, filled (N,)."""
    dt = t[1] - t[0]
    n_span = int(round((end_s - start_s) / dt)) + 1                                    # samples in the span
    n_back = int(np.ceil(lookback_s / dt - 1e-9))                                     # 3.5 / 0.005 is not exactly 700
    need = n_back + n_span
    bad = np.r_[0, np.cumsum(filled)]                                                  # (N + 1,) gaps before each sample
    first = np.arange(max(0, len(t) - need + 1))                                       # first sample of the history
    clean = (bad[first + need] - bad[first]) == 0
    if not clean.any():
        longest = max((b - a for a, b in get_gap_free_runs(t, filled)), default = 0.0)
        raise ValueError(f'no gap-free {end_s - start_s:.1f} s span (plus {lookback_s:.1f} s of history) in this recording; '
                         f'the longest gap-free stretch is {longest:.1f} s. Ask for a shorter span or pass --allow-gaps')
    starts = first[clean] + n_back                                                     # span start indices
    centres = t[starts] + (n_span - 1) * dt / 2
    best = starts[np.argmin(np.abs(centres - (start_s + end_s) / 2))]
    return float(t[best]), float(t[best + n_span - 1])


def select_windows(t: npt.NDArray, flexion_deg: npt.NDArray, gyro_dps: npt.NDArray, filled: npt.NDArray[np.bool_],
                   windows: dict[str, tuple[float, float] | None], lookback_s: float, title: str) -> dict[str, tuple[float, float]]:
    """The whole recording, before any calibration: hip angles (n, 2) flexion-up and thigh rotation speed (n, 2) deg/s,
    recording gaps shaded. Press 1 / 2 / 3 to pick which window the next drag sets (``WINDOWS``), drag on the top panel;
    zoom and pan with the toolbar. Enter (or closing the window) runs once all three are set; x cancels. ``windows``
    holds the starting guesses (None = not found); the analysis span shows, live, the gap-free span that will run."""
    fig, axes = plt.subplots(2, 1, sharex = True, figsize = (15, 7), gridspec_kw = {'height_ratios': [3, 1.3]})
    if 'agg' in plt.get_backend().lower():
        plt.close(fig)
        raise RuntimeError(f'--interactive needs a window, but matplotlib is on the {plt.get_backend()} backend (no display?)')
    for leg, (name, color) in enumerate((('left', '#2a78d6'), ('right', '#eb6834'))):
        axes[0].plot(t, flexion_deg[:, leg], color = color, lw = 0.7, label = f'{name} hip flexion')
        axes[1].plot(t, gyro_dps[:, leg], color = color, lw = 0.7, label = f'{name} thigh rotation speed')
    for ax in axes:
        ax.fill_between(t, 0, 1, where = filled, transform = ax.get_xaxis_transform(), color = '#d03b3b', alpha = 0.35,
                        lw = 0, label = 'recording gap')
    axes[0].set_ylabel('hip flexion (deg, as recorded)')
    axes[1].set_ylabel('|thigh gyro| (deg/s)')
    axes[1].set_xlabel('time (s, recording clock)')
    axes[0].legend(loc = 'upper right', fontsize = 8, ncols = 3)
    axes[0].set_xlim(t[0], t[-1])
    state = {'windows': dict(windows), 'patches': {k: [] for k in WINDOWS}, 'run': [], 'cancelled': False,
             'active': next((k for k in WINDOWS if windows.get(k) is None), 'span')}

    def get_run() -> tuple[tuple[float, float] | None, str]:
        span = state['windows'].get('span')
        out = (None, 'not set')
        if span is not None:
            try:
                run = find_continuous_span(t, filled, *span, lookback_s)
                out = (run, f'{span[0]:.1f}-{span[1]:.1f} s, runs on {run[0]:.1f}-{run[1]:.1f} s (gap-free, dark bar)')
            except ValueError as err:
                out = (None, f'{span[0]:.1f}-{span[1]:.1f} s: {err}')
        return out

    def redraw() -> None:
        for patch in [p for ps in state['patches'].values() for p in ps] + state['run']:
            patch.remove()
        state['patches'], state['run'] = {k: [] for k in WINDOWS}, []
        for key, (color, _) in WINDOWS.items():
            window = state['windows'].get(key)
            if window is not None:
                alpha = 0.3 if key == state['active'] else 0.15
                state['patches'][key] = [ax.axvspan(*window, color = color, alpha = alpha, lw = 0) for ax in axes]
        run, run_note = get_run()
        if run is not None:
            state['run'] = [axes[0].axvspan(*run, ymin = 0, ymax = 0.04, color = INK_RUN, lw = 0)]
        lines = []
        for k, (key, (_, label)) in enumerate(WINDOWS.items()):
            window = state['windows'].get(key)
            value = run_note if key == 'span' else ('NOT SET: draw it' if window is None else f'{window[0]:.1f}-{window[1]:.1f} s')
            lines.append(f'{"▶ " if key == state["active"] else "   "}{k + 1}  {label}: {value}')
        axes[0].set_title(f'{title}\n' + '\n'.join(lines) + '\npress 1 / 2 / 3 to choose, drag on this panel to set it; '
                          'Enter or close the window = run, x = cancel', loc = 'left', fontsize = 9, family = 'monospace')
        fig.canvas.draw_idle()

    def on_select(a: float, b: float) -> None:
        if b - a >= 0.5:                                                                # ignore stray clicks
            state['windows'][state['active']] = (a, b)
            redraw()

    def on_key(event) -> None:
        keys = dict(zip('123', WINDOWS))
        if event.key in keys:
            state['active'] = keys[event.key]
            redraw()
        elif event.key in ('enter', 'x'):
            state['cancelled'] = event.key == 'x'
            plt.close(fig)

    state['selector'] = SpanSelector(axes[0], on_select, 'horizontal', useblit = True,   # kept alive while shown
                                     props = {'facecolor': '#7a4fd0', 'alpha': 0.2})
    fig.canvas.mpl_connect('key_press_event', on_key)
    redraw()
    plt.show()                                                                          # blocks until the window closes
    missing = [WINDOWS[k][1] for k in WINDOWS if state['windows'].get(k) is None]
    if state['cancelled']:
        raise SystemExit('cancelled: nothing run')
    if missing:
        raise SystemExit(f'not set: {", ".join(missing)}; nothing run')
    return {k: state['windows'][k] for k in WINDOWS}


def check_find_continuous_span() -> None:
    """Synthetic 100 s at 200 Hz with a gap at 48-52 s: a 20 s span centred on the gap moves to the nearer side, keeps
    its length and its history; a gap-free request stays put; an impossible one raises."""
    t = np.arange(0, 100, 1 / 200)
    filled = (t >= 48) & (t < 52)
    a, b = find_continuous_span(t, filled, 39.0, 59.0, 3.5)                  # centre 49, the gap 1 s right of it
    np.testing.assert_allclose(b - a, 20.0, atol = 1e-9)
    assert b < 48 and a >= 3.5, (a, b)                                          # left of the gap: the nearer side
    np.testing.assert_allclose((a + b) / 2, 48 - 10 - 1 / 200, atol = 1e-6)    # ends on the last clean sample
    a, b = find_continuous_span(t, filled, 60.0, 80.0, 3.5)                  # clean already
    np.testing.assert_allclose((a, b), (60.0, 80.0), atol = 1e-6)
    a, b = find_continuous_span(t, filled, 52.0, 72.0, 3.5)                  # clean span, but its history crosses the gap
    np.testing.assert_allclose(a, 55.5, atol = 1e-6)
    try:
        find_continuous_span(t, filled, 10.0, 70.0, 3.5)                     # 60 s: longer than any clean stretch
        raise AssertionError('expected no gap-free span')
    except ValueError:
        pass
    print('check_find_continuous_span: OK')


if __name__ == '__main__':
    check_find_continuous_span()
