"""THE TARED WRENCH, LIVE, IN THE VIEWER -- a collapsible imgui window "Wrench (tared)" (the user, 2026-11-23: "add in
live tared wrench plotting in simulation viewer").

The task's live-view datagrams (cable_assembly/robot/live_view.py) carry the arm's TARED contact wrench -- arm.wrench(),
zeroed whenever the task tares (Arm.zero_ft: before a contact phase) -- in base_link axes (`wrench`) and in tool0's
(`wrench_tool`), force in N and the moment about the flange in N m, ~60 times a second. Every sample the viewer's
Stream accepts is kept here (Stream.listeners), not only the newest one it draws the arm at.

  the TITLE BAR   the newest |F| and the axis the force is along, so it says something folded too
  FORCES          Fx, Fy, Fz and |F| over the last `window` seconds, one strip each, sharing one symmetric scale
                  (at least +-2 N) so their sizes compare; the newest value written on each
  MOMENTS         Tx, Ty, Tz likewise (at least +-0.2 N m)
  CONTROLS        base / tool0 axes, the time window, pause (keeps what is shown), clear

A sample without a wrench (an older task, an arm that has none) is skipped. The window says when nothing has come yet.
"""

import collections
import time

import numpy as np

AXES = {'base': ('wrench', 'base_link'), 'tool': ('wrench_tool', 'tool0')}
WINDOWS_S = (5.0, 10.0, 30.0, 60.0)
COLORS = [(0.95, 0.40, 0.36, 1.0), (0.42, 0.80, 0.45, 1.0), (0.40, 0.62, 1.00, 1.0), (0.90, 0.90, 0.90, 1.0)]


class WrenchWindow:
    """Keeps the stream's wrench samples (put()) and draws them (draw(imgui)), registered as a viewer UI callback."""

    def __init__(self, max_s=60.0, rate_hz=60.0):
        n = int(max_s * rate_hz * 1.5)
        self.t = collections.deque(maxlen=n)
        self.base = collections.deque(maxlen=n)
        self.tool = collections.deque(maxlen=n)
        self.frame, self.window_s, self.paused = 'tool', 10.0, False
        self._frozen = None

    # ------------------------------------------------------------------ data
    def put(self, msg, t_rx):
        """A Stream listener: one accepted sample."""
        w = msg.get('wrench')
        if w is None or len(w) != 6:
            return
        wt = msg.get('wrench_tool')
        self.t.append(float(t_rx))
        self.base.append(np.asarray(w, dtype=np.float32))
        self.tool.append(np.asarray(wt if wt is not None and len(wt) == 6 else [np.nan] * 6, dtype=np.float32))

    def clear(self):
        self.t.clear()
        self.base.clear()
        self.tool.clear()
        self._frozen = None

    def _series(self):
        """(seconds before the newest, (n, 6) wrench) over the window, in the chosen axes."""
        if not self.t:
            return None, None
        t = np.fromiter(self.t, dtype=np.float64, count=len(self.t))
        W = np.stack(list(self.tool if self.frame == 'tool' else self.base))
        keep = t >= t[-1] - self.window_s
        return t[keep] - t[-1], W[keep]

    # ------------------------------------------------------------------ drawing
    def draw(self, imgui):
        if self.paused and self._frozen is not None:
            t, W = self._frozen
        else:
            t, W = self._series()
            self._frozen = (t, W)
        title = 'Wrench (tared)'
        if W is not None and len(W) and np.all(np.isfinite(W[-1, :3])):
            f = W[-1, :3]
            title = f'Wrench (tared): |F| {np.linalg.norm(f):5.2f} N, {"xyz"[int(np.argmax(np.abs(f)))]} ' \
                    f'{f[int(np.argmax(np.abs(f)))]:+.2f}{"  PAUSED" if self.paused else ""}'
        imgui.set_next_window_pos(imgui.ImVec2(330, 330), imgui.Cond_.first_use_ever)
        imgui.set_next_window_size(imgui.ImVec2(460, 0), imgui.Cond_.first_use_ever)
        expanded, _ = imgui.begin(f'{title}###wrench', None, imgui.WindowFlags_.always_auto_resize)
        if expanded:
            self._controls(imgui)
            if W is None or not len(W):
                imgui.text('No wrench yet: the task sends it with each live-view sample\n'
                           '(cable_assembly/robot/live_view.py `wrench`), tared whenever the task tares.')
            elif not np.all(np.isfinite(W[-1])):
                imgui.text('No wrench in tool0 axes from this task: choose base.')
            else:
                span = -float(t[0]) if len(t) else 0.0
                imgui.text(f'{AXES[self.frame][1]} axes, last {span:.1f} s, {len(t)} samples; force at the tool, '
                           f'moment about the flange')
                self._strips(imgui, 'F', ['Fx', 'Fy', 'Fz'], W[:, :3], 'N', 2.0, norm=True)
                self._strips(imgui, 'T', ['Tx', 'Ty', 'Tz'], W[:, 3:], 'N m', 0.2, norm=False)
        imgui.end()

    def _controls(self, imgui):
        for key, (_, name) in AXES.items():
            if imgui.radio_button(name, self.frame == key):
                self.frame, self._frozen = key, None
            imgui.same_line()
        imgui.text(' |')
        for w in WINDOWS_S:
            imgui.same_line()
            if imgui.radio_button(f'{w:.0f} s', self.window_s == w):
                self.window_s, self._frozen = w, None
        _, self.paused = imgui.checkbox('pause', self.paused)
        imgui.same_line()
        if imgui.button('clear'):
            self.clear()

    def _strips(self, imgui, tag, names, X, unit, floor, norm):
        """One plot_lines strip per column of X (and |X| with `norm`), sharing a symmetric scale."""
        cols = [X[:, i] for i in range(X.shape[1])]
        if norm:
            cols.append(np.linalg.norm(X, axis=1))
            names = names + ['|F|']
        lim = max(floor, float(np.nanmax(np.abs(np.concatenate(cols)))) * 1.1) if len(X) else floor
        width = max(200.0, imgui.get_content_region_avail().x)
        for i, (name, v) in enumerate(zip(names, cols)):
            v = np.array(v, dtype=np.float32, copy=True).ravel()       # 1-D, contiguous, its own (plot_lines needs it)
            imgui.push_style_color(imgui.Col_.plot_lines, imgui.ImVec4(*COLORS[min(i, 3)]))
            lo = 0.0 if name.startswith('|') else -lim
            try:
                imgui.plot_lines(f'##{tag}{i}', v, overlay_text=f'{name} {v[-1]:+7.2f} {unit}   (+-{lim:.1f})',
                                 scale_min=lo, scale_max=lim, graph_size=imgui.ImVec2(width, 46))
            except (RuntimeError, TypeError, ValueError) as exc:     # one strip, never the viewer
                imgui.text(f'{name}: not drawn ({exc})')
            finally:
                imgui.pop_style_color()
