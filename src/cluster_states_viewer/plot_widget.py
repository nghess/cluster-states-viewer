"""Matplotlib-backed displays for one cluster's place field, as three tabs:

  PlaceFieldPlot       - scoped to the search epoch only (search + ITI).
                         Top row: trajectory+spikes, occupancy, and rate map,
                         all search-only. Bottom row: one rate map per
                         trial-flip state (0/1/2), active search only
                         (target set, ITI off).
  EpochPlaceFieldPlot  - one column per behavioral epoch (search/
                         retrieval/consumption): top row is that epoch's
                         trajectory+spike overlay, bottom row its rate map.
  DirectionPlot        - cbm-direction's runs (search epoch, moving, no
                         water ports): one column each for both directions,
                         +y runs and -y runs; top row the runs' trajectories,
                         bottom row the rate maps.
  BehaviorStatePlot    - the whole-session rate map as rate/peak (gray),
                         colored by task epoch, and colored by sniff-HMM
                         state (columns); raw on the top row, smoothed and
                         upsampled on the bottom (see behavior_map.py).

Every rate map in the first two tabs shares the whole-session rate map's color scale,
so they're directly comparable to each other even across tabs. The Direction
tab's three maps share a scale of their own (their highest rate), since the
run frames leave out the ports, where many units fire most."""
import colorcet as cc
import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.collections import LineCollection
from matplotlib.figure import Figure
from matplotlib.gridspec import GridSpec
from matplotlib.ticker import MultipleLocator
from mpl_toolkits.axes_grid1 import make_axes_locatable
from PySide6.QtWidgets import QVBoxLayout, QWidget


from . import behavior_map, config, direction

# Fixed colorbar width/padding, used for every panel (real colorbar or not) -
# see _colorbar/_reserve_colorbar_space.
_COLORBAR_SIZE = '4%'
_COLORBAR_PAD = 0.08


def _colorbar(fig, ax, im, label):
    """Attaches a colorbar of a fixed width via make_axes_locatable, rather
    than fig.colorbar's own auto-sizing, so every subplot in a column
    reserves identical horizontal space - whether or not it actually has a
    colorbar. Otherwise an aspect-equal panel without one (e.g. a trajectory
    scatter) ends up wider than its column-mates and visually misaligned
    with them. Pair with _reserve_colorbar_space on panels with no image."""
    cax = make_axes_locatable(ax).append_axes('right', size=_COLORBAR_SIZE, pad=_COLORBAR_PAD)
    fig.colorbar(im, cax=cax, label=label)


def _reserve_colorbar_space(ax):
    """Reserves the same width a real colorbar would take (see _colorbar)
    for a panel that has none, so it still aligns with its column-mates."""
    cax = make_axes_locatable(ax).append_axes('right', size=_COLORBAR_SIZE, pad=_COLORBAR_PAD)
    cax.axis('off')


def _style_axes(ax, col, fontsize):
    """Column-based tick/label tidy-up, shared by every panel in both tabs'
    2x3 grids: numeric tick labels (both axes) only appear in column 0 -
    every column keeps its tick marks, just not the numbers - the y-axis
    label only appears in column 0, and the x-axis label only in column 1
    (all three panels share the same fixed arena bounds, so repeating the
    numbers/labels on every column is redundant).

    Y is drawn increasing downward, as in the video frame and cbm-viewer:
    positions are image pixels (y=0 is the top of the frame), so without
    this every panel is mirrored top-to-bottom relative to the video -
    flip_state 0's cue/targets (low y) would appear at the bottom."""
    if not ax.yaxis_inverted():
        ax.invert_yaxis()
    ax.xaxis.set_major_locator(MultipleLocator(config.TICK_SPACING_PX))
    ax.yaxis.set_major_locator(MultipleLocator(config.TICK_SPACING_PX))
    ax.tick_params(labelsize=fontsize - 1, labelleft=(col == 0), labelbottom=(col == 0))
    ax.set_ylabel('Head Y' if col == 0 else '', fontsize=fontsize)
    ax.set_xlabel('Head X' if col == 1 else '', fontsize=fontsize)


def _draw_trajectory(ax, x, y, spike_x, spike_y, extent, fontsize, title, col):
    ax.plot(x, y, 'o', ms=1, alpha=config.TRAJECTORY_MARKER_ALPHA, color=config.TRAJECTORY_COLOR)
    ax.scatter(spike_x, spike_y, s=2, color=config.SPIKE_COLOR,
               alpha=config.SPIKE_MARKER_ALPHA, zorder=2)
    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])
    ax.set_aspect('equal', adjustable='box')
    ax.set_title(title, fontsize=fontsize, pad=8)
    _style_axes(ax, col, fontsize)
    _reserve_colorbar_space(ax)


def _draw_rate_map(fig, ax, rate_map_upsampled, extent, fontsize, title, vmin, vmax, col,
                   interpolation='bilinear', cmap=None):
    im = ax.imshow(rate_map_upsampled, origin='lower', aspect='equal',
                    cmap=cmap or cc.cm[config.RATE_MAP_CMAP], extent=extent, interpolation=interpolation,
                    vmin=vmin, vmax=vmax)
    ax.set_title(title, fontsize=fontsize, pad=8)
    _style_axes(ax, col, fontsize)
    _colorbar(fig, ax, im, 'Spikes/Sec')


class _PlaceFieldPlotBase(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.figure = Figure(figsize=(12, 8))
        self.canvas = FigureCanvasQTAgg(self.figure)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.canvas)

        self._draw_placeholder()

    def _new_grid(self):
        # The figure is cleared and rebuilt from scratch on every redraw
        # (rather than reusing persistent Axes) because matplotlib's
        # colorbar keeps its own companion Axes tied to the image's Axes -
        # manually tracking/removing it across repeated clear()+imshow()
        # calls on reused Axes is fragile (breaks on the 2nd+ redraw).
        self.figure.clear()
        return GridSpec(2, 3, figure=self.figure, hspace=0.5, wspace=0.5)

    def _draw_placeholder(self):
        gs = self._new_grid()
        ax = self.figure.add_subplot(gs[:, :])
        ax.set_axis_off()
        ax.text(0.5, 0.5, "Select a cluster", ha='center', va='center',
                 transform=ax.transAxes, color='gray')
        self.canvas.draw_idle()

    def _draw_rows(self, fig, gs, session, cluster, extent, fontsize, vmin, vmax):
        raise NotImplementedError

    def set_cluster(self, session, cluster, title: str = ""):
        if cluster is None or cluster.spike_hist is None:
            self._draw_placeholder()
            return

        fontsize = 9
        extent = [session.x_edges[0], session.x_edges[-1],
                  session.y_edges[0], session.y_edges[-1]]
        gs = self._new_grid()
        fig = self.figure

        # Every rate map (both tabs) shares the whole-session map's scale,
        # even though that panel itself is no longer drawn anywhere.
        vmin, vmax = 0.0, np.nanmax(cluster.rate_map_upsampled)
        self._draw_rows(fig, gs, session, cluster, extent, fontsize, vmin, vmax)

        if title:
            fig.suptitle(title, fontsize=13, fontweight='bold')
        self.canvas.draw_idle()


class PlaceFieldPlot(_PlaceFieldPlotBase):
    """Scoped to the search epoch: top row is that epoch's pooled
    trajectory/occupancy/rate map, bottom row one rate map per flip state
    (active search only, no ITI - see ClusterSessionData/PlaceFieldWorker)."""

    def _draw_rows(self, fig, gs, session, cluster, extent, fontsize, vmin, vmax):
        ax0 = fig.add_subplot(gs[0, 0])
        _draw_trajectory(ax0, session.x[session.search_mask], session.y[session.search_mask],
                          cluster.epoch_spike_x.get(0), cluster.epoch_spike_y.get(0),
                          extent, fontsize, 'Trajectory & Spike Positions (Search)', col=0)

        ax1 = fig.add_subplot(gs[0, 1])
        im1 = ax1.imshow(session.search_occupancy_time.T, origin='lower', aspect='equal',
                          cmap='viridis', extent=extent)
        ax1.set_title('Occupancy Histogram (Search)', fontsize=fontsize, pad=8)
        _style_axes(ax1, col=1, fontsize=fontsize)
        _colorbar(fig, ax1, im1, 'Seconds')

        ax2 = fig.add_subplot(gs[0, 2])
        _draw_rate_map(fig, ax2, cluster.search_rate_map_upsampled, extent, fontsize,
                        'Search Rate Map', vmin, vmax, col=2)

        for col, state in enumerate(config.FLIP_STATES):
            stats = session.flip_state_stats[state]
            ax = fig.add_subplot(gs[1, col])
            _draw_rate_map(fig, ax, cluster.rate_maps_upsampled.get(state), extent, fontsize,
                            f'Flip State {state} (no ITI)\n{stats.duration_s:.1f}s, {stats.n_trials} trials',
                            vmin, vmax, col=col)


class EpochPlaceFieldPlot(_PlaceFieldPlotBase):
    """One column per behavioral epoch: top row that epoch's trajectory+spike
    overlay, bottom row its rate map."""

    def _draw_rows(self, fig, gs, session, cluster, extent, fontsize, vmin, vmax):
        for col, epoch_name in enumerate(config.EPOCHS):
            mask = session.epoch == col
            ax_top = fig.add_subplot(gs[0, col])
            _draw_trajectory(ax_top, session.x[mask], session.y[mask],
                              cluster.epoch_spike_x.get(col), cluster.epoch_spike_y.get(col),
                              extent, fontsize, f'{epoch_name.capitalize()}\nTrajectory & Spike Positions', col=col)

            stats = session.epoch_stats[col]
            ax_bottom = fig.add_subplot(gs[1, col])
            _draw_rate_map(fig, ax_bottom, cluster.epoch_rate_maps_upsampled.get(col), extent, fontsize,
                            f'{epoch_name.capitalize()}\n{stats.duration_s:.1f}s, {stats.n_trials} trials',
                            vmin, vmax, col=col)


def _run_lines(ax, x, y, run_id, mask, color_of):
    """Each run (the frames of one run_id within mask) as its own line, drawn
    in time order (run ids count up through the session), so where runs of
    both directions cross, the later one is on top. color_of maps a run's
    first frame index to its color."""
    idx = np.flatnonzero(mask)
    starts = np.r_[0, np.flatnonzero(np.diff(run_id[idx]) != 0) + 1]
    runs = np.split(idx, starts[1:])
    lines = LineCollection([np.column_stack([x[r], y[r]]) for r in runs],
                           colors=[color_of(r[0]) for r in runs], linewidths=0.6)
    ax.add_collection(lines)


class DirectionPlot(_PlaceFieldPlotBase):
    """cbm-direction's +y and -y runs (direction.py): columns are both
    directions, +y runs and -y runs. Top row: the runs' nose trajectories
    (one line per run, colored by direction), without spike markers; bottom
    row: the rate maps, on a scale shared by the three."""

    _COLUMNS = [(0, 'All Runs'), (direction.PLUS, '+y Runs'), (direction.MINUS, '-y Runs')]
    _COLORS = {direction.PLUS: config.PLUS_Y_COLOR, direction.MINUS: config.MINUS_Y_COLOR}

    def _draw_rows(self, fig, gs, session, cluster, extent, fontsize, vmin, vmax):
        maps = [cluster.dir_rate_maps_upsampled.get(key) for key, _ in self._COLUMNS]
        finite = [m[np.isfinite(m)] for m in maps if m is not None]
        peak = max((float(v.max()) for v in finite if v.size), default=0.0)
        vmax = peak if peak > 0 else 1.0
        for col, (key, name) in enumerate(self._COLUMNS):
            stats = session.direction_stats[key]
            n_spikes = len(cluster.dir_spike_x.get(key, []))

            ax = fig.add_subplot(gs[0, col])
            mask = (session.run_direction != 0) if key == 0 else (session.run_direction == key)
            _run_lines(ax, session.run_x, session.run_y, session.run_id, mask,
                       lambda i: self._COLORS[int(session.run_direction[i])])
            ax.set_xlim(extent[0], extent[1])
            ax.set_ylim(extent[2], extent[3])
            ax.set_aspect('equal', adjustable='box')
            note = f'\n({session.sniff_status})' if key == 0 and session.sniff_status else ''
            ax.set_title(f'{name}: Trajectories\n{stats.n_runs} runs, {n_spikes} spikes{note}',
                         fontsize=fontsize, pad=8)
            _style_axes(ax, col, fontsize)
            _reserve_colorbar_space(ax)

            ax = fig.add_subplot(gs[1, col])
            _draw_rate_map(fig, ax, maps[col], extent, fontsize,
                           f'{name}\n{stats.duration_s:.1f}s, {stats.n_trials} trials', 0.0, vmax, col=col)


class BehaviorStatePlot(_PlaceFieldPlotBase):
    """Whole-session rate map, one column each in grayscale, colored by task
    epoch, and colored by sniff-HMM state; top row the raw bins, bottom row
    upsampled exactly as the other tabs. Every panel shares the other tabs'
    Spikes/Sec scale; the grayscale map's brightness is exactly the colored
    maps' brightness, so the colors read as the gray map tinted by state.
    Only the grayscale column carries a colorbar."""

    # (key, row label, imshow interpolation)
    _ROWS = [('raw', 'Raw', 'nearest'), ('smoothed', 'Smoothed', 'bilinear')]

    def _draw_rows(self, fig, gs, session, cluster, extent, fontsize, vmin, vmax):
        columns = [
            ('Task Epoch', behavior_map.EPOCH_COLORS, config.EPOCHS),
            ('Sniff HMM', behavior_map.SNIFF3_COLORS, behavior_map.SNIFF3_LABELS),
        ]
        for row, (key, row_label, interp) in enumerate(self._ROWS):
            rate = cluster.rate_map.T if key == 'raw' else cluster.rate_map_upsampled
            ax = fig.add_subplot(gs[row, 0])
            _draw_rate_map(fig, ax, rate, extent, fontsize, f'Rate Map\n{row_label}',
                           vmin, vmax, col=0, interpolation=interp, cmap='gray')

            for col, ((name, colors, labels), img) in enumerate(
                    zip(columns, cluster.behavior_maps[key]), start=1):
                ax = fig.add_subplot(gs[row, col])
                ax.set_title(f'{name}\n{row_label}', fontsize=fontsize, pad=8)
                if img is None:
                    ax.text(0.5, 0.5, session.hmm_status.replace(' ', '\n', 1), ha='center',
                            va='center', transform=ax.transAxes, color='gray', fontsize=fontsize)
                    ax.set_xlim(extent[0], extent[1])
                    ax.set_ylim(extent[2], extent[3])
                    ax.set_aspect('equal', adjustable='box')
                    _style_axes(ax, col, fontsize)
                    _reserve_colorbar_space(ax)
                    continue
                ax.imshow(img, origin='lower', aspect='equal', extent=extent, interpolation=interp)
                _style_axes(ax, col, fontsize)
                _reserve_colorbar_space(ax)
                if row == 0:
                    # Mix key in the space right of the top-row panel (outside
                    # its axes, so it doesn't change the grid's alignment).
                    key_ax = ax.inset_axes([1.08, 0.55, 1.1, 0.45])
                    behavior_map.mix_key(key_ax, colors, labels, fontsize=fontsize - 2)
