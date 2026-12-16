"""cbm-direction's +y and -y runs, for the Direction tab.

A copy of the frame selection in d:/code/cbm-direction/src/cbmdir/data.py (`build`, `velocity`, `drop_ports`,
`sniff_per_frame`), because this viewer's environment may not have cbmcore or cbmdir: change the two together.

A frame is in a run (cbm-direction's *model* frames) when it is
  - trial >= 1, in the search epoch (place_field.compute_epochs, cbmcore's label_epochs; the ITI counts as search),
  - moving: the SLEAP body centroid's speed >= MIN_SPEED_CM_S, the centroid Gaussian-smoothed over SMOOTH_FRAMES frames
    within stretches without a frame gap over MAX_GAP_MS,
  - with the nose inside the place box (cbmcore's arena.PLACE_BOX),
  - with a sniff rate (cbm-sniff's sniff_params; see sniff_per_frame), where the session has one,
  - and away from the water ports: the nose outside either port's 129 px place-map bin, and no port poked.
Its direction is +y (toward the high-y end) when the centroid's vy > 0, else -y, however sideways the movement.

Every array here is one entry per row of events.csv with a timestamp_ms, sorted by it, as cbmcore's load_events gives
them: velocity and frame gaps are computed on that full table, before frames without a tracked nose are dropped.
"""
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d

PX_PER_CM = 50.7                   # cbmcore.arena.PX_PER_CM
PLACE_BOX = ((0, 888), (25, 1933))  # cbmcore.arena.PLACE_BOX (px)
PORT_BIN_PX = 129                  # cbmcore.arena.DEFAULT_BIN_PX: the grid the port bins are on (7 x 15 over PLACE_BOX)
PORTS_PX = {'left': (24, 968), 'right': (852, 988)}  # cbmdir.data.PORTS_PX: median nose position at poke onsets
SMOOTH_FRAMES = 3                  # Gaussian sd (frames, ~0.1 s) on the centroid before its velocity
MAX_GAP_MS = 100.0                 # longer frame gaps break velocity stretches and runs
MIN_SPEED_CM_S = 2.0               # moving (decided Dec 14, 2026; 3 cm/s before)
SNIFF_RATE_RANGE = (1.0, 20.0)     # sniffs/sec; intervals implying a rate outside this are missing (as cbm-sniff)
MIN_SNIFF_COVER = 0.5              # share of a frame that valid inhalation intervals must cover

PLUS, MINUS = 1, -1                # run_direction values; 0 is no run


def velocity(t_ms, bx, by, smooth_frames=SMOOTH_FRAMES, max_gap_ms=MAX_GAP_MS):
    """(vx, vy) in cm/s of a tracked point, Gaussian-smoothed over smooth_frames frames within stretches without a gap
    longer than max_gap_ms (cbmdir.data.velocity)."""
    t_ms = np.asarray(t_ms, float)
    t = t_ms / 1000.0
    run = np.r_[0, np.cumsum(np.diff(t_ms) > max_gap_ms)]
    vx, vy = np.full(len(t), np.nan), np.full(len(t), np.nan)
    for r in np.unique(run):
        i = np.flatnonzero(run == r)
        if len(i) < 2:
            continue
        sx = gaussian_filter1d(np.asarray(bx, float)[i], smooth_frames)
        sy = gaussian_filter1d(np.asarray(by, float)[i], smooth_frames)
        vx[i], vy[i] = np.gradient(sx, t[i]), np.gradient(sy, t[i])
    return vx / PX_PER_CM, vy / PX_PER_CM


def _bin_edges(bin_px, box):
    """cbmcore.arena.bin_edges."""
    def edges(lo, hi):
        return np.linspace(lo, hi, max(1, round((hi - lo) / bin_px)) + 1)
    (x0, x1), (y0, y1) = box
    return edges(x0, x1), edges(y0, y1)


def _bin_index(x, y, x_edges, y_edges):
    """cbmcore.arena.bin_index: flat bin of each position, -1 outside the edges or untracked."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    nx, ny = len(x_edges) - 1, len(y_edges) - 1
    ix = np.searchsorted(x_edges, x, side='right') - 1
    iy = np.searchsorted(y_edges, y, side='right') - 1
    ix[x == x_edges[-1]] = nx - 1
    iy[y == y_edges[-1]] = ny - 1
    ok = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
    return np.where(ok, ix * ny + iy, -1)


def frame_edges(t_ms):
    """Edges (n_frames + 1) of the windows of nearest-frame assignment."""
    t = np.asarray(t_ms, float)
    mid = (t[:-1] + t[1:]) / 2
    return np.r_[t[0] - (mid[0] - t[0]), mid, t[-1] + (t[-1] - mid[-1])]


def sniff_file(data_root: Path, animal: str, session: str):
    """cbm-sniff's MATLAB sniff_params.mat, else its Python port's sniff_params.npy (the only one for cbm-vision), or
    None (cbmdir.data.sniff_file)."""
    for sub, name in (('sniff', 'sniff_params.mat'), ('sniff_py', 'sniff_params.npy')):
        path = data_root / 'output' / sub / animal / session / name
        if path.exists():
            return path
    return None


def sniff_per_frame(i_ms, good, t_ms, rate_range=SNIFF_RATE_RANGE, min_cover=MIN_SNIFF_COVER):
    """Sniff rate (sniffs/sec) per frame from inhalation onsets i_ms and their good flags: the time-weighted mean of
    1 / interval over the frame, NaN where valid intervals cover less than min_cover of it (cbmdir.data.sniff_per_frame)."""
    i_ms, good, t_ms = np.asarray(i_ms, float), np.asarray(good, bool), np.asarray(t_ms, float)
    dur = np.diff(i_ms)
    with np.errstate(divide='ignore'):
        rate = 1000.0 / dur
    ok = good[:-1] & good[1:] & (rate >= rate_range[0]) & (rate <= rate_range[1])
    edges = frame_edges(t_ms)
    cum_cover = np.r_[0.0, np.cumsum(np.where(ok, dur, 0.0))]
    cum_rate = np.r_[0.0, np.cumsum(np.where(ok, rate * dur, 0.0))]
    cover = np.diff(np.interp(edges, i_ms, cum_cover))
    area = np.diff(np.interp(edges, i_ms, cum_rate))
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(cover >= min_cover * np.diff(edges), area / cover, np.nan)


def load_sniff_rate(path: Path, t_ms):
    """Sniff rate per frame from a sniff_params file (column 0 inhalation onsets in ephys ms, column 2 zero where the
    inhalation was rejected)."""
    if path.suffix == '.mat':
        import scipy.io
        p = scipy.io.loadmat(path)['sniff_params']
    else:
        p = np.load(path)
    return sniff_per_frame(p[:, 0], p[:, 2] != 0, t_ms)


def run_direction(t_ms, x, y, bx, by, trial, is_search, poke, sniff_rate=None):
    """+1 (+y run), -1 (-y run) or 0 (no run) for each frame. x, y: nose (px); bx, by: body centroid (px); trial:
    trial_number; is_search: the search epoch; poke: either port poked; sniff_rate: per frame, or None to skip the
    sniff requirement (a session without cbm-sniff's sniff_params)."""
    vx, vy = velocity(t_ms, bx, by)
    speed = np.hypot(vx, vy)
    pe = _bin_edges(PORT_BIN_PX, PLACE_BOX)
    b = _bin_index(x, y, *pe)
    px, py = zip(*PORTS_PX.values())
    ports = np.unique(_bin_index(np.array(px, float), np.array(py, float), *pe))
    trial = np.asarray(trial, float)
    with np.errstate(invalid='ignore'):
        frames = ((trial > 0) & np.asarray(is_search, bool) & (np.nan_to_num(speed) >= MIN_SPEED_CM_S) & (b >= 0)
                  & np.isfinite(vx) & np.isfinite(vy) & ~np.isin(b, ports) & ~np.asarray(poke, bool))
    if sniff_rate is not None:
        frames &= np.isfinite(sniff_rate)
    return np.where(frames, np.where(vy > 0, PLUS, MINUS), 0).astype(np.int8)


def run_ids(direction, t_ms):
    """Run id of each frame (-1 off runs): unbroken stretches of one direction, broken by a frame gap > MAX_GAP_MS or a
    frame in no run (cbmdir.data.segments)."""
    direction = np.asarray(direction)
    on = direction != 0
    gap = np.r_[True, np.diff(np.asarray(t_ms, float)) > MAX_GAP_MS]
    start = on & (gap | np.r_[True, ~on[:-1]] | np.r_[True, direction[1:] != direction[:-1]])
    return np.where(on, np.cumsum(start) - 1, -1)
