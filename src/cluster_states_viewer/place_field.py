"""Place-field math: spike alignment, occupancy/rate maps. Adapted from
cluster-viewer's place_field.py, minus the Skaggs SI / shuffle-null
significance test (this viewer skips SSI entirely) and with spike-to-frame
alignment split out so a spike's nearest frame index can be reused to look
up which trial-flip state it fell in. Pure numpy/scipy - no plotting here.
"""
import numpy as np


def make_bin_edges(x_range, y_range, bin_size_px):
    """
    Spatial bin edges tiling a fixed physical extent exactly (e.g. the known
    arena bounds in config.ARENA_X_RANGE_PX/ARENA_Y_RANGE_PX), rather than
    the tracked positions' own min/max - which run slightly outside the
    arena in places (tracking noise) and would otherwise shift bin edges off
    the true (0, 0) corner and stretch them past the far wall.
    """
    def edges_for(lo, hi):
        n_bins = max(1, round((hi - lo) / bin_size_px))
        return np.linspace(lo, hi, n_bins + 1)

    return edges_for(*x_range), edges_for(*y_range)


def align_spikes_indices(spike_times, frame_ms):
    """Nearest-tracked-frame index for each spike time."""
    idx = np.searchsorted(frame_ms, spike_times)
    idx = np.clip(idx, 1, len(frame_ms) - 1)
    left_diff = np.abs(spike_times - frame_ms[idx - 1])
    right_diff = np.abs(spike_times - frame_ms[idx])
    return np.where(left_diff < right_diff, idx - 1, idx)


def align_spikes(spike_times, frame_ms, x, y):
    """Nearest-tracked-frame (x, y) for each spike time."""
    idx = align_spikes_indices(spike_times, frame_ms)
    return x[idx], y[idx]


def frame_interval_s(frame_ms):
    """Median inter-frame interval (seconds), from the first 100 gaps -
    assumes a roughly constant frame rate."""
    return float(np.median(np.diff(frame_ms[:100])) / 1000.0)


def compute_occupancy(frame_ms, x, y, x_edges, y_edges):
    """
    Time spent per spatial bin (seconds), from tracked positions.

    Assumes a roughly constant frame interval (uses the median of the first
    100 inter-frame gaps to convert frame counts to seconds).
    """
    time_per_frame_s = frame_interval_s(frame_ms)
    occupancy_time = occupancy_from_positions(x, y, x_edges, y_edges, time_per_frame_s)
    return occupancy_time, time_per_frame_s


def occupancy_from_positions(x, y, x_edges, y_edges, time_per_frame_s):
    """
    Time spent per spatial bin (seconds) for an arbitrary subset of tracked
    positions, given a frame interval computed elsewhere. Used to build a
    per-flip-state occupancy map: the state's own frames are rarely
    contiguous in time (trials of other states fall in between), so the
    frame interval must come from the full chronological session
    (frame_interval_s / compute_occupancy) rather than being re-derived from
    this subset's own (gappy) timestamps.
    """
    occ_hist, _, _ = np.histogram2d(x, y, bins=[x_edges, y_edges])
    return occ_hist * time_per_frame_s


def compute_rate_map(spike_x, spike_y, occupancy_time, x_edges, y_edges, min_occupancy_s):
    """
    Firing rate map (spikes/sec): spike count per bin / occupancy time per bin.
    Bins visited less than min_occupancy_s are set to NaN.
    """
    spike_hist, _, _ = np.histogram2d(spike_x, spike_y, bins=[x_edges, y_edges])
    rate_map = np.divide(
        spike_hist, occupancy_time,
        out=np.full_like(spike_hist, np.nan, dtype=float),
        where=occupancy_time >= min_occupancy_s
    )
    return rate_map, spike_hist


EPOCH_SEARCH, EPOCH_RETRIEVAL, EPOCH_CONSUMPTION, EPOCH_UNSPLIT = range(4)


def _onsets(flag):
    """Indices where a boolean array turns True."""
    return np.flatnonzero(flag[1:] & ~flag[:-1]) + 1


def compute_epochs(bonsai_ms, no_target, poke, iti, gap_tolerance_s):
    """
    Epoch of every row of the full event stream, in Bonsai time order (not
    just tracked frames, so a transition isn't missed because a frame got
    dropped for lacking position tracking). A copy of cbmcore's
    epochs.label_epochs, because this viewer's environment may not have
    cbmcore; keep the two identical.

      search      -> retrieval    when target_cell goes blank (target found)
      retrieval   -> consumption  on the next poke onset
      consumption -> search       on the next ITI onset, keeping as consumption
                                  only frames within gap_tolerance_s of a poke

    search covers the ITI and the search leading up to the next find. A find
    with no recorded poke before the next ITI is EPOCH_UNSPLIT and belongs to
    no epoch: reward_state stays on after an unrecorded poke, so the earlier
    version here, triggered on its rising edge, labelled the next search as
    retrieval.
    """
    ts = np.asarray(bonsai_ms, dtype=float) / 1000.0
    no_target, poke, iti = (np.asarray(a, dtype=bool) for a in (no_target, poke, iti))

    marks = sorted([(i, 'found') for i in _onsets(no_target)] + [(i, 'poke') for i in _onsets(poke)] +
                   [(i, 'iti') for i in _onsets(iti)])
    epoch = np.full(len(ts), EPOCH_SEARCH, dtype=np.int8)
    state, since = (EPOCH_RETRIEVAL if len(ts) and no_target[0] else EPOCH_SEARCH), 0
    for i, kind in marks:
        new = state
        if state == EPOCH_SEARCH and kind == 'found':
            new = EPOCH_RETRIEVAL
        elif state == EPOCH_RETRIEVAL and kind == 'poke':
            new = EPOCH_CONSUMPTION
        elif state == EPOCH_RETRIEVAL and kind == 'iti':
            state, new = EPOCH_UNSPLIT, EPOCH_SEARCH
        elif state == EPOCH_CONSUMPTION and kind == 'iti':
            new = EPOCH_SEARCH
        if new != state or state == EPOCH_UNSPLIT:
            epoch[since:i] = state
            state, since = new, i
    epoch[since:] = state

    consumption = np.flatnonzero(epoch == EPOCH_CONSUMPTION)
    poke_t = ts[poke]
    if len(consumption) and len(poke_t):
        k = np.clip(np.searchsorted(poke_t, ts[consumption]), 1, len(poke_t) - 1)
        gap = np.minimum(np.abs(ts[consumption] - poke_t[k - 1]), np.abs(poke_t[k] - ts[consumption]))
        epoch[consumption[gap > gap_tolerance_s]] = EPOCH_SEARCH
    return epoch


def skaggs_si(rate_map_flat, p_i):
    """
    Vectorized Skaggs spatial information.

        SI = sum_i  p_i * (r_i / r_mean) * log2(r_i / r_mean)

    rate_map_flat : flattened rate map (spikes/sec), NaN for unvisited bins
    p_i : flattened occupancy probability per bin (same shape, sums to 1)

    Returns SI in bits/spike, or 0.0 if the mean rate is zero.
    """
    valid = ~np.isnan(rate_map_flat)
    denom = np.sum(p_i[valid])
    if denom == 0:
        return 0.0
    r_mean = np.sum(rate_map_flat[valid] * p_i[valid]) / denom
    if r_mean == 0:
        return 0.0
    active = valid & (rate_map_flat > 0)
    ratio = rate_map_flat[active] / r_mean
    return float(np.sum(p_i[active] * ratio * np.log2(ratio)))


def upsample_rate_map(rate_map, factor=8, order=3):
    """
    Smooth zoom of a rate map for display. NaN regions stay NaN (a bin is
    considered valid in the output only if the upsampled mask is >= 0.5).
    """
    from scipy.ndimage import zoom

    valid_mask = ~np.isnan(rate_map.T)
    rate_filled = np.nan_to_num(rate_map.T, nan=0.0)
    rate_upsampled = zoom(rate_filled, factor, order=order)
    mask_upsampled = zoom(valid_mask.astype(float), factor, order=order)
    rate_upsampled[mask_upsampled < 0.5] = np.nan
    return rate_upsampled
