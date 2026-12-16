"""Computes place fields for every cluster in a loaded session on a
background thread, so a session with many clusters doesn't freeze the UI.

For each cluster this computes one pooled (all flip states/epochs)
trajectory/spike-count histogram for the top-row panels, plus one rate map
per trial-flip state and one rate map per behavioral epoch for the two
tabs' bottom rows, the Direction tab's +y / -y run maps, and the Behavioral State tab's rate maps colored by
epoch / sniff-HMM state (behavior_map.py). A spike's flip state/epoch is looked up from its nearest
tracked frame's flip_state/epoch (flip_state is constant within a trial, so
that lookup is exact; epoch can change within a trial, but a spike's
*nearest* frame is still the correct frame to attribute it to)."""
import numpy as np
from PySide6.QtCore import QThread, Signal

from . import behavior_map, config, direction, place_field
from .session_data import ClusterSessionData


class PlaceFieldWorker(QThread):
    progress = Signal(int, int)  # (done, total)
    finished_ok = Signal(list)   # list[ClusterInfo], place fields filled in

    def __init__(self, session: ClusterSessionData, parent=None):
        super().__init__(parent)
        self.session = session

    def run(self):
        session = self.session
        clusters = session.clusters
        total = len(clusters)

        for i, cluster in enumerate(clusters):
            spike_times = cluster.spike_times_ms
            # restrict to the tracked time window
            spike_times = spike_times[(spike_times >= session.frame_ms[0]) &
                                       (spike_times <= session.frame_ms[-1])]

            frame_idx = place_field.align_spikes_indices(spike_times, session.frame_ms)
            spike_x, spike_y = session.x[frame_idx], session.y[frame_idx]
            spike_state = session.flip_state[frame_idx]
            spike_epoch = session.epoch[frame_idx]

            rate_map, spike_hist = place_field.compute_rate_map(
                spike_x, spike_y, session.occupancy_time,
                session.x_edges, session.y_edges, config.MIN_OCCUPANCY_S)

            cluster.spike_x = spike_x
            cluster.spike_y = spike_y
            cluster.spike_hist = spike_hist
            cluster.rate_map = rate_map
            cluster.rate_map_upsampled = place_field.upsample_rate_map(
                rate_map, factor=config.UPSAMPLE_FACTOR)
            cluster.si = place_field.skaggs_si(rate_map.flatten(), session.p_i)

            # Flip State tab is scoped to the search epoch only (see
            # ClusterSessionData), so both its own top-row rate map and
            # every per-flip-state rate map below are restricted the same way.
            search_mask = spike_epoch == place_field.EPOCH_SEARCH
            search_rate_map, _ = place_field.compute_rate_map(
                spike_x[search_mask], spike_y[search_mask], session.search_occupancy_time,
                session.x_edges, session.y_edges, config.MIN_OCCUPANCY_S)
            cluster.search_rate_map = search_rate_map
            cluster.search_rate_map_upsampled = place_field.upsample_rate_map(
                search_rate_map, factor=config.UPSAMPLE_FACTOR)

            active_mask = session.active_search_mask[frame_idx]  # no ITI: it carries the previous trial's state
            for state in config.FLIP_STATES:
                mask = (spike_state == state) & active_mask
                stats = session.flip_state_stats[state]
                rate_map, _ = place_field.compute_rate_map(
                    spike_x[mask], spike_y[mask], stats.occupancy_time,
                    session.x_edges, session.y_edges, config.MIN_OCCUPANCY_S)
                cluster.rate_maps[state] = rate_map
                cluster.rate_maps_upsampled[state] = place_field.upsample_rate_map(
                    rate_map, factor=config.UPSAMPLE_FACTOR)

            for epoch_idx in range(len(config.EPOCHS)):
                mask = spike_epoch == epoch_idx
                stats = session.epoch_stats[epoch_idx]
                cluster.epoch_spike_x[epoch_idx] = spike_x[mask]
                cluster.epoch_spike_y[epoch_idx] = spike_y[mask]
                rate_map, _ = place_field.compute_rate_map(
                    spike_x[mask], spike_y[mask], stats.occupancy_time,
                    session.x_edges, session.y_edges, config.MIN_OCCUPANCY_S)
                cluster.epoch_rate_maps[epoch_idx] = rate_map
                cluster.epoch_rate_maps_upsampled[epoch_idx] = place_field.upsample_rate_map(
                    rate_map, factor=config.UPSAMPLE_FACTOR)

            _direction_maps(cluster, session)

            cluster.behavior_maps = _behavior_maps(cluster, session, spike_x, spike_y, spike_epoch,
                                                   None if session.hmm_state is None
                                                   else session.hmm_state[frame_idx])

            self.progress.emit(i + 1, total)

        self.finished_ok.emit(clusters)


def _direction_maps(cluster, session):
    """The Direction tab's spikes and rate maps: +y runs, -y runs and both
    (key 0). Spikes go to their nearest frame among every timestamped row
    (session.run_frame_ms), as in cbm-direction, and count only when that
    frame is in a run of the key's direction."""
    t = cluster.spike_times_ms
    t = t[(t >= session.run_frame_ms[0]) & (t <= session.run_frame_ms[-1])]
    idx = place_field.align_spikes_indices(t, session.run_frame_ms)
    spike_dir = session.run_direction[idx]
    for key in (0, direction.PLUS, direction.MINUS):
        mask = (spike_dir != 0) if key == 0 else (spike_dir == key)
        sx, sy = session.run_x[idx[mask]], session.run_y[idx[mask]]
        cluster.dir_spike_x[key], cluster.dir_spike_y[key] = sx, sy
        rate_map, _ = place_field.compute_rate_map(
            sx, sy, session.direction_stats[key].occupancy_time,
            session.x_edges, session.y_edges, config.MIN_OCCUPANCY_S)
        cluster.dir_rate_maps[key] = rate_map
        cluster.dir_rate_maps_upsampled[key] = place_field.upsample_rate_map(
            rate_map, factor=config.UPSAMPLE_FACTOR)


def _behavior_maps(cluster, session, spike_x, spike_y, spike_epoch, spike_hmm):
    """'raw'/'smoothed' -> (epoch-colored, HMM-colored or None) RGBA images
    of the cluster's whole-session rate map (raw, and upsampled exactly as
    the other tabs), on the other tabs' shared scale - see
    behavior_map.colored_rate_map."""
    edges = (session.x_edges, session.y_edges)
    state_spikes = [
        behavior_map.state_counts(spike_x, spike_y, spike_epoch, len(config.EPOCHS), *edges),
        None if spike_hmm is None else
        behavior_map.state_counts(spike_x, spike_y, spike_hmm, config.N_HMM_STATES, *edges),
    ]
    colors = [behavior_map.EPOCH_COLORS, behavior_map.SNIFF3_COLORS]
    vmax = float(np.nanmax(cluster.rate_map_upsampled))  # as _PlaceFieldPlotBase.set_cluster
    rows = [('raw', cluster.rate_map.T, 1),
            ('smoothed', cluster.rate_map_upsampled, config.UPSAMPLE_FACTOR)]
    return {key: tuple(None if s_k is None else
                       behavior_map.colored_rate_map(rate, s_k, cols, vmax, upsample=up)
                       for s_k, cols in zip(state_spikes, colors))
            for key, rate, up in rows}
