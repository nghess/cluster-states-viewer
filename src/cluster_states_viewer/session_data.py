"""Discovers sessions and loads one session's position tracking (plus its
per-frame trial-flip state) and Kilosort/phy cluster data (both brain
regions). Place fields themselves are computed by place_field_worker.py,
since that's slow enough to want a background thread.
"""
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from . import config, direction, place_field


@dataclass
class ClusterInfo:
    cluster_id: int      # original Kilosort/phy cluster id
    region: str            # 'hc' or 'ob'
    label: str              # 'good' or 'mua'
    best_channel: int | None
    n_spikes: int           # whole-session spike count
    spike_times_ms: np.ndarray  # ephys-clock ms, whole session (not yet window-restricted)

    # filled in by place_field_worker.py, pooled across every epoch/flip
    # state - used only for the SI column, not plotted anywhere anymore:
    spike_x: np.ndarray | None = None
    spike_y: np.ndarray | None = None
    spike_hist: np.ndarray | None = None      # raw spike-count histogram
    rate_map: np.ndarray | None = None            # whole-session rate map (spikes/sec)
    rate_map_upsampled: np.ndarray | None = None  # ...and its upsampled/smoothed version
    si: float = float('nan')                      # Skaggs SI (bits/spike), full-session rate map only
    ssi: float = float('nan')                     # search-epoch SSI from cbm-ssi's ssi.csv (NaN if absent)

    # filled in by place_field_worker.py, restricted to the search epoch
    # only - the Flip State tab's top-row rate map/color-scale reference:
    search_rate_map: np.ndarray | None = None
    search_rate_map_upsampled: np.ndarray | None = None

    # filled in by place_field_worker.py, one entry per config.FLIP_STATES
    # value - restricted to the search epoch (see ClusterSessionData):
    rate_maps: dict = field(default_factory=dict)             # state -> rate map (spikes/sec)
    rate_maps_upsampled: dict = field(default_factory=dict)   # state -> upsampled rate map

    # filled in by place_field_worker.py, one entry per config.EPOCHS index:
    epoch_rate_maps: dict = field(default_factory=dict)            # epoch idx -> rate map (spikes/sec)
    epoch_rate_maps_upsampled: dict = field(default_factory=dict)  # epoch idx -> upsampled rate map
    epoch_spike_x: dict = field(default_factory=dict)               # epoch idx -> spike x positions
    epoch_spike_y: dict = field(default_factory=dict)               # epoch idx -> spike y positions

    # filled in by place_field_worker.py for the Direction tab, keyed by
    # direction.PLUS (+y runs), direction.MINUS (-y runs) and 0 (both):
    dir_spike_x: dict = field(default_factory=dict)              # key -> spike x positions on those runs
    dir_spike_y: dict = field(default_factory=dict)              # key -> spike y positions
    dir_rate_maps: dict = field(default_factory=dict)            # key -> rate map (spikes/sec)
    dir_rate_maps_upsampled: dict = field(default_factory=dict)  # key -> upsampled rate map

    # filled in by place_field_worker.py for the Behavioral State tab:
    # 'raw'/'smoothed' -> (epoch-colored, HMM-colored or None) RGBA rate maps
    behavior_maps: dict = field(default_factory=dict)


@dataclass
class GroupStats:
    """Occupancy/duration/trial-count for one subset of a session's tracked
    frames - either one flip_state value or one behavioral epoch."""
    key: int
    occupancy_time: np.ndarray  # seconds per spatial bin, same edges as the session
    duration_s: float           # total tracked time in this group
    n_trials: int                # distinct trial_number values in this group
    n_runs: int = 0              # Direction tab only: number of runs in this group


def discover_sessions(data_root: Path):
    """(animal, session, events_path, hc_dir, ob_dir) tuples for every
    session with events.csv and at least one region's spike_times.npy.
    hc_dir/ob_dir are None when that region has no kilosort output here."""
    sessions = []
    events_root = data_root / config.EVENTS_SUBDIR
    if not events_root.is_dir():
        return sessions
    for animal_dir in sorted(events_root.iterdir()):
        if not animal_dir.is_dir():
            continue
        for sess_dir in sorted(animal_dir.iterdir()):
            events_path = sess_dir / config.EVENTS_GLOB
            if not events_path.exists():
                continue

            region_dirs = {}
            for key, subdir, _label in config.REGIONS:
                region_dir = data_root / subdir / animal_dir.name / sess_dir.name
                if (region_dir / 'spike_times.npy').exists():
                    region_dirs[key] = region_dir

            if not region_dirs:
                continue
            sessions.append((animal_dir.name, sess_dir.name, events_path,
                              region_dirs.get('hc'), region_dirs.get('ob')))
    return sessions


def _read_label_column(path: Path) -> dict:
    """Read a phy cluster_*.tsv label file into {cluster_id: label}, using
    whichever of 'group'/'KSLabel' is actually the header - cluster_group.tsv
    is headed 'KSLabel' (and lists every cluster) until someone actually
    curates in phy, at which point it's headed 'group' and lists only the
    clusters that were manually reviewed."""
    df = pd.read_csv(path, sep='\t')
    label_col = 'group' if 'group' in df.columns else 'KSLabel'
    return dict(zip(df['cluster_id'].astype(int), df[label_col]))


def load_region_clusters(region_dir: Path, region_key: str) -> list[ClusterInfo]:
    """Load one region's Kilosort/phy output, keeping only clusters labeled
    per config.INCLUDE_LABELS with at least config.MIN_SPIKES spikes.

    Deliberately does not use cluster_info.tsv - that file is only written
    once a session has been manually opened in phy (verified: several
    sessions here never have it). cluster_KSLabel.tsv (automatic, always
    present) is the base label; cluster_group.tsv overrides it per-cluster
    wherever that file is actually headed 'group' (i.e. curation happened),
    so every cluster ends up labeled good/mua/noise with 'noise' only ever
    coming from manual curation.
    """
    spike_times = np.load(region_dir / 'spike_times.npy').flatten()
    spike_clusters = np.load(region_dir / 'spike_clusters.npy').flatten()
    templates = np.load(region_dir / 'templates.npy')

    labels = _read_label_column(region_dir / 'cluster_KSLabel.tsv')
    group_path = region_dir / 'cluster_group.tsv'
    if group_path.exists():
        group_df = pd.read_csv(group_path, sep='\t')
        if 'group' in group_df.columns:
            labels.update(dict(zip(group_df['cluster_id'].astype(int), group_df['group'])))

    clusters = []
    for cluster_id, label in labels.items():
        if label not in config.INCLUDE_LABELS:
            continue

        mask = spike_clusters == cluster_id
        n_spikes = int(mask.sum())
        if n_spikes < config.MIN_SPIKES:
            continue

        cluster_spike_times_ms = spike_times[mask] / (config.SAMPLING_RATE_HZ / 1000.0)

        best_channel = None
        if cluster_id < len(templates):
            template = templates[cluster_id]
            best_channel = int(np.argmax(np.max(np.abs(template), axis=0)))

        clusters.append(ClusterInfo(
            cluster_id=cluster_id, region=region_key, label=label,
            best_channel=best_channel, n_spikes=n_spikes,
            spike_times_ms=cluster_spike_times_ms,
        ))
    return clusters


def _load_hmm_states(events_path: Path, events: pd.DataFrame):
    """Per-frame sniff-HMM state (-1 where the frame has none) for the
    tracked frames in `events`, joined on frame_idx, plus a short status
    string. Returns (None, reason) if the HMM export is missing.
    events.csv lives at <data_root>/events/<animal>/<session>/, and the HMM
    export at <data_root>/<HMM_SUBDIR>/<animal>/<session>/."""
    sess_dir = events_path.parent
    hmm_path = (sess_dir.parents[2] / config.HMM_SUBDIR / sess_dir.parent.name
                / sess_dir.name / config.HMM_FILE)
    if not hmm_path.exists():
        return None, 'No sniff HMM file'
    if config.HMM_FRAME_COLUMN not in events.columns:
        return None, f'No {config.HMM_FRAME_COLUMN} in events.csv'
    hmm = pd.read_csv(hmm_path, usecols=[config.HMM_FRAME_COLUMN, config.HMM_STATE_COLUMN])
    lookup = hmm.drop_duplicates(config.HMM_FRAME_COLUMN).set_index(config.HMM_FRAME_COLUMN)[
        config.HMM_STATE_COLUMN]
    state = events[config.HMM_FRAME_COLUMN].map(lookup).fillna(-1).astype(int).to_numpy()
    return state, ''


def _load_ssi_lookup(events_path: Path, animal: str, session: str) -> dict:
    """(region, cluster_id) -> (SSI, whole-session spike count) for this
    session, from cbm-ssi's ssi.csv of each region. Regions without one
    (e.g. a session that hasn't been scored yet) have no entries."""
    data_root = events_path.parent.parents[2]
    lookup = {}
    for region, _subdir, _label in config.REGIONS:
        path = data_root / f'{region}{config.STATS_SUFFIX}' / animal / session / config.SSI_FILE
        if path.exists():
            df = pd.read_csv(path, usecols=['unit_id', 'n_spikes', config.SSI_COLUMN])
            lookup.update({(region, int(u)): (float(v), int(n)) for u, v, n in
                           zip(df['unit_id'], df[config.SSI_COLUMN], df['n_spikes'])})
    return lookup


def _load_flags(region_dir: Path, region_key: str) -> dict:
    """{cluster_id: n_spikes} of the units cbm-qc flags as a common signal
    in this region's common_signal.csv ({} without the file or its 'flag'
    column), as cbmcore.units.flagged_units. region_dir is
    <data_root>/<region>-ks/<animal>/<session>."""
    path = (region_dir.parents[2] / f'{region_key}{config.STATS_SUFFIX}'
            / region_dir.parent.name / region_dir.name / config.FLAG_FILE)
    if not path.exists():
        return {}
    df = pd.read_csv(path)
    if 'flag' not in df.columns:
        return {}
    df = df[df['flag'].isin([True, 'True'])]
    return dict(zip(df['unit_id'].astype(int), df['n_spikes'].astype(int)))


def _has_phy_curation_file(region_dir: Path) -> bool:
    """cluster_info.tsv is only written once a session has been manually
    opened in phy - its absence means the region's cluster labels are
    Kilosort's automatic KSLabel only, never reviewed by a person."""
    return (region_dir / 'cluster_info.tsv').exists()


class ClusterSessionData:
    def __init__(self, animal: str, session: str, events_path: Path,
                 hc_dir: Path | None, ob_dir: Path | None):
        self.animal = animal
        self.session = session
        self.events_path = events_path

        x_col, y_col = f'{config.POSITION_POINT}_x', f'{config.POSITION_POINT}_y'
        bx_col, by_col = f'{config.BODY_POINT}_x', f'{config.BODY_POINT}_y'
        needed = {config.TIMESTAMP_COLUMN, x_col, y_col, bx_col, by_col,
                  config.FLIP_STATE_COLUMN, config.TRIAL_NUMBER_COLUMN,
                  config.BONSAI_TS_COLUMN, config.TARGET_CELL_COLUMN, config.POKE_LEFT_COLUMN,
                  config.POKE_RIGHT_COLUMN, config.ITI_COLUMN, config.HMM_FRAME_COLUMN}
        events = pd.read_csv(events_path, usecols=lambda c: c in needed)
        # Epoch is computed on the full event stream in Bonsai time order,
        # before the position-tracking dropna below, so a dropped-tracking
        # frame can never hide a target/poke/iti transition from the state
        # machine (see place_field.compute_epochs).
        ordered = events.sort_values(config.BONSAI_TS_COLUMN, kind='stable')
        labels = place_field.compute_epochs(
            ordered[config.BONSAI_TS_COLUMN].to_numpy(dtype=float),
            ordered[config.TARGET_CELL_COLUMN].isna().to_numpy(),
            (ordered[config.POKE_LEFT_COLUMN].isin([True, 'True']) |
             ordered[config.POKE_RIGHT_COLUMN].isin([True, 'True'])).to_numpy(),
            ordered[config.ITI_COLUMN].isin([True, 'True']).to_numpy(),
            config.CONSUMPTION_GAP_TOLERANCE_S)
        events['_epoch'] = pd.Series(labels, index=ordered.index)
        events = events.dropna(subset=[config.TIMESTAMP_COLUMN])
        events = events.sort_values(config.TIMESTAMP_COLUMN, kind='stable')
        # The Direction tab's runs are labeled on every timestamped row, as
        # cbm-direction does (cbmcore's load_events): the body's velocity and
        # the frame gaps that break it come from the full table, before
        # frames without a tracked nose are dropped below.
        self._label_runs(events, x_col, y_col, bx_col, by_col)
        events = events.dropna(subset=[x_col, y_col])

        self.frame_ms = events[config.TIMESTAMP_COLUMN].to_numpy(dtype=float)
        self.x = events[x_col].to_numpy(dtype=float)
        self.y = events[y_col].to_numpy(dtype=float)
        self.flip_state = events[config.FLIP_STATE_COLUMN].to_numpy()
        self.trial_number = events[config.TRIAL_NUMBER_COLUMN].to_numpy()
        self.epoch = events['_epoch'].to_numpy()
        target_set = events[config.TARGET_CELL_COLUMN].notna().to_numpy()
        in_iti = events[config.ITI_COLUMN].isin([True, 'True']).to_numpy()
        self.hmm_state, self.hmm_status = _load_hmm_states(events_path, events)

        # Bin edges tile the known fixed arena extent (not the tracked
        # positions' own min/max), so they're the same across every session
        # and shared across every cluster and every per-state rate map here.
        self.x_edges, self.y_edges = place_field.make_bin_edges(
            config.ARENA_X_RANGE_PX, config.ARENA_Y_RANGE_PX, config.BIN_SIZE_PX)
        self.occupancy_time, self.time_per_frame_s = place_field.compute_occupancy(
            self.frame_ms, self.x, self.y, self.x_edges, self.y_edges)
        self.p_i = (self.occupancy_time / np.sum(self.occupancy_time)).flatten()

        # The Flip State tab is scoped to the search epoch only (search +
        # ITI), so every flip-state's occupancy/duration/trial-count below is
        # restricted to search frames, not the whole session.
        self.search_mask = self.epoch == place_field.EPOCH_SEARCH
        search_mask = self.search_mask
        self.search_occupancy_time = place_field.occupancy_from_positions(
            self.x[search_mask], self.y[search_mask],
            self.x_edges, self.y_edges, self.time_per_frame_s)

        # The flip-state maps use active search only (target set, ITI off):
        # ITI frames still carry the previous trial's flip_state.
        self.active_search_mask = search_mask & target_set & ~in_iti
        self.flip_state_stats: dict[int, GroupStats] = {}
        for state in config.FLIP_STATES:
            mask = (self.flip_state == state) & self.active_search_mask
            occ = place_field.occupancy_from_positions(
                self.x[mask], self.y[mask], self.x_edges, self.y_edges, self.time_per_frame_s)
            n_trials = int(np.unique(self.trial_number[mask]).size) if mask.any() else 0
            self.flip_state_stats[state] = GroupStats(
                key=state, occupancy_time=occ, duration_s=float(occ.sum()), n_trials=n_trials)

        self.epoch_stats: dict[int, GroupStats] = {}
        for i in range(len(config.EPOCHS)):
            mask = self.epoch == i
            occ = place_field.occupancy_from_positions(
                self.x[mask], self.y[mask], self.x_edges, self.y_edges, self.time_per_frame_s)
            n_trials = int(np.unique(self.trial_number[mask]).size) if mask.any() else 0
            self.epoch_stats[i] = GroupStats(
                key=i, occupancy_time=occ, duration_s=float(occ.sum()), n_trials=n_trials)

        # Direction tab: +y runs, -y runs and both (key 0), on run frames only.
        self.direction_stats: dict[int, GroupStats] = {}
        for key in (0, direction.PLUS, direction.MINUS):
            mask = (self.run_direction != 0) if key == 0 else (self.run_direction == key)
            occ = place_field.occupancy_from_positions(
                self.run_x[mask], self.run_y[mask], self.x_edges, self.y_edges, self.time_per_frame_s)
            n_trials = int(np.unique(self.run_trial[mask]).size) if mask.any() else 0
            self.direction_stats[key] = GroupStats(
                key=key, occupancy_time=occ, duration_s=float(occ.sum()), n_trials=n_trials,
                n_runs=int(np.unique(self.run_id[mask]).size))

        # Region keys present but missing phy's manually-curated cluster_info.tsv
        # (labels for these come from Kilosort's automatic KSLabel only) -
        # surfaced as a flag in the UI.
        self.uncurated_regions: list[str] = []

        # Units flagged as a common signal are left out (config.FLAG_FILE):
        # flagged holds the (region, cluster_id) left out, stale_flags those
        # kept because their spike count no longer matches the flag table.
        self.clusters: list[ClusterInfo] = []
        self.flagged: list[tuple[str, int]] = []
        self.stale_flags: list[tuple[str, int]] = []
        for key, region_dir in (('hc', hc_dir), ('ob', ob_dir)):
            if region_dir is None:
                continue
            flags = _load_flags(region_dir, key)
            for c in load_region_clusters(region_dir, key):
                if c.cluster_id not in flags:
                    self.clusters.append(c)
                elif flags[c.cluster_id] == c.n_spikes:
                    self.flagged.append((key, c.cluster_id))
                else:
                    self.stale_flags.append((key, c.cluster_id))
                    self.clusters.append(c)
            if not _has_phy_curation_file(region_dir):
                self.uncurated_regions.append(key)

        ssi_lookup = _load_ssi_lookup(events_path, animal, session)
        for cluster in self.clusters:
            ssi, n_spikes = ssi_lookup.get((cluster.region, cluster.cluster_id), (float('nan'), None))
            if n_spikes == cluster.n_spikes:  # else the file is from another spike sorting
                cluster.ssi = ssi

    def _label_runs(self, events: pd.DataFrame, x_col, y_col, bx_col, by_col):
        """cbm-direction's +y / -y runs (direction.run_direction) on every
        timestamped row of events (sorted by timestamp_ms), kept as the
        run_* arrays: spikes are assigned to the nearest of these frames."""
        t_ms = events[config.TIMESTAMP_COLUMN].to_numpy(dtype=float)
        poke = (events[config.POKE_LEFT_COLUMN].isin([True, 'True']) |
                events[config.POKE_RIGHT_COLUMN].isin([True, 'True'])).to_numpy()
        sniff_path = direction.sniff_file(self.events_path.parent.parents[2], self.animal, self.session)
        sniff_rate = None if sniff_path is None else direction.load_sniff_rate(sniff_path, t_ms)
        self.sniff_status = '' if sniff_path is not None else 'no sniff file, so no sniff-rate requirement'
        self.run_frame_ms = t_ms
        self.run_x = events[x_col].to_numpy(dtype=float)
        self.run_y = events[y_col].to_numpy(dtype=float)
        self.run_trial = events[config.TRIAL_NUMBER_COLUMN].to_numpy(dtype=float)
        self.run_direction = direction.run_direction(
            t_ms, self.run_x, self.run_y,
            events[bx_col].to_numpy(dtype=float), events[by_col].to_numpy(dtype=float),
            self.run_trial, events['_epoch'].to_numpy() == place_field.EPOCH_SEARCH, poke, sniff_rate)
        self.run_id = direction.run_ids(self.run_direction, t_ms)
