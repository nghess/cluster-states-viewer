# cluster-states-viewer

Desktop viewer for cbm-odor sessions' spike-sorted clusters, split two
different ways: by trial-flip state and by behavioral epoch. Loads a
session's hippocampus (`hc-ks`) and olfactory-bulb (`ob-ks`) Kilosort/phy
output, computes each cluster's place field split each way, and shows them
in a sortable table with four plot tabs.

This is a variant of `cluster-viewer` that skips the shuffle-null
significance test (SSI) - though it still reports the Skaggs SI itself for
the full-session rate map - and instead splits the place field into a
separate rate map per group.

## Setup

```
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Run

```
.venv\Scripts\python.exe src\cluster_states_viewer\main.py
```

Pick an animal/session and click Load. Sessions are discovered from
`<DATA_ROOT>/<EVENTS_SUBDIR>/<animal>/<session>/events.csv` (position
tracking) paired with `<DATA_ROOT>/<HC_SUBDIR|OB_SUBDIR>/<animal>/<session>/`
(Kilosort/phy output for each brain region) - a session needs events.csv
and at least one region present. Data root and subdirectory names are set
in `src/cluster_states_viewer/config.py`.

## What it shows

- On Load, every `good`/`mua` cluster (per phy's `group` label, falling
  back to Kilosort's automatic `KSLabel` for clusters nobody's manually
  reviewed; `noise` is always excluded) from both regions has its place
  field computed on a background thread. Units cbm-qc flags as a common
  signal are left out (decided Dec 8, 2026, for every cbm analysis): the
  rows flagged in `<DATA_ROOT>/<region>-stats/<animal>/<session>/common_signal.csv`,
  as `cbmcore.load_units` does, and only while the cluster's spike count
  still matches the table's (otherwise it is kept and the status bar says
  the flags are out of date). The status bar gives the number left out.
- A sortable table (Cluster, Region, Label, Channel, N Spikes, SI) - click a
  row, or use the up/down arrow keys once a row is selected, to plot that
  cluster. SI is the Skaggs spatial information (bits/spike) of the
  full-session rate map only (no per-state SI, no significance test).
- Four plot tabs. The first two are built around the same top row (pooled across the
  whole session, as in cluster-viewer): trajectory + spike-position
  overlay, occupancy histogram, and the full-session rate map (the same
  place field cluster-viewer shows). Each tab's bottom row splits that
  place field a different way:
  - **Flip State** tab: one rate map per `flip_state` value (0, 1, 2), from
    active search only (search epoch, target set, ITI off), because ITI frames
    still carry the previous trial's `flip_state`. A spike's state comes from
    its nearest tracked frame's `flip_state`.
  - **Task Epoch** tab: one rate map per behavioral epoch - **search** (ITI
    + search, until the target is found), **retrieval** (target found until
    the animal pokes a reward port), and **consumption** (poke until the next
    ITI begins, within 0.5 s of a poke). `place_field.compute_epochs` labels
    every frame. It is a copy of `cbmcore.epochs.label_epochs`, kept here
    because this viewer's environment may not have cbmcore, so change the two
    together. A find with no recorded poke before the ITI is *unsplit* and
    appears in no epoch's map.
  - **Behavioral State** tab: the full-session rate map (the same raw
    and upsampled maps, on the same Spikes/Sec scale, as the other tabs),
    plain and colored by the task epoch and the 3-state sniff-HMM state
    that the cluster's spikes in each bin came from. This follows cbm-qc's
    `2_color_maps.ipynb`, section 4. Each bin's brightness is its rate; its
    hue mixes the states' colors as light in proportion to their spikes
    there. Epochs are red/green/blue and HMM states yellow/cyan/magenta, so
    a bin whose spikes came equally from all three states is white, and one
    whose spikes came from a single state shows that state's color. The top
    row shows the raw bins; the bottom row shows the upsampled maps. HMM
    states come from
    `<DATA_ROOT>/output/hmm/<animal>/<session>/sniff_hmm_3state.csv`, joined to
    frames on `frame_idx`. If that file is missing, the HMM column says so.
  - **Direction** tab: cbm-direction's +y and -y runs, the frames its
    models are fit on (`cbmdir.data`'s model frames and `segments`). Columns
    are all runs, +y runs and -y runs; the top row draws each run's nose
    trajectory as its own line (+y red, -y blue, cbm-direction's colors),
    without spike markers (each title gives the spike count), the bottom row
    the rate maps. A run frame is
    trial >= 1, search epoch, the body centroid moving >= 2 cm/s (smoothed
    over 3 frames within stretches without a gap over 100 ms), the nose in
    the place box, with a sniff rate from cbm-sniff's `sniff_params`, and
    away from the water ports (nose outside either port's 129 px bin, no
    port poked). +y is the centroid's vy > 0, however sideways; a run is an
    unbroken stretch of one direction. There is no directionality criterion,
    so every run frame is +y or -y and All Runs is exactly their union;
    frames that fail the criteria above (about 40% of search time, mostly
    slow movement at the arena's ends and the ports) are in no panel. `direction.py` copies this from
    `cbmdir/data.py` (no cbmcore here), so change the two together; on
    9005-x3 its frames, directions, run ids and per-direction spike counts
    match cbmdir's exactly (Dec 15, 2026). A session without a sniff file
    gets its runs without the sniff requirement, and says so. Spikes go to
    their nearest timestamped frame, tracked or not, as in cbm-direction.
    The rate maps use this viewer's bins, not cbm-direction's 129 px grid,
    and share a scale of their own (the highest of the three), not the
    whole-session map's, because the run frames leave out the ports.
  In the first two tabs, each group's own occupancy normalizes its rate map - bin
  edges and the color scale (taken from the full-session map) are shared
  across every panel so they stay directly comparable. Each bottom-row
  subplot title includes that group's total tracked duration (seconds) and
  number of trials.
- The overall plot title (shown on both tabs) includes the animal/session
  and the selected cluster's id/region.

Position tracking uses `events.csv`'s sleap-tracked `centroid_x/y` and its
`timestamp_ms` column - the *ephys*-clock timestamp (not `bonsai_ts`, which
is Bonsai's own wall clock), since spike times from `spike_times.npy` are on
the ephys/Kilosort sample clock and need to be compared against something
in that same clock domain.

## Known limitations / next steps

- Spatial bins use a fixed pixel size (`config.BIN_SIZE_PX`, ~1cm) with
  arena bounds auto-derived from the tracked positions, rather than a fixed
  bin count or a hand-set arena rectangle.
- No cross-region or cross-session comparison views; one session's clusters
  at a time.
- No SSI/significance test of its own. The SSI column is read from cbm-ssi's
  `<DATA_ROOT>/<region>-stats/<animal>/<session>/ssi.csv` (`config.SSI_COLUMN`:
  search epoch, without the water ports).
# cluster-states-viewer
