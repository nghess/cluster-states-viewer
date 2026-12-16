from pathlib import Path

# Root directory containing all session data: <DEFAULT_BASE_DIR>/<experiment>/.
# Both are editable in the GUI's data-source row; these are just the defaults.
DEFAULT_BASE_DIR = Path('E:/')

# Experiments selectable in the GUI - each a subdirectory of the base dir.
EXPERIMENTS = ['cbm-odor', 'cbm-vision', 'cbm-multisensory', 'cbm-null']
DEFAULT_EXPERIMENT = 'cbm-odor'

# Subdirectories of the data root, mirrored by <animal>/<session>/.
BONSAI_SUBDIR = 'bonsai'  # unused directly (no video needed here) - kept for parity
EVENTS_SUBDIR = 'events'  # <data_root>/events/<animal>/<session>/events.csv
HC_SUBDIR = 'hc-ks'        # <data_root>/hc-ks/<animal>/<session>/ (hippocampus)
OB_SUBDIR = 'ob-ks'        # <data_root>/ob-ks/<animal>/<session>/ (olfactory bulb)

# Brain regions to load clusters from: (key, subdir, display label).
REGIONS = [
    ('hc', HC_SUBDIR, 'HC'),
    ('ob', OB_SUBDIR, 'OB'),
]

EVENTS_GLOB = 'events.csv'

# events.csv column prefix (<POSITION_POINT>_x/_y) used for place-field
# spatial binning - the sleap-tracked centroid, not Bonsai's real-time
# bonsai_centroid (that one's for cbm-viewer's video overlay instead).
POSITION_POINT = 'nose'

# events.csv column prefix of the point whose velocity gives the direction of
# travel on the Direction tab (cbm-direction's BODY): the body centroid, since
# the nose scans from side to side while the body moves.
BODY_POINT = 'centroid'

# events.csv column holding position timestamps, in the *ephys* clock -
# not 'bonsai_ts' (Bonsai's wall clock). spike_times.npy is recorded on the
# ephys/Kilosort sample clock, so alignment must go through this column.
TIMESTAMP_COLUMN = 'timestamp_ms'

# events.csv column holding each frame's trial-flip state (0/1/2) and the
# trial number it belongs to - used to split place fields by state below.
FLIP_STATE_COLUMN = 'flip_state'
TRIAL_NUMBER_COLUMN = 'trial_number'

# The trial-flip states to plot, in display order. flip_state is constant
# across a whole trial, so this splits the session's tracked frames (and
# each cluster's spikes) into up to three independent place fields.
FLIP_STATES = [0, 1, 2]

# events.csv columns used to derive the behavioral epoch (search /
# retrieval / consumption) a frame falls in - see place_field.compute_epochs.
BONSAI_TS_COLUMN = 'bonsai_ts'
TARGET_CELL_COLUMN = 'target_cell'
POKE_LEFT_COLUMN = 'poke_left'
POKE_RIGHT_COLUMN = 'poke_right'
ITI_COLUMN = 'iti'

# Behavioral epochs to plot, in display order - index must match
# place_field.EPOCH_SEARCH/EPOCH_RETRIEVAL/EPOCH_CONSUMPTION.
EPOCHS = ['search', 'retrieval', 'consumption']

# Any gap this long (seconds) or longer between poke pulses within a consumption
# bout ends consumption at the earlier pulse - see
# place_field.compute_epochs. The animal typically
# re-pokes every ~100-300ms while actively consuming (licking); a longer gap
# usually means it left the port and wandered elsewhere before poking again.
CONSUMPTION_GAP_TOLERANCE_S = 0.5

# Kilosort spike_times.npy sample rate (Hz), for converting samples -> ms.
SAMPLING_RATE_HZ = 30000.0

# Clusters below this whole-session spike count are excluded before place
# fields are even computed (too few spikes for a meaningful rate map).
MIN_SPIKES = 250

# Cluster labels to include (from cluster_info.tsv's 'group', falling back
# to 'KSLabel' when a cluster hasn't been manually reviewed in phy).
# 'noise' is always excluded.
INCLUDE_LABELS = ('good', 'mua')

# Known physical arena extent (pixels), used as fixed spatial bin edges.
# Tracked positions occasionally jitter slightly outside this envelope
# (SLEAP noise near the arena walls), but bins should tile the actual
# arena rather than stretch to whatever the noisy tracked extent happens
# to be for a given session.
#
# The nominal arena is 888x1968, but the tracked nose rarely reaches the
# top/bottom wall - checked across 152 sessions, the Y margin is at least
# ~28px in 151 of them (median ~41px at the bottom, ~61px at the top; one
# outlier session comes within 6px). Y is cropped by a fixed amount on each
# side (25px bottom, 35px top) so the arena box is tight to where the animal
# actually goes, without making the box itself session-dependent - X already
# fills its own bounds to within ~5-24px, so it's left uncropped.
ARENA_X_RANGE_PX = (0, 888)
ARENA_Y_RANGE_PX = (25, 1933)

# Spatial bin size in pixels for occupancy/rate maps.
BIN_SIZE_PX = 153  # 129/2.54cm 50.7/cm

# Spatial bins visited less than this many seconds are excluded (NaN in the rate map).
MIN_OCCUPANCY_S = 0.1

# Zoom factor for the display-only upsampled/smoothed rate map.
UPSAMPLE_FACTOR = 8

# Sniff-HMM states, from cbm-hmm's frame-by-frame export:
# <data_root>/<HMM_SUBDIR>/<animal>/<session>/<HMM_FILE>, joined to
# events.csv on HMM_FRAME_COLUMN. Frames with no state are left out of the
# Behavioral State tab's HMM coloring (their spikes still count toward the rate).
HMM_SUBDIR = 'output/hmm'
HMM_FILE = 'sniff_hmm_3state.csv'
HMM_FRAME_COLUMN = 'frame_idx'
HMM_STATE_COLUMN = 'sniff_hmm_state'
N_HMM_STATES = 3

# Per-cluster SSI from cbm-ssi's master tables (d:/code/cbm-ssi/ssi.py):
# <data_root>/<region><STATS_SUFFIX>/<animal>/<session>/<SSI_FILE>, one row per
# unit_id, search epoch only. '_noports' leaves out the water-port bins and
# every frame with a port poked; 'ssi' includes them. Missing file/row, or a
# spike count that has changed since -> SSI shown as '-' in the table.
STATS_SUFFIX = '-stats'
SSI_FILE = 'ssi.csv'
SSI_COLUMN = 'ssi_noports'

# Units flagged as a common signal are left out (decided Dec 8, 2026, for
# every cbm analysis): cbm-qc's <data_root>/<region><STATS_SUFFIX>/<animal>/
# <session>/<FLAG_FILE>, rows whose 'flag' is True (wire_r >= 0.95 and
# all_evenness >= 0.6). As cbmcore's load_units, a flag counts only while the
# cluster's spike count still matches the table's n_spikes; otherwise the
# unit is kept and the status bar says the flags are out of date.
FLAG_FILE = 'common_signal.csv'

# colorcet colormap used for rate-map panels (see colorcet.com for the full
# list of names, e.g. 'fire', 'bmy', 'kbc').
RATE_MAP_CMAP = 'fire'

# Trajectory & Spike Positions panel marker styling.
TRAJECTORY_COLOR = 'C0'
TRAJECTORY_MARKER_ALPHA = 0.1
SPIKE_COLOR = 'red'
SPIKE_MARKER_ALPHA = TRAJECTORY_MARKER_ALPHA  # matches the trajectory markers

# Direction tab: cbm-direction's run colors (cbmdir.plots PLUS_COLOR /
# MINUS_COLOR). Its trajectory panels draw no spike markers.
PLUS_Y_COLOR = '#C44E52'   # runs toward the high-y end (+y)
MINUS_Y_COLOR = '#4C72B0'  # runs toward the low-y end (-y)

# Spacing (pixels) between tick marks on every spatial Head-X/Head-Y panel -
# kept equal on both axes so distances read the same regardless of which
# axis you're looking at.
TICK_SPACING_PX = 250
