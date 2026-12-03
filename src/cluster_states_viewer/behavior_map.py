"""Rate maps colored by behavioral state, for the Behavioral State tab - the
approach of cbm-qc's 2_color_maps.ipynb section 4 ("A rate map colored by
state"), with the parts of qc/colors.py it uses ported here.

The cluster's rate map - the very same raw and upsampled maps the other
tabs draw, on the same Spikes/Sec scale - is colored by the task epoch, or
sniff-HMM state, that its firing in each bin came from: each bin's
brightness is its rate over the shared vmax, its hue the mix of the states'
colors in proportion to each state's spikes there. The colors are two
offset triads on the HSV wheel (epochs red/green/blue, sniff HMM
yellow/cyan/magenta); each triad adds to white, so mixing them as light (in
linear RGB) shows a bin whose spikes came equally from all three states as
white, and one whose spikes came from one state alone in that state's color.

Arrays here are (ny, nx) - image layout, rows = y, as the transposed rate
maps are drawn - unlike place_field.py's (nx, ny) histograms.
"""
import numpy as np

# The reference triads (cbm-qc qc/colors.py EPOCH_COLORS / SNIFF3_COLORS).
EPOCH_COLORS = ['#ff0000', '#00ff00', '#0000ff']   # search, retrieval, consumption
SNIFF3_COLORS = ['#ffff00', '#00ffff', '#ff00ff']  # sniff HMM state 0, 1, 2
SNIFF3_LABELS = ['state 0', 'state 1', 'state 2']


def _lin(h):
    """Linear RGB of a hex color."""
    s = np.array([int(h.lstrip('#')[i:i + 2], 16) / 255 for i in (0, 2, 4)])
    return np.where(s <= 0.04045, s / 12.92, ((s + 0.055) / 1.055) ** 2.4)


def _encode(rgb):
    """sRGB (0-1) of linear RGB values, clipped to 0-1."""
    rgb = np.clip(rgb, 0, 1)
    return np.where(rgb <= 0.0031308, 12.92 * rgb, 1.055 * rgb ** (1 / 2.4) - 0.055)


def state_counts(x, y, labels, n_states, x_edges, y_edges, weights=None):
    """(n_states, ny, nx) total weight (e.g. seconds) of each label
    0..n_states-1 in each 2-D bin. Other labels (e.g. -1, no state) count
    toward nothing."""
    x, y, labels = np.asarray(x, float), np.asarray(y, float), np.asarray(labels)
    w = np.ones(len(x)) if weights is None else np.broadcast_to(np.asarray(weights, float), x.shape)
    out = np.zeros((n_states, len(y_edges) - 1, len(x_edges) - 1))
    for k in range(n_states):
        m = labels == k
        out[k] = np.histogram2d(y[m], x[m], bins=(y_edges, x_edges), weights=w[m])[0]
    return out


def mix_states(counts, colors, brightness):
    """RGB image (ny, nx, 3), sRGB 0-1, of state weights (n_states, ny, nx).
    Each bin's hue is the states' colors added in linear RGB in proportion
    to their weights, scaled so the brightest channel is 1; its brightness
    is `brightness` (ny, nx), 0-1 (NaN black), multiplied onto the encoded
    sRGB color so it matches a plain gray colormap of the same values. Bins with no weight are
    black."""
    counts = np.asarray(counts, float)
    total = counts.sum(axis=0)
    lin = np.array([_lin(c) for c in colors])
    mix = np.einsum('kyx,kc->yxc', counts, lin)
    peak = mix.max(axis=-1, keepdims=True)
    hue = np.divide(mix, peak, out=np.zeros_like(mix), where=peak > 0)
    level = np.where(total > 0, np.clip(np.nan_to_num(np.asarray(brightness, float)), 0, 1), 0.0)
    # brightness applied after encoding, so a bin's brightest channel is
    # exactly its level - the value the grayscale rate map shows there
    return _encode(hue) * level[..., None]


def colored_rate_map(rate_yx, state_spikes, colors, vmax, upsample=1):
    """RGBA image (ny, nx, 4) of a rate map colored by state.

    rate_yx       : (ny, nx) rate map (spikes/sec), NaN where unvisited - the raw
                    map transposed, or place_field.upsample_rate_map's output
    state_spikes  : (n_states, ny_raw, nx_raw) raw spike counts per state
    upsample      : the factor rate_yx was upsampled by; the per-state
                    counts are zoomed by the same factor so the hue lines up

    Brightness is rate / vmax (clipped to 1) - so it follows the rate map
    exactly - and hue each state's share of the bin's spikes (the
    notebook's RATE_MIX = 'share'). The counts are zoomed linearly, not
    cubically like the rate map: hue is only their proportions, and cubic
    undershoot can drive every state to 0 near a peak, which would black
    out a bin with a nonzero rate. Unvisited (NaN) bins are transparent, as
    NaN bins are in the other tabs' rate maps."""
    weights = np.asarray(state_spikes, float)
    if upsample > 1:
        from scipy.ndimage import zoom
        weights = np.array([zoom(c, upsample, order=1)
                            for c in weights])
    level = rate_yx / vmax if vmax > 0 else np.zeros_like(rate_yx)
    rgb = mix_states(weights, colors, brightness=level)
    alpha = (~np.isnan(rate_yx)).astype(float)[..., None]
    return np.concatenate([rgb, alpha], axis=-1)


def mix_key(ax, colors, labels, n=40, fontsize=7, marker_size=6):
    """The key to a mixed image: a triangle with one state at each corner
    and every mix in between (equal parts, white, in the middle), outlined
    in black, on the axes' own (white) background."""
    from matplotlib.patches import Polygon

    corners = np.array([[0, 1], [-np.sqrt(3) / 2, -0.5], [np.sqrt(3) / 2, -0.5]])
    a, b = np.meshgrid(np.linspace(0, 1, n), np.linspace(0, 1, n))
    w = np.stack([a, b * (1 - a), (1 - a) * (1 - b)])
    img = mix_states(w, colors, brightness=np.ones(a.shape))
    xy = np.einsum('kyx,kd->yxd', w, corners)
    dots = ax.scatter(xy[..., 0].ravel(), xy[..., 1].ravel(), c=img.reshape(-1, 3), s=marker_size,
                      marker='h', linewidths=0)
    outline = Polygon(corners, closed=True, fill=False, edgecolor='black', linewidth=0.8, zorder=3)
    ax.add_patch(outline)
    dots.set_clip_path(outline)   # trims the hexagons' ragged edge to the outline
    for (cx, cy), lab in zip(corners, labels):
        ax.text(cx, 1.12 if cy > 0 else -0.68, lab, ha='center', va='bottom' if cy > 0 else 'top',
                fontsize=fontsize, color='black')
    ax.set_xlim(-1.75, 1.75)
    ax.set_ylim(-1.05, 1.45)
    ax.set_aspect('equal')
    ax.axis('off')
