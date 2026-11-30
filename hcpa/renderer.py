"""Pure continuous plasma visual & tensor renderer (structurally zero text/digits/axes).

Constructs RGB images directly from numpy arrays via PIL.Image.fromarray without any
font engine, text drawing, axis ticks, legends, shot IDs, or machine labels.
Canvas size is 512 x 384 (multiples of 32 for Qwen3.5-VL 16x16 patching + 2x2 merger).

Calibration guarantee (F2 / Option A):
  ALL 7 bands share an identical logarithmic height mapping:
      fill_h(u) = usable_h * (FILL_FLOOR_FRAC + FILL_SPAN_FRAC * u)
  where `u = (ln(v) - ln(lo_i)) / SHARED_LOG_SPAN` with `SHARED_LOG_SPAN = ln(32)` across
  every band (including `a_m`). Therefore, for ALL 7 channels:
      h_i(Y) - h_i(X) = (usable_h * FILL_SPAN_FRAC / ln(32)) * ln(v_i^Y / v_i^X)
  with identical pixel-per-e-fold sensitivity (~41.69 px/e-fold, ~28.90 px per doubling),
  canceling all additive offsets and channel anchors identically in every power-law ratio.
"""
from __future__ import annotations

import math

import numpy as np
from PIL import Image

from hcpa.physics_laws import OBSERVABLE_NAMES, PlasmaState

CANVAS_WIDTH = 512
CANVAS_HEIGHT = 384
DIVIDER_TOP = 188
DIVIDER_BOTTOM = 196
HALF_HEIGHT = DIVIDER_TOP  # 188 px for top (State X) and 188 px for bottom (State Y)

PAD_Y = 10
USABLE_HEIGHT = HALF_HEIGHT - 2 * PAD_Y  # 168 px
FILL_FLOOR_FRAC = 0.08
FILL_SPAN_FRAC = 0.86  # max fill = 0.94 * 168 = 157.92 px, keeping 10 px clean borders

# Seven continuous visual bands across width 512: 7 * 70 + 8 * 3 - 2 = 512 px.
BAND_WIDTH = 70
SEP_WIDTH = 3
BAND_STARTS: tuple[int, ...] = tuple(3 + i * (BAND_WIDTH + SEP_WIDTH) for i in range(7))

# Distinct, high-contrast color palette (RGB 0..255) matching VISUAL_CHANNEL_LEGEND.
BAND_COLORS: tuple[tuple[int, int, int], ...] = (
    (0, 220, 255),    # 0: cyan        -> n_e
    (255, 95, 35),    # 1: orange-red  -> T_e
    (45, 130, 255),   # 2: blue        -> B_T
    (235, 50, 220),   # 3: magenta     -> I_p
    (40, 225, 95),    # 4: green       -> a (minor radius)
    (250, 215, 30),   # 5: yellow      -> R_0 (major radius)
    (170, 80, 255),   # 6: purple      -> q_95 (edge safety factor)
)


def level_to_fill_height_px(level: float) -> float:
    """Shared vertical height mapping (px) used identically across ALL 7 bands."""
    return USABLE_HEIGHT * (FILL_FLOOR_FRAC + FILL_SPAN_FRAC * float(level))


def state_to_profile_tensor(state: PlasmaState, n_radial: int = 64) -> np.ndarray:
    """Return decorative 4-channel normalized radial profiles [4, n_radial] (not PDE solutions)."""
    rho = np.linspace(0.0, 1.0, n_radial, dtype=np.float32)
    norm = state.as_normalized_vector().astype(np.float32)
    ne_prof = norm[0] * (1.0 - 0.75 * rho ** 2) ** 1.2
    te_prof = norm[1] * (1.0 - 0.85 * rho ** 2) ** 1.5
    bt_prof = norm[2] / (1.0 + 0.30 * (rho - 0.5))
    j_prof = norm[3] * (1.0 - rho ** 2) ** (1.0 + norm[6])
    return np.stack([ne_prof, te_prof, bt_prof, j_prof], axis=0)


def _draw_filled_profile_band(
    canvas: np.ndarray,
    y0: int,
    h: int,
    x0: int,
    w: int,
    level: float,
    color: tuple[int, int, int],
    exponent: float,
) -> None:
    """Draw continuous profile band whose central peak height equals `level_to_fill_height_px(level)`."""
    fill_h = level_to_fill_height_px(level)
    xs = np.linspace(-1.0, 1.0, w, dtype=np.float64)
    profile = np.clip(1.0 - 0.75 * (xs ** 2), 0.0, 1.0) ** exponent
    # Gentle profile curvature with exact center peak = fill_h for crisp height reading
    curve_h = fill_h * (0.72 + 0.28 * profile)
    ys = np.arange(h, dtype=np.float64)[:, None]
    dist_from_bottom = (h - PAD_Y) - ys
    inside = (dist_from_bottom >= 0.0) & (dist_from_bottom <= curve_h[None, :])
    brightness = (0.38 + 0.62 * level) * (0.55 + 0.45 * np.clip(dist_from_bottom / max(USABLE_HEIGHT, 1.0), 0.0, 1.0))
    rgb = np.array(color, dtype=np.float64)[None, None, :]
    patch = canvas[y0 : y0 + h, x0 : x0 + w].astype(np.float64)
    patch = np.where(inside[:, :, None], np.clip(rgb * brightness[:, :, None], 0.0, 255.0), patch)
    canvas[y0 : y0 + h, x0 : x0 + w] = patch.astype(np.uint8)


def _draw_field_heatmap_band(
    canvas: np.ndarray,
    y0: int,
    h: int,
    x0: int,
    w: int,
    level: float,
    color: tuple[int, int, int],
    mode: str,
) -> None:
    """Draw continuous 2D magnetic-field / current band with exact height `level_to_fill_height_px(level)`."""
    fill_h = level_to_fill_height_px(level)
    ys = np.arange(h, dtype=np.float64)[:, None]
    xs = np.linspace(0.0, 1.0, w, dtype=np.float64)[None, :]
    dist_from_bottom = (h - PAD_Y) - ys
    inside = (dist_from_bottom >= 0.0) & (dist_from_bottom <= fill_h)
    if mode == "bt_1_over_r":
        spatial = 1.0 / (0.65 + 0.70 * xs)  # 1/R toroidal field falloff left->right
        spatial = spatial / spatial.max()
    else:
        r = np.abs(xs - 0.5) * 2.0
        spatial = 0.45 + 0.55 * np.cos(0.5 * math.pi * r)
    intensity = (0.38 + 0.62 * level) * (0.50 + 0.50 * spatial)
    rgb = np.array(color, dtype=np.float64)[None, None, :]
    patch = canvas[y0 : y0 + h, x0 : x0 + w].astype(np.float64)
    patch = np.where(inside[:, :, None], np.clip(rgb * intensity[:, :, None], 0.0, 255.0), patch)
    canvas[y0 : y0 + h, x0 : x0 + w] = patch.astype(np.uint8)


def _draw_minor_radius_band(
    canvas: np.ndarray,
    y0: int,
    h: int,
    x0: int,
    w: int,
    level: float,
    color: tuple[int, int, int],
) -> None:
    """Draw minor-radius band sharing exact vertical height `level_to_fill_height_px(level)` + cross-section glow."""
    fill_h = level_to_fill_height_px(level)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    dist_from_bottom = (h - PAD_Y) - yy
    inside = (dist_from_bottom >= 0.0) & (dist_from_bottom <= fill_h)
    # Continuous elliptical cross-section glow centered inside the filled column
    cy = (h - PAD_Y) - 0.5 * fill_h
    cx = w * 0.5
    rx = (0.20 + 0.26 * level) * w
    ry = max(0.45 * fill_h, 4.0)
    r2 = ((xx - cx) / max(rx, 1.0)) ** 2 + ((yy - cy) / max(ry, 1.0)) ** 2
    cross_section = np.exp(-0.75 * r2)
    intensity = (0.38 + 0.62 * level) * (0.42 + 0.58 * cross_section)
    rgb = np.array(color, dtype=np.float64)[None, None, :]
    patch = canvas[y0 : y0 + h, x0 : x0 + w].astype(np.float64)
    patch = np.where(inside[:, :, None], np.clip(rgb * intensity[:, :, None], 0.0, 255.0), patch)
    canvas[y0 : y0 + h, x0 : x0 + w] = patch.astype(np.uint8)


def _draw_major_radius_band(
    canvas: np.ndarray,
    y0: int,
    h: int,
    x0: int,
    w: int,
    level: float,
    color: tuple[int, int, int],
) -> None:
    """Draw continuous radial-position band with exact height `level_to_fill_height_px(level)`."""
    fill_h = level_to_fill_height_px(level)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    dist_from_bottom = (h - PAD_Y) - yy
    center_x = (0.16 + 0.68 * level) * w
    gauss = np.exp(-0.5 * ((xx - center_x) / (0.18 * w)) ** 2)
    inside = (dist_from_bottom >= 0.0) & (dist_from_bottom <= fill_h)
    intensity = (0.38 + 0.62 * level) * (0.38 + 0.62 * gauss)
    rgb = np.array(color, dtype=np.float64)[None, None, :]
    patch = canvas[y0 : y0 + h, x0 : x0 + w].astype(np.float64)
    patch = np.where(inside[:, :, None], np.clip(rgb * intensity[:, :, None], 0.0, 255.0), patch)
    canvas[y0 : y0 + h, x0 : x0 + w] = patch.astype(np.uint8)


def _draw_q95_twist_band(
    canvas: np.ndarray,
    y0: int,
    h: int,
    x0: int,
    w: int,
    level: float,
    color: tuple[int, int, int],
) -> None:
    """Draw continuous helical-twist stripe band with exact height `level_to_fill_height_px(level)`."""
    fill_h = level_to_fill_height_px(level)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    dist_from_bottom = (h - PAD_Y) - yy
    inside = (dist_from_bottom >= 0.0) & (dist_from_bottom <= fill_h)
    freq = 2.0 + 7.0 * level
    stripes = 0.55 + 0.45 * np.sin(2.0 * math.pi * freq * (yy / h + 0.35 * xx / w))
    intensity = (0.38 + 0.62 * level) * stripes
    rgb = np.array(color, dtype=np.float64)[None, None, :]
    patch = canvas[y0 : y0 + h, x0 : x0 + w].astype(np.float64)
    patch = np.where(inside[:, :, None], np.clip(rgb * intensity[:, :, None], 0.0, 255.0), patch)
    canvas[y0 : y0 + h, x0 : x0 + w] = patch.astype(np.uint8)


def _render_half(canvas: np.ndarray, y0: int, state: PlasmaState) -> None:
    norm = state.as_normalized_vector()
    h = HALF_HEIGHT
    _draw_filled_profile_band(canvas, y0, h, BAND_STARTS[0], BAND_WIDTH, float(norm[0]), BAND_COLORS[0], 1.2)
    _draw_filled_profile_band(canvas, y0, h, BAND_STARTS[1], BAND_WIDTH, float(norm[1]), BAND_COLORS[1], 1.5)
    _draw_field_heatmap_band(canvas, y0, h, BAND_STARTS[2], BAND_WIDTH, float(norm[2]), BAND_COLORS[2], "bt_1_over_r")
    _draw_field_heatmap_band(canvas, y0, h, BAND_STARTS[3], BAND_WIDTH, float(norm[3]), BAND_COLORS[3], "ip_rings")
    _draw_minor_radius_band(canvas, y0, h, BAND_STARTS[4], BAND_WIDTH, float(norm[4]), BAND_COLORS[4])
    _draw_major_radius_band(canvas, y0, h, BAND_STARTS[5], BAND_WIDTH, float(norm[5]), BAND_COLORS[5])
    _draw_q95_twist_band(canvas, y0, h, BAND_STARTS[6], BAND_WIDTH, float(norm[6]), BAND_COLORS[6])


def render_pair_image(state_x: PlasmaState, state_y: PlasmaState) -> Image.Image:
    """Render `(state_x, state_y)` to a pure continuous 512x384 RGB image (zero text/digits)."""
    canvas = np.full((CANVAS_HEIGHT, CANVAS_WIDTH, 3), (14, 16, 22), dtype=np.uint8)
    canvas[DIVIDER_TOP:DIVIDER_BOTTOM, :, :] = (42, 46, 56)
    _render_half(canvas, 0, state_x)
    _render_half(canvas, DIVIDER_BOTTOM, state_y)
    return Image.fromarray(canvas, mode="RGB")


def pair_feature_tensor(state_x: PlasmaState, state_y: PlasmaState) -> dict[str, np.ndarray]:
    """Return continuous radial profiles `[2, 4, 64]` AND normalized 7-channel scalars `[2, 7]` (F27)."""
    return {
        "profiles": np.stack([state_to_profile_tensor(state_x), state_to_profile_tensor(state_y)], axis=0),
        "scalars_norm": np.stack(
            [state_x.as_normalized_vector().astype(np.float32), state_y.as_normalized_vector().astype(np.float32)],
            axis=0,
        ),
    }


def check_image_has_no_text_margins(img: Image.Image) -> dict[str, object]:
    """Verify exact dimensions, pure RGB mode, clean divider bar, and empty top/bottom borders."""
    arr = np.asarray(img)
    bg = np.array([14, 16, 22], dtype=np.uint8)
    div = np.array([42, 46, 56], dtype=np.uint8)
    top_border_clean = bool(np.all(arr[0:6, :, :] == bg))
    bottom_border_clean = bool(np.all(arr[-6:, :, :] == bg))
    divider_clean = bool(np.all(arr[DIVIDER_TOP:DIVIDER_BOTTOM, :, :] == div))
    sep_cols_clean = all(
        bool(np.all(arr[0:DIVIDER_TOP, s - SEP_WIDTH : s, :] == bg))
        for s in BAND_STARTS
    )
    return {
        "shape": tuple(arr.shape),
        "dtype": str(arr.dtype),
        "top_border_clean": top_border_clean,
        "bottom_border_clean": bottom_border_clean,
        "divider_clean": divider_clean,
        "sep_cols_clean": sep_cols_clean,
        "all_clean": top_border_clean and bottom_border_clean and divider_clean and sep_cols_clean,
    }


__all__ = [
    "BAND_COLORS",
    "BAND_STARTS",
    "BAND_WIDTH",
    "CANVAS_HEIGHT",
    "CANVAS_WIDTH",
    "DIVIDER_BOTTOM",
    "DIVIDER_TOP",
    "FILL_FLOOR_FRAC",
    "FILL_SPAN_FRAC",
    "OBSERVABLE_NAMES",
    "PAD_Y",
    "USABLE_HEIGHT",
    "check_image_has_no_text_margins",
    "level_to_fill_height_px",
    "pair_feature_tensor",
    "render_pair_image",
    "state_to_profile_tensor",
]
