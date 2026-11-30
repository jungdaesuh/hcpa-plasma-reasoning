"""Comprehensive pytest suite verifying HCPA benchmark integrity, physics calibration, and anti-leakage.

Verifies all Stage-1 & Stage-2 invariants plus every Codex pre-flight fix:
  1. Train laws {A,B,C} and held-out nonlinear emergence laws {D,E,F,G} strictly disjoint.
  2. Pure continuous plasma inputs contain zero printed digits, axis numbers, shot IDs, or machine names.
  3. F2 / Option A: Shared log-span `SHARED_LOG_SPAN = ln(32)` across ALL 7 channels and uniform
     vertical fill height across all 7 rendered bands; noiseless equal-log-scale oracle gets 100%
     on BOTH synthetic and real-dev held-out `{D,E,F,G}` datasets.
  4. F3 + F29: Exact trapped-electron collisionality `nu* ~ n_e * q95 * R0^(5/2) / (T_e^2 * a^(3/2))`
     with `a_m` NOT irrelevant for `G_collisionality`, plus independent textbook numerical fixtures.
  5. F1 + F8: Adversarial 1D single-channel shortcut probes (best threshold + logistic regression
     over `du_i`, `|du_i|`, `u_i(X)`, `u_i(Y)` for every channel) NEVER exceed 60% pair accuracy on
     synthetic `{E,F,G}` (and `{B}`), nor on non-target channels / `p_e` for `{C,D}`; and every
     claimed factor in `F` (`n_e, a, I_p`) and `G` (`n_e, T_e, q95, R0, a`) is varied and decisive.
  6. F4/F5/F6/F7/F28: Synchronized real dev states inside `shot_pool.py`, zero sealed/exam/reserved
     shots, and `>= 10` real dev `E_alfven_speed` pairs with diverse non-reused anchors.
  7. F9/F10/F11: Stratified `{A,B,C}` validation in `plain_baseline.py` with observable ID input
     and honest unsupported-interface + best-head proxy reporting on `{D,E,F,G}`.
  8. F12/F13: Tightened `parse_xy_answer` and `parse_generic_answer`/`normalize_generic_answer`.
  9. F27: `pair_feature_tensor` returns both continuous profiles `[2, 4, 64]` and scalars `[2, 7]`.
 10. Stage-2 anti-leakage (`stage2_data.py` & `modular_ceiling.py`): zero `{D,E,F,G}`, zero
     `eval_unseen_*`, zero overlap with `GENERAL_RETENTION_SUITE` / `TEXT_LAW_KNOWLEDGE_SUITE`,
     zero sealed/exam/eval shot overlap, verified worked traces, and hard refusal of held-out laws
     in `modular_ceiling.py`.
"""
from __future__ import annotations

import ast
import json
import math
import os
import re
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

PKG_ROOT = Path(__file__).resolve().parents[1]
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

from hcpa.data_builder import (  # noqa: E402
    DEFAULT_DATASET_DIR,
    SHOT_POOL_DIR,
    build_stage1_dataset,
    load_dev_allowlists,
)
from hcpa.modular_ceiling import (  # noqa: E402
    VisualScalarReader,
    _assert_abc_training_only,
    compute_modular_promotion_gates,
    format_typed_scalar_prompt,
    predict_states_from_images,
    stratified_abc_fallback_split,
)
from hcpa.physics_laws import (  # noqa: E402
    E_CHARGE,
    HELDOUT_LAWS,
    LAW_IRRELEVANT_VARS,
    LAW_REQUIRED_VARS,
    M_DEUTERIUM,
    MU_0,
    OBSERVABLE_BOUNDS,
    OBSERVABLE_NAMES,
    SHARED_LOG_SPAN,
    TRAIN_LAWS,
    VISUAL_LOG_ANCHORS,
    PlasmaState,
    evaluate_law,
    make_irrelevant_perturbation,
    make_opposing_pair,
    normalized_vector_to_physical,
)
from hcpa.plain_baseline import run_plain_plasma_baseline  # noqa: E402
from hcpa.renderer import (  # noqa: E402
    BAND_STARTS,
    BAND_WIDTH,
    DIVIDER_TOP,
    HALF_HEIGHT,
    PAD_Y,
    check_image_has_no_text_margins,
    level_to_fill_height_px,
    pair_feature_tensor,
    render_pair_image,
)
from hcpa.stage2_data import (  # noqa: E402
    DEFAULT_STAGE2_V2_DATA_DIR,
    DEFAULT_STAGE2_V3_DATA_DIR,
    DEFAULT_STAGE2_V4_READOUT_DATA_DIR,
    HELDOUT_LAW_FORBIDDEN_TOKENS,
    NON_PLASMA_FORBIDDEN_TOKENS,
    build_stage2_dataset,
    build_stage2_v4_readout_dataset,
)
from hcpa.wordings import (  # noqa: E402
    EVAL_WORDING_FAMILIES,
    FORBIDDEN_SUBSTRINGS,
    READOUT_ALL7_CHANNELS,
    TRAIN_WORDING_FAMILIES,
    VISUAL_CHANNEL_LEGEND,
    assert_prompt_leak_free,
    build_general_retention_suite,
    build_text_law_knowledge_suite,
    format_readout_all7_trace,
    normalize_generic_answer,
    parse_generic_answer,
    parse_readout_all7_ratios,
    parse_xy_answer,
    render_readout_all7_prompt,
)


@pytest.fixture(scope="session")
def dataset_dir() -> Path:
    if not (DEFAULT_DATASET_DIR / "manifest.json").exists():
        pytest.skip(f"External Stage-1 dataset not present at {DEFAULT_DATASET_DIR}")
    return DEFAULT_DATASET_DIR


def _load_jsonl(path: Path) -> list[dict]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


# ---------------------------------------------------------------------------
# Requirement (1): Train laws {A,B,C} and held-out laws {D,E,F,G} strictly disjoint
# ---------------------------------------------------------------------------
def test_train_and_heldout_laws_are_strictly_disjoint(dataset_dir: Path) -> None:
    train_set = set(TRAIN_LAWS)
    heldout_set = set(HELDOUT_LAWS)
    assert train_set.isdisjoint(heldout_set), f"Overlap between train and heldout laws: {train_set & heldout_set}"
    assert heldout_set == {
        "D_spitzer_resistivity",
        "E_alfven_speed",
        "F_greenwald_fraction",
        "G_collisionality",
    }

    train_recs = _load_jsonl(dataset_dir / "train_abc.jsonl")
    eval_synth_recs = _load_jsonl(dataset_dir / "eval_defg_synth.jsonl")
    eval_real_recs = _load_jsonl(dataset_dir / "eval_defg_real_dev.jsonl")

    train_laws_seen = {r["law_id"] for r in train_recs}
    eval_laws_seen = {r["law_id"] for r in eval_synth_recs} | {r["law_id"] for r in eval_real_recs}

    assert train_laws_seen == train_set, f"Unexpected train laws: {train_laws_seen}"
    assert eval_laws_seen == heldout_set, f"Unexpected heldout laws: {eval_laws_seen}"
    assert train_laws_seen.isdisjoint(eval_laws_seen), "Data split leaked train/eval laws!"


# ---------------------------------------------------------------------------
# Requirement (2): Pure continuous plasma inputs contain ZERO text/digits/IDs/machines
# ---------------------------------------------------------------------------
def test_renderer_module_has_zero_text_or_font_imports() -> None:
    src = (PKG_ROOT / "hcpa" / "renderer.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name.lower())
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                imported.add(node.module.lower())
            for alias in node.names:
                imported.add(alias.name.lower())
    forbidden_text_libs = {"imagedraw", "imagefont", "matplotlib", "pyplot", "cv2", "cairo"}
    assert imported.isdisjoint(forbidden_text_libs), (
        f"renderer.py must be pure continuous numpy/PIL arrays with zero text libs; found {imported & forbidden_text_libs}"
    )


def test_prompts_and_images_contain_zero_digits_ids_or_machine_names(dataset_dir: Path) -> None:
    for fname in ("train_abc.jsonl", "eval_defg_synth.jsonl", "eval_defg_real_dev.jsonl"):
        recs = _load_jsonl(dataset_dir / fname)
        assert len(recs) > 0, f"Empty split {fname}"
        for rec in recs:
            prompt = rec["prompt"]
            assert_prompt_leak_free(prompt)
            body = prompt.replace(VISUAL_CHANNEL_LEGEND, "")
            assert not re.search(r"\d", body), f"Digit found in prompt body for {rec['member_id']}: {body!r}"
            lower_p = prompt.lower()
            for tok in FORBIDDEN_SUBSTRINGS:
                assert tok not in lower_p, f"Forbidden token {tok!r} leaked into prompt of {rec['member_id']}"
            img_path = Path(rec["image_path"])
            assert img_path.exists(), f"Missing image {img_path}"
            with Image.open(img_path) as img:
                checks = check_image_has_no_text_margins(img)
            assert checks["shape"] == (384, 512, 3), f"Unexpected shape {checks['shape']} for {img_path}"
            assert checks["all_clean"], f"Dirty border/separator in {img_path}: {checks}"


# ---------------------------------------------------------------------------
# Requirement (3): F2 / Option A shared log-span calibration & F27 tensor contract
# ---------------------------------------------------------------------------
def test_shared_log_span_calibration_and_equal_scale_oracle_100pct(dataset_dir: Path) -> None:
    # 1. Exact shared log span = ln(32) across all 7 channels, covering OBSERVABLE_BOUNDS
    for name in OBSERVABLE_NAMES:
        vlo, vhi = VISUAL_LOG_ANCHORS[name]
        plo, phi = OBSERVABLE_BOUNDS[name]
        assert math.isclose(math.log(vhi / vlo), SHARED_LOG_SPAN, rel_tol=1e-12)
        assert vlo <= plo and vhi >= phi

    # 2. Exact round-trip physical <-> normalized inversion
    st = PlasmaState(3.7, 1.9, 1.45, 1.1, 0.56, 1.65, 4.3)
    rt = normalized_vector_to_physical(st.as_normalized_vector())
    assert np.allclose(rt, st.as_vector(), rtol=1e-12)

    # 3. Verify ALL 7 rendered bands share exact vertical pixel height `level_to_fill_height_px(u)`
    arr = np.asarray(render_pair_image(st, st))
    bg = np.array([14, 16, 22], dtype=np.uint8)
    u = st.as_normalized_vector()
    for i, x0 in enumerate(BAND_STARTS):
        # Center column of each band in top panel (0..HALF_HEIGHT)
        col = arr[0:DIVIDER_TOP, x0 + BAND_WIDTH // 2, :]
        non_bg = np.where(np.any(col != bg, axis=-1))[0]
        assert non_bg.size > 0
        top_y = int(non_bg.min())
        measured_h = (HALF_HEIGHT - PAD_Y) - top_y
        expected_h = level_to_fill_height_px(float(u[i]))
        assert abs(measured_h - expected_h) <= 1.5, (
            f"Band {i} ({OBSERVABLE_NAMES[i]}) height mismatch: measured={measured_h}, expected={expected_h:.2f}"
        )

    # 4. Noiseless equal-log-scale visual oracle (using ONLY du_i with ZERO channel gains!) gets 100.0%
    for fname in ("eval_defg_synth.jsonl", "eval_defg_real_dev.jsonl"):
        recs = _load_jsonl(dataset_dir / fname)
        for r in recs:
            ux = np.asarray(r["state_x_norm"], dtype=np.float64)
            uy = np.asarray(r["state_y_norm"], dtype=np.float64)
            du = {name: float(uy[i] - ux[i]) for i, name in enumerate(OBSERVABLE_NAMES)}
            law = r["law_id"]
            if law == "D_spitzer_resistivity":
                score = -1.5 * du["te_keV"]
            elif law == "E_alfven_speed":
                score = du["bt_T"] - 0.5 * du["ne_1e19_m3"]
            elif law == "F_greenwald_fraction":
                score = du["ne_1e19_m3"] + 2.0 * du["a_m"] - du["ip_MA"]
            elif law == "G_collisionality":
                score = du["ne_1e19_m3"] + du["q95"] + 2.5 * du["r0_m"] - 2.0 * du["te_keV"] - 1.5 * du["a_m"]
            else:
                raise AssertionError(law)
            pred = "Y" if score > 0.0 else "X"
            assert pred == r["answer"], f"Equal-log-scale oracle disagreed on {fname}:{r['member_id']} ({law})"


def test_pair_feature_tensor_contract_f27() -> None:
    sx = PlasmaState(2.0, 1.0, 1.2, 0.8, 0.50, 1.50, 4.0)
    sy = PlasmaState(4.0, 2.0, 2.4, 1.6, 0.60, 1.70, 5.0)
    out = pair_feature_tensor(sx, sy)
    assert isinstance(out, dict)
    assert out["profiles"].shape == (2, 4, 64)
    assert out["scalars_norm"].shape == (2, 7)
    assert np.allclose(out["scalars_norm"][0], sx.as_normalized_vector(), atol=1e-6)
    assert np.allclose(out["scalars_norm"][1], sy.as_normalized_vector(), atol=1e-6)


# ---------------------------------------------------------------------------
# Requirement (4): F3 + F29 Exact independent physics & textbook numerical fixtures
# ---------------------------------------------------------------------------
def _independent_physics_value(law_id: str, st: PlasmaState) -> float:
    """Independent re-derivation from SI constants including epsilon^(-3/2) for collisionality."""
    ne = st.ne_1e19_m3 * 1e19
    te_j = st.te_keV * 1e3 * E_CHARGE
    if law_id == "B_electron_pressure":
        return ne * te_j
    if law_id == "C_magnetic_pressure":
        return st.bt_T * st.bt_T / (2.0 * MU_0)
    if law_id == "D_spitzer_resistivity":
        return 1.0 / (st.te_keV ** 1.5)
    if law_id == "E_alfven_speed":
        return st.bt_T / math.sqrt(MU_0 * ne * M_DEUTERIUM)
    if law_id == "F_greenwald_fraction":
        n_g_1e20 = st.ip_MA / (math.pi * st.a_m * st.a_m)
        return (st.ne_1e19_m3 / 10.0) / n_g_1e20
    if law_id == "G_collisionality":
        # Trapped-electron collisionality: nu* ~ n_e * q95 * R_0 * (R_0/a)^(3/2) / T_e^2
        return (st.ne_1e19_m3 * st.q95 * (st.r0_m ** 2.5)) / ((st.te_keV ** 2) * (st.a_m ** 1.5))
    raise ValueError(law_id)


def test_independent_textbook_physics_fixtures_f3_f29() -> None:
    # Known hand-computed textbook values (pure deuterium):
    # 1. p_e at n_e=5e19 m^-3, T_e=2 keV: 5e19 * 2000 * 1.602176634e-19 = 16021.76634 Pa
    st1 = PlasmaState(5.0, 2.0, 2.0, 1.0, 0.5, 1.5, 4.0)
    assert math.isclose(evaluate_law("B_electron_pressure", st1), 16021.76634, rel_tol=1e-7)
    # 2. p_B at B_T=2.0 T: 4 / (8*pi*1e-7) = 1.59154943e6 Pa
    assert math.isclose(evaluate_law("C_magnetic_pressure", st1), 1.5915494309e6, rel_tol=1e-7)
    # 3. Deuterium v_A at B=2 T, n_e=5e19 m^-3: 2 / sqrt(4pi*1e-7 * 5e19 * 3.34358377e-27) = 4.364e6 m/s
    expected_va = 2.0 / math.sqrt(4.0e-7 * math.pi * 5.0e19 * 3.3435837724e-27)
    assert math.isclose(evaluate_law("E_alfven_speed", st1), expected_va, rel_tol=1e-12)
    # 4. Greenwald fraction at n_e=5e19 (0.5e20), I_p=1 MA, a=0.5 m: n_G = 1/(pi*0.25) = 1.2732e20 -> f_G = 0.39270
    assert math.isclose(evaluate_law("F_greenwald_fraction", st1), 0.5 * math.pi * 0.25, rel_tol=1e-12)
    # 5. Trapped-electron collisionality scaling with epsilon = a / R_0:
    #    Doubling a at fixed R_0, n_e, T_e, q95 MUST reduce nu* by 2^(-3/2)!
    st_big_a = PlasmaState(5.0, 2.0, 2.0, 1.0, 0.70, 1.5, 4.0)
    st_small_a = PlasmaState(5.0, 2.0, 2.0, 1.0, 0.35, 1.5, 4.0)
    ratio_g = evaluate_law("G_collisionality", st_big_a) / evaluate_law("G_collisionality", st_small_a)
    assert math.isclose(ratio_g, 2.0 ** -1.5, rel_tol=1e-12)
    assert "a_m" in LAW_REQUIRED_VARS["G_collisionality"]
    assert "a_m" not in LAW_IRRELEVANT_VARS["G_collisionality"]
    assert set(LAW_IRRELEVANT_VARS["G_collisionality"]) == {"bt_T", "ip_MA"}


@pytest.mark.parametrize("law_id", HELDOUT_LAWS)
def test_opposing_variation_pairs_satisfy_exact_physics(law_id: str) -> None:
    rng = np.random.default_rng(12345)
    for k in range(24):
        pair = make_opposing_pair(law_id, rng, f"test_{law_id}_{k}")
        ma, mb = pair.member_a, pair.member_b
        assert ma.answer != mb.answer
        assert abs(ma.log_ratio_y_over_x) >= 0.28 and abs(mb.log_ratio_y_over_x) >= 0.28
        for mem in (ma, mb):
            ox = _independent_physics_value(law_id, mem.state_x)
            oy = _independent_physics_value(law_id, mem.state_y)
            assert math.isclose(ox, mem.val_x, rel_tol=1e-12)
            assert math.isclose(oy, mem.val_y, rel_tol=1e-12)
            assert mem.answer == ("Y" if oy > ox else "X")
        if law_id == "D_spitzer_resistivity":
            assert _independent_physics_value("B_electron_pressure", ma.state_x) > _independent_physics_value("B_electron_pressure", ma.state_y)
            assert _independent_physics_value("B_electron_pressure", mb.state_x) > _independent_physics_value("B_electron_pressure", mb.state_y)
        elif law_id == "E_alfven_speed":
            for mem in (ma, mb):
                assert (mem.state_y.bt_T - mem.state_x.bt_T) * (mem.state_y.ne_1e19_m3 - mem.state_x.ne_1e19_m3) > 0.0
        elif law_id == "F_greenwald_fraction":
            for mem in (ma, mb):
                assert (mem.state_y.ne_1e19_m3 - mem.state_x.ne_1e19_m3) * (mem.state_y.ip_MA - mem.state_x.ip_MA) > 0.0
        elif law_id == "G_collisionality":
            for mem in (ma, mb):
                assert (mem.state_y.ne_1e19_m3 - mem.state_x.ne_1e19_m3) * (mem.state_y.te_keV - mem.state_x.te_keV) > 0.0


# ---------------------------------------------------------------------------
# Requirement (5): F1 + F8 Adversarial Single-Channel Shortcut Probe Test
# ---------------------------------------------------------------------------
def _best_1d_threshold_pair_acc(
    feat_a: np.ndarray,
    y_a: np.ndarray,
    feat_b: np.ndarray,
    y_b: np.ndarray,
) -> float:
    """Compute exact oracle best 1D threshold classifier pair accuracy (both polarities)."""
    all_vals = np.unique(np.concatenate([feat_a, feat_b]))
    if all_vals.size <= 1:
        return 0.0
    mids = 0.5 * (all_vals[:-1] + all_vals[1:])
    thresholds = np.concatenate([[all_vals[0] - 1.0], mids, [all_vals[-1] + 1.0]])
    best = 0.0
    for polarity in (1, -1):
        if polarity == 1:
            pa = feat_a[:, None] > thresholds[None, :]
            pb = feat_b[:, None] > thresholds[None, :]
        else:
            pa = feat_a[:, None] < thresholds[None, :]
            pb = feat_b[:, None] < thresholds[None, :]
        both_ok = (pa == y_a[:, None]) & (pb == y_b[:, None])
        acc = float(both_ok.mean(axis=0).max())
        if acc > best:
            best = acc
    return best


def _logistic_1d_pair_acc(
    feat_a: np.ndarray,
    y_a: np.ndarray,
    feat_b: np.ndarray,
    y_b: np.ndarray,
) -> float:
    """Fit a 1D logistic probe via Newton steps on all items and measure in-sample pair accuracy."""
    x = np.concatenate([feat_a, feat_b]).astype(np.float64)
    y = np.concatenate([y_a, y_b]).astype(np.float64)
    std = float(np.std(x))
    if std < 1e-12:
        return 0.0
    xz = (x - float(np.mean(x))) / std
    w, b = 0.0, 0.0
    for _ in range(25):
        z = np.clip(w * xz + b, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-z))
        wt = np.maximum(p * (1.0 - p), 1e-6)
        g_w = float(np.sum((p - y) * xz)) + 1e-3 * w
        g_b = float(np.sum(p - y))
        h_ww = float(np.sum(wt * xz * xz)) + 1e-3
        h_wb = float(np.sum(wt * xz))
        h_bb = float(np.sum(wt)) + 1e-6
        det = h_ww * h_bb - h_wb * h_wb
        if abs(det) < 1e-12:
            break
        w -= (h_bb * g_w - h_wb * g_b) / det
        b -= (-h_wb * g_w + h_ww * g_b) / det
    za = w * ((feat_a - float(np.mean(x))) / std) + b
    zb = w * ((feat_b - float(np.mean(x))) / std) + b
    both_ok = ((za >= 0.0) == y_a) & ((zb >= 0.0) == y_b)
    return float(both_ok.mean())


@pytest.mark.parametrize(
    "law_id",
    ("B_electron_pressure", "D_spitzer_resistivity", "E_alfven_speed", "F_greenwald_fraction", "G_collisionality"),
)
def test_adversarial_single_channel_shortcut_probes_blocked_f1_f8(law_id: str) -> None:
    rng = np.random.default_rng(20261125)
    n_pairs = 150
    pairs = [make_opposing_pair(law_id, rng, f"adv_{law_id}_{k}") for k in range(n_pairs)]

    ux_a = np.array([p.member_a.state_x.as_normalized_vector() for p in pairs])
    uy_a = np.array([p.member_a.state_y.as_normalized_vector() for p in pairs])
    ux_b = np.array([p.member_b.state_x.as_normalized_vector() for p in pairs])
    uy_b = np.array([p.member_b.state_y.as_normalized_vector() for p in pairs])
    y_a = np.array([p.member_a.answer == "Y" for p in pairs])
    y_b = np.array([p.member_b.answer == "Y" for p in pairs])

    for ch_idx, ch_name in enumerate(OBSERVABLE_NAMES):
        # For single-variable law D_spitzer_resistivity, te_keV IS the true law variable.
        if law_id == "D_spitzer_resistivity" and ch_name == "te_keV":
            continue
        for feat_label, fa, fb in (
            ("du", uy_a[:, ch_idx] - ux_a[:, ch_idx], uy_b[:, ch_idx] - ux_b[:, ch_idx]),
            ("abs_du", np.abs(uy_a[:, ch_idx] - ux_a[:, ch_idx]), np.abs(uy_b[:, ch_idx] - ux_b[:, ch_idx])),
            ("u_x", ux_a[:, ch_idx], ux_b[:, ch_idx]),
            ("u_y", uy_a[:, ch_idx], uy_b[:, ch_idx]),
        ):
            acc_thr = _best_1d_threshold_pair_acc(fa, y_a, fb, y_b)
            acc_log = _logistic_1d_pair_acc(fa, y_a, fb, y_b)
            assert acc_thr <= 0.60, (
                f"F1 shortcut breach on {law_id} channel {ch_name} ({feat_label}): "
                f"1D threshold pair acc = {acc_thr:.3f} > 0.60"
            )
            assert acc_log <= 0.60, (
                f"F1 shortcut breach on {law_id} channel {ch_name} ({feat_label}): "
                f"1D logistic pair acc = {acc_log:.3f} > 0.60"
            )

    # F8 checks: verify ALL claimed factors vary and naive wrong-exponent formulas fail!
    if law_id == "F_greenwald_fraction":
        da_all = np.concatenate([uy_a[:, 4] - ux_a[:, 4], uy_b[:, 4] - ux_b[:, 4]])
        assert float(np.std(da_all)) > 0.03, "F8: minor radius `a_m` must vary across synthetic F pairs"
        # Ignoring a^2 (using only n_e / I_p) must fail on geometry-decisive pairs
        naive_a = (uy_a[:, 0] - ux_a[:, 0]) - (uy_a[:, 3] - ux_a[:, 3]) > 0
        naive_b = (uy_b[:, 0] - ux_b[:, 0]) - (uy_b[:, 3] - ux_b[:, 3]) > 0
        naive_pair_acc = float(((naive_a == y_a) & (naive_b == y_b)).mean())
        assert naive_pair_acc < 0.78, f"F8: ignoring a^2 scored too high ({naive_pair_acc:.3f}) on F"

    if law_id == "G_collisionality":
        for ch_idx, cname in ((4, "a_m"), (5, "r0_m"), (6, "q95")):
            d_all = np.concatenate([uy_a[:, ch_idx] - ux_a[:, ch_idx], uy_b[:, ch_idx] - ux_b[:, ch_idx]])
            assert float(np.std(d_all)) > 0.02, f"F8: `{cname}` must vary across synthetic G pairs"
        # Old buggy formula omitting epsilon^(-3/2) must fail on geometry-decisive pairs!
        old_a = (uy_a[:, 0] - ux_a[:, 0]) + (uy_a[:, 6] - ux_a[:, 6]) + (uy_a[:, 5] - ux_a[:, 5]) - 2.0 * (uy_a[:, 1] - ux_a[:, 1]) > 0
        old_b = (uy_b[:, 0] - ux_b[:, 0]) + (uy_b[:, 6] - ux_b[:, 6]) + (uy_b[:, 5] - ux_b[:, 5]) - 2.0 * (uy_b[:, 1] - ux_b[:, 1]) > 0
        old_pair_acc = float(((old_a == y_a) & (old_b == y_b)).mean())
        assert old_pair_acc < 0.90, f"F3/F8: omitting epsilon^(-3/2) scored too high ({old_pair_acc:.3f}) on G"


@pytest.mark.parametrize("law_id", HELDOUT_LAWS)
def test_irrelevant_channel_perturbation_preserves_law_exactly_and_changes_pixels(law_id: str) -> None:
    rng = np.random.default_rng(98765)
    pair = make_opposing_pair(law_id, rng, f"inv_src_{law_id}")
    inv = make_irrelevant_perturbation(pair.member_a, rng, f"inv_{law_id}")

    assert math.isclose(inv.original.val_x, inv.perturbed.val_x, rel_tol=1e-12)
    assert math.isclose(inv.original.val_y, inv.perturbed.val_y, rel_tol=1e-12)
    assert inv.original.answer == inv.perturbed.answer
    assert set(inv.perturbed_vars) == set(LAW_IRRELEVANT_VARS[law_id])

    arr_orig = np.asarray(render_pair_image(inv.original.state_x, inv.original.state_y), dtype=np.int16)
    arr_pert = np.asarray(render_pair_image(inv.perturbed.state_x, inv.perturbed.state_y), dtype=np.int16)
    pixel_diff = float(np.abs(arr_orig - arr_pert).mean())
    assert pixel_diff > 0.5, f"Irrelevant perturbation had negligible pixel change ({pixel_diff}) for {law_id}"


# ---------------------------------------------------------------------------
# Requirement (6): Wording families disjoint & tightened F12/F13 parsers
# ---------------------------------------------------------------------------
def test_wording_families_are_strictly_disjoint(dataset_dir: Path) -> None:
    tr_keys = set(TRAIN_WORDING_FAMILIES.keys())
    ev_keys = set(EVAL_WORDING_FAMILIES.keys())
    assert tr_keys.isdisjoint(ev_keys)
    tr_templates = {t.strip().lower() for t in TRAIN_WORDING_FAMILIES.values()}
    ev_templates = {t.strip().lower() for t in EVAL_WORDING_FAMILIES.values()}
    assert tr_templates.isdisjoint(ev_templates)

    train_recs = _load_jsonl(dataset_dir / "train_abc.jsonl")
    eval_recs = _load_jsonl(dataset_dir / "eval_defg_synth.jsonl") + _load_jsonl(dataset_dir / "eval_defg_real_dev.jsonl")
    tr_used = {r["wording_family"] for r in train_recs}
    ev_used = {r["wording_family"] for r in eval_recs}
    assert tr_used.issubset(tr_keys)
    assert ev_used.issubset(ev_keys)
    assert tr_used.isdisjoint(ev_used)


def test_text_reference_suites_and_tightened_parsers_f12_f13() -> None:
    txt = build_text_law_knowledge_suite()
    assert len(txt) == 24
    assert {it.category for it in txt} == set(HELDOUT_LAWS)
    ret = build_general_retention_suite()
    assert len(ret) == 50

    # Valid answers
    assert parse_xy_answer("<think>check X vs Y -> ANSWER: X</think>\nFinal verdict:\nANSWER: Y") == "Y"
    assert parse_xy_answer("Reasoning...\nANSWER: X") == "X"
    assert parse_xy_answer("Reasoning...\nANSWER: **Y**.") == "Y"
    assert parse_xy_answer("Final answer: ANSWER: X.") == "X"
    # F12 rejections
    assert parse_xy_answer("<think>unfinished thought ANSWER: X") is None
    assert parse_xy_answer("ANSWER: X is wrong") is None
    assert parse_xy_answer("ANSWER: X or ANSWER: Y") is None
    assert parse_xy_answer("ANSWER: X\nANSWER: Y") is None
    assert parse_xy_answer("No choice given") is None

    # F13 generic answer normalization
    assert normalize_generic_answer(parse_generic_answer("Compute 17*23.\nANSWER: **391.**")) == "391"
    assert normalize_generic_answer(parse_generic_answer("ANSWER: `$\\frac{1}{2}$`.")) == "1/2"
    assert normalize_generic_answer(parse_generic_answer("ANSWER: 0.5")) == "1/2"
    assert parse_generic_answer("<think>unclosed ANSWER: 391") is None


# ---------------------------------------------------------------------------
# Requirement (7): Real dev provenance, F7 Alfvén coverage, F9/F10/F11 plain baseline
# ---------------------------------------------------------------------------
def test_real_dev_provenance_and_alfven_coverage_f7_f28(dataset_dir: Path) -> None:
    manifest = json.loads((dataset_dir / "manifest.json").read_text(encoding="utf-8"))
    allowed_d3d, allowed_mast = load_dev_allowlists()

    used_d3d = set(manifest["provenance"]["d3d_dev_shots_used"])
    used_mast = set(manifest["provenance"]["mast_dev_shots_used"])
    assert len(used_d3d) > 0 and len(used_mast) > 0
    assert used_d3d.issubset(allowed_d3d)
    assert used_mast.issubset(allowed_mast)
    assert manifest["provenance"]["sealed_mast_touched"] is False

    # F7: real dev E_alfven_speed must have >= 10 opposing pairs with diverse anchors
    pairs_by_law = manifest["counts"]["eval_defg_real_dev_pairs_by_law"]
    assert pairs_by_law["E_alfven_speed"] >= 10, f"Expected >=10 real E pairs, got {pairs_by_law}"
    assert all(pairs_by_law[l] >= 10 for l in HELDOUT_LAWS), f"Unbalanced real dev pairs: {pairs_by_law}"

    if str(SHOT_POOL_DIR) not in sys.path:
        sys.path.insert(0, str(SHOT_POOL_DIR))
    import shot_pool  # noqa: PLC0415

    exam_a = set(shot_pool.registry("job1/split/exam_A.json")["shots"])
    exam_b = set(shot_pool.registry("job1/split/exam_B.json")["shots"])
    mast_res = shot_pool.registry("stage4/dev_clean/RESERVED_SHOTS.json")
    mast_bench = set(shot_pool.registry("stage4/dev_benchmark/BENCHMARK_SHOTS.json")["shots"])
    assert used_d3d.isdisjoint(exam_a | exam_b)
    assert used_mast.isdisjoint(set(mast_res["shots"]) | set(mast_res["tuning_shots"]) | mast_bench)


def test_plain_baseline_stratified_val_and_honest_heldout_f9_f10_f11(dataset_dir: Path) -> None:
    res = run_plain_plasma_baseline(dataset_dir, seed=42)
    by_law = res["train_abc_val_by_law"]
    # F10: all 3 training laws must appear in stratified validation
    assert set(by_law.keys()) == set(TRAIN_LAWS)
    for law in TRAIN_LAWS:
        assert by_law[law]["total"] >= 20, f"Stratified val missing {law}: {by_law}"
        # F11: Law A must now be genuinely learned (observable ID in network input!)
        assert by_law[law]["acc"] >= 0.90, f"PlainPlasmaNet failed to learn {law}: {by_law[law]}"
    # F9: honest unsupported-interface reporting + empirical proxy across all 9 trained heads
    assert res["heldout_defg_interface_supported"] is False
    assert res["heldout_defg_zero_shot_status"] == "unsupported_interface"
    assert res["heldout_defg_zero_shot_hcpa"] is None
    assert len(res["all_trained_head_proxies"]) == len(OBSERVABLE_NAMES) + 2
    assert 0.0 <= res["best_trained_head_proxy_pair_acc"] <= 1.0


# ---------------------------------------------------------------------------
# Requirement (8): Stage-2 anti-leakage & modular_ceiling CPU unit checks
# ---------------------------------------------------------------------------
def test_stage2_data_anti_leakage_and_format(tmp_path: Path, dataset_dir: Path) -> None:
    out_dir = tmp_path / "stage2_tiny"
    manifest = build_stage2_dataset(
        output_dir=out_dir,
        stage1_dir=dataset_dir,
        seed=20261199,
        n_a_order_pairs=10,
        n_a_same_img_pairs=6,
        n_a_invar_pairs=6,
        n_b_opposing_pairs=10,
        n_b_real_pairs=4,
        n_b_cross_law_pairs=6,
        n_b_invar_pairs=6,
        n_c_opposing_pairs=8,
        n_c_real_pairs=4,
        n_c_invar_pairs=6,
        n_val_pairs_per_law=6,
        n_text_replay=50,
        n_grpo_pairs_per_law=6,
        max_real_d3d_shots=20,
        max_real_mast_shots=20,
    )
    assert manifest["verification"]["anti_leakage_verified"] is True
    assert manifest["provenance"]["sealed_mast_touched"] is False

    tr = _load_jsonl(out_dir / "stage2_train_abc.jsonl")
    va = _load_jsonl(out_dir / "stage2_val_abc.jsonl")
    rep = _load_jsonl(out_dir / "stage2_replay_text.jsonl")
    grpo = _load_jsonl(out_dir / "stage2_grpo_abc_pairs.jsonl")

    assert len(tr) > 0 and len(va) > 0 and len(rep) == 50 and len(grpo) == 18

    # Zero {D,E,F,G} laws & zero eval wording families anywhere
    for split_rows in (tr, va):
        assert {r["law_id"] for r in split_rows} == set(TRAIN_LAWS)
        assert {r["law_id"] for r in split_rows}.isdisjoint(set(HELDOUT_LAWS))
        assert {r["wording_family"] for r in split_rows}.isdisjoint(set(EVAL_WORDING_FAMILIES.keys()))
        for r in split_rows:
            assert r["worked_trace"].strip() != ""
            assert parse_xy_answer(r["worked_trace"]) == r["answer"]

    # GRPO pairs strictly {A,B,C} with opposite member answers
    for p in grpo:
        assert p["law_id"] in TRAIN_LAWS
        assert p["member_a"]["answer"] != p["member_b"]["answer"]
        assert p["member_a"]["wording_family"] in TRAIN_WORDING_FAMILIES
        assert p["member_b"]["wording_family"] in TRAIN_WORDING_FAMILIES

    # Zero overlap with GENERAL_RETENTION_SUITE & zero {D,E,F,G} mentions in text replay
    ret_norm = {re.sub(r"\s+", " ", it.prompt.strip().lower()) for it in build_general_retention_suite()}
    txt_norm = {re.sub(r"\s+", " ", it.prompt.strip().lower()) for it in build_text_law_knowledge_suite()}
    for r in rep:
        assert r["image_path"] is None
        norm_p = re.sub(r"\s+", " ", r["prompt"].strip().lower())
        assert norm_p not in ret_norm
        assert norm_p not in txt_norm
        comb = f"{r['prompt']}\n{r['worked_trace']}".lower()
        for bad in HELDOUT_LAW_FORBIDDEN_TOKENS:
            assert bad not in comb, f"Held-out token {bad!r} in text replay {r['member_id']}"
        assert normalize_generic_answer(parse_generic_answer(r["worked_trace"])) == normalize_generic_answer(r["answer"])

    # Real shots disjoint from Stage-1 eval_defg_real_dev shots
    s1_manifest = json.loads((dataset_dir / "manifest.json").read_text(encoding="utf-8"))
    eval_d3d = set(s1_manifest["provenance"]["d3d_dev_shots_used"])
    eval_mast = set(s1_manifest["provenance"]["mast_dev_shots_used"])
    assert set(manifest["provenance"]["d3d_dev_shots_used"]).isdisjoint(eval_d3d)
    assert set(manifest["provenance"]["mast_dev_shots_used"]).isdisjoint(eval_mast)


def test_stage2_data_v2_recipe_anti_leakage_and_balance(tmp_path: Path, dataset_dir: Path) -> None:
    # Test both tiny generation in tmp_path AND the generated stage2_data_v2/ corpus if present on disk
    out_dir = tmp_path / "stage2_v2_tiny"
    manifest = build_stage2_dataset(
        output_dir=out_dir,
        stage1_dir=dataset_dir,
        seed=20261188,
        recipe="v2",
        n_a_order_pairs=14,
        n_a_same_img_pairs=8,
        n_a_invar_pairs=7,
        n_b_opposing_pairs=12,
        n_b_real_pairs=4,
        n_b_cross_law_pairs=6,
        n_b_invar_pairs=6,
        n_c_opposing_pairs=8,
        n_c_real_pairs=4,
        n_c_invar_pairs=6,
        n_val_pairs_per_law=6,
        n_text_replay=30,
        n_classical_ratio_replay=40,
        n_grpo_pairs_per_law=6,
        max_real_d3d_shots=20,
        max_real_mast_shots=20,
    )
    dirs_to_check: list[Path] = [out_dir]
    if (DEFAULT_STAGE2_V2_DATA_DIR / "manifest.json").exists():
        dirs_to_check.append(DEFAULT_STAGE2_V2_DATA_DIR)

    ret_norm = {re.sub(r"\s+", " ", it.prompt.strip().lower()) for it in build_general_retention_suite()}
    txt_norm = {re.sub(r"\s+", " ", it.prompt.strip().lower()) for it in build_text_law_knowledge_suite()}
    s1_manifest = json.loads((dataset_dir / "manifest.json").read_text(encoding="utf-8"))
    eval_d3d = set(s1_manifest["provenance"]["d3d_dev_shots_used"])
    eval_mast = set(s1_manifest["provenance"]["mast_dev_shots_used"])

    for d in dirs_to_check:
        m = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
        assert m["recipe"] == "v2"
        assert m["verification"]["anti_leakage_verified"] is True
        assert m["provenance"]["sealed_mast_touched"] is False
        assert set(m["provenance"]["d3d_dev_shots_used"]).isdisjoint(eval_d3d)
        assert set(m["provenance"]["mast_dev_shots_used"]).isdisjoint(eval_mast)

        tr = _load_jsonl(d / "stage2_train_abc.jsonl")
        va = _load_jsonl(d / "stage2_val_abc.jsonl")
        rep = _load_jsonl(d / "stage2_replay_text.jsonl")
        grpo = _load_jsonl(d / "stage2_grpo_abc_pairs.jsonl")

        # Visual anti-leakage + Cause 1B same-direction & opposing B balance + 7-channel A coverage
        assert {r["law_id"] for r in tr} == set(TRAIN_LAWS)
        assert {r["law_id"] for r in va} == set(TRAIN_LAWS)
        assert {r["wording_family"] for r in tr + va}.issubset(set(TRAIN_WORDING_FAMILIES.keys()))
        b_same = sum(1 for r in tr if r["law_id"] == "B_electron_pressure" and "same_direction" in r["pair_kind"])
        b_opp = sum(1 for r in tr if r["law_id"] == "B_electron_pressure" and "opposing" in r["pair_kind"])
        assert b_same > 0 and b_opp > 0, f"v2 must mix same-dir & opposing B pairs: same={b_same}, opp={b_opp}"
        a_obs_counts = m["counts"]["train_a_by_observable"]
        assert set(a_obs_counts.keys()) == set(OBSERVABLE_NAMES)
        assert all(v > 0 for v in a_obs_counts.values()), f"Missing A observable in v2: {a_obs_counts}"

        for r in tr + va:
            assert_prompt_leak_free(r["prompt"])
            assert parse_xy_answer(r["worked_trace"]) == r["answer"]
            comb = f"{r['prompt']}\n{r['worked_trace']}".lower()
            for bad in HELDOUT_LAW_FORBIDDEN_TOKENS:
                assert bad not in comb

        for p in grpo:
            assert p["law_id"] in TRAIN_LAWS
            assert p["member_a"]["answer"] != p["member_b"]["answer"]

        # Replay anti-leakage: zero eval overlap, zero {D,E,F,G}, zero plasma terms in classical ratio replay
        cls_items = [r for r in rep if r["pair_kind"] == "text_replay_classical_ratio"]
        qa_items = [r for r in rep if r["pair_kind"] == "text_replay"]
        assert len(cls_items) > 0 and len(qa_items) > 0
        for r in rep:
            assert r["image_path"] is None
            assert r["law_id"] not in HELDOUT_LAWS
            assert r["wording_family"] not in EVAL_WORDING_FAMILIES
            norm_p = re.sub(r"\s+", " ", r["prompt"].strip().lower())
            assert norm_p not in ret_norm and norm_p not in txt_norm
            comb = f"{r['prompt']}\n{r['worked_trace']}".lower()
            for bad in HELDOUT_LAW_FORBIDDEN_TOKENS + FORBIDDEN_SUBSTRINGS:
                assert bad not in comb, f"Leaked {bad!r} in v2 replay {r['member_id']}"
            if r["pair_kind"] == "text_replay_classical_ratio":
                assert parse_xy_answer(r["worked_trace"]) == r["answer"]
                for bad in NON_PLASMA_FORBIDDEN_TOKENS:
                    assert bad not in comb, f"Plasma token {bad!r} in classical ratio replay {r['member_id']}"
            else:
                assert normalize_generic_answer(parse_generic_answer(r["worked_trace"])) == normalize_generic_answer(r["answer"])


def test_stage2_data_v3_recipe_physics_first_geom_boost_and_anti_leakage(tmp_path: Path, dataset_dir: Path) -> None:
    out_dir = tmp_path / "stage2_v3_tiny"
    build_stage2_dataset(
        output_dir=out_dir,
        stage1_dir=dataset_dir,
        seed=20261195,
        recipe="v3",
        n_a_order_pairs=14,
        n_a_geom_calib_pairs=15,
        n_a_same_img_pairs=8,
        n_a_invar_pairs=7,
        n_b_opposing_pairs=12,
        n_b_real_pairs=4,
        n_b_cross_law_pairs=6,
        n_b_invar_pairs=6,
        n_c_opposing_pairs=8,
        n_c_real_pairs=4,
        n_c_invar_pairs=6,
        n_val_pairs_per_law=6,
        n_text_replay=30,
        n_classical_ratio_replay=40,
        n_grpo_pairs_per_law=6,
        max_real_d3d_shots=20,
        max_real_mast_shots=20,
    )
    dirs_to_check: list[Path] = [out_dir]
    if (DEFAULT_STAGE2_V3_DATA_DIR / "manifest.json").exists():
        dirs_to_check.append(DEFAULT_STAGE2_V3_DATA_DIR)

    ret_norm = {re.sub(r"\s+", " ", it.prompt.strip().lower()) for it in build_general_retention_suite()}
    txt_norm = {re.sub(r"\s+", " ", it.prompt.strip().lower()) for it in build_text_law_knowledge_suite()}
    s1_manifest = json.loads((dataset_dir / "manifest.json").read_text(encoding="utf-8"))
    eval_d3d = set(s1_manifest["provenance"]["d3d_dev_shots_used"])
    eval_mast = set(s1_manifest["provenance"]["mast_dev_shots_used"])

    for d in dirs_to_check:
        m = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
        assert m["recipe"] == "v3"
        assert m["verification"]["anti_leakage_verified"] is True
        assert m["provenance"]["sealed_mast_touched"] is False
        assert set(m["provenance"]["d3d_dev_shots_used"]).isdisjoint(eval_d3d)
        assert set(m["provenance"]["mast_dev_shots_used"]).isdisjoint(eval_mast)

        tr = _load_jsonl(d / "stage2_train_abc.jsonl")
        va = _load_jsonl(d / "stage2_val_abc.jsonl")
        rep = _load_jsonl(d / "stage2_replay_text.jsonl")
        grpo = _load_jsonl(d / "stage2_grpo_abc_pairs.jsonl")

        # 2x geometry & safety-factor boost in A_observables (a_m, r0_m, q95 > other channels)
        a_counts = m["counts"]["train_a_by_observable"]
        assert min(a_counts["a_m"], a_counts["r0_m"], a_counts["q95"]) > max(a_counts["bt_T"], a_counts["ip_MA"]), (
            f"v3 geometry boost not reflected in train_a_by_observable: {a_counts}"
        )
        # Balanced same-dir & opposing B_electron_pressure
        b_same = sum(1 for r in tr if r["law_id"] == "B_electron_pressure" and "same_direction" in r["pair_kind"])
        b_opp = sum(1 for r in tr if r["law_id"] == "B_electron_pressure" and "opposing" in r["pair_kind"])
        assert b_same > 0 and b_opp > 0

        # Physics-first prose: ZERO '|' pipe delimiters, scaling law stated BEFORE visual band colors!
        for r in tr + va:
            assert r["law_id"] in TRAIN_LAWS and r["wording_family"] in TRAIN_WORDING_FAMILIES
            assert_prompt_leak_free(r["prompt"])
            tr_txt = r["worked_trace"]
            assert "|" not in tr_txt, f"Pipe delimiter in v3 visual trace {r['member_id']}"
            assert parse_xy_answer(tr_txt) == r["answer"]
            first_line = tr_txt.splitlines()[0].lower()
            if r["law_id"] == "B_electron_pressure":
                assert "cyan" not in first_line and "orange-red" not in first_line
            elif r["law_id"] == "C_magnetic_pressure":
                assert "blue" not in first_line
            comb = f"{r['prompt']}\n{tr_txt}".lower()
            for bad in HELDOUT_LAW_FORBIDDEN_TOKENS:
                assert bad not in comb

        for p in grpo:
            assert p["law_id"] in TRAIN_LAWS
            assert p["member_a"]["answer"] != p["member_b"]["answer"]
            assert "|" not in p["member_a"]["worked_trace"] and "|" not in p["member_b"]["worked_trace"]

        cls_items = [r for r in rep if r["pair_kind"] == "text_replay_classical_ratio"]
        qa_items = [r for r in rep if r["pair_kind"] == "text_replay"]
        assert len(cls_items) > 0 and len(qa_items) > 0
        for r in rep:
            assert r["image_path"] is None
            assert r["law_id"] not in HELDOUT_LAWS
            assert r["wording_family"] not in EVAL_WORDING_FAMILIES
            norm_p = re.sub(r"\s+", " ", r["prompt"].strip().lower())
            assert norm_p not in ret_norm and norm_p not in txt_norm
            comb = f"{r['prompt']}\n{r['worked_trace']}".lower()
            for bad in HELDOUT_LAW_FORBIDDEN_TOKENS + FORBIDDEN_SUBSTRINGS:
                assert bad not in comb
            if r["pair_kind"] == "text_replay_classical_ratio":
                assert "|" not in r["worked_trace"]
                assert r["worked_trace"].startswith("Step 1 (Scaling law):")
                assert parse_xy_answer(r["worked_trace"]) == r["answer"]
                for bad in NON_PLASMA_FORBIDDEN_TOKENS:
                    assert bad not in comb
            else:
                assert normalize_generic_answer(parse_generic_answer(r["worked_trace"])) == normalize_generic_answer(r["answer"])


def test_modular_ceiling_refuses_heldout_laws_and_predicts_cleanly(dataset_dir: Path) -> None:
    eval_recs = _load_jsonl(dataset_dir / "eval_defg_synth.jsonl")[:4]
    with pytest.raises(AssertionError):
        _assert_abc_training_only(eval_recs, "test_refusal")

    # Verify stratified fallback split includes all 3 {A,B,C} laws (F10)
    tr_recs = _load_jsonl(dataset_dir / "train_abc.jsonl")
    _tr_sub, va_sub = stratified_abc_fallback_split(tr_recs, val_frac=0.15, seed=42)
    assert {r["law_id"] for r in va_sub} == set(TRAIN_LAWS)

    # Verify canonical G1..G5 gates NEVER auto-pass when text suites are skipped (unmeasured -> False)
    syn_in = {
        "hcpa": 0.90, "fc_hcpa": 0.90, "cutoff_rate": 0.02, "completion_rate": 0.98,
        "invariance_consistency": 0.95, "invariance_both_correct": 0.90, "n_invariance_pairs": 24,
        "per_law_hcpa": {l: {"acc": 0.90, "hits": 11, "total": 12} for l in HELDOUT_LAWS},
    }
    syn_sh = {
        "hcpa": 0.25, "fc_hcpa": 0.25, "cutoff_rate": 0.02,
        "per_law_hcpa": {l: {"acc": 0.25, "hits": 3, "total": 12} for l in HELDOUT_LAWS},
    }
    real_in = {"hcpa": 0.80, "fc_hcpa": 0.80, "cutoff_rate": 0.02}
    real_sh = {"hcpa": 0.25, "fc_hcpa": 0.25, "cutoff_rate": 0.02}
    ci_ok = {"delta": 0.65, "ci95_low": 0.50, "ci95_high": 0.80}

    gates_unmeasured = compute_modular_promotion_gates(
        syn_in, syn_sh, ci_ok, real_in, real_sh, ci_ok,
        general_retention=None, text_law_knowledge=None,
        frozen_synth_hcpa=0.08, frozen_real_dev_hcpa=0.0, mode="full",
    )
    assert gates_unmeasured["gate3_general_retention"]["pass"] is False
    assert gates_unmeasured["gate3_general_retention"].get("unmeasured") is True
    assert gates_unmeasured["all_passed"] is False

    gates_full = compute_modular_promotion_gates(
        syn_in, syn_sh, ci_ok, real_in, real_sh, ci_ok,
        general_retention={"acc": 1.0, "hits": 50, "n_items": 50},
        text_law_knowledge={"pair_acc": 0.9167, "pair_hits": 11, "n_pairs": 12},
        frozen_synth_hcpa=0.08, frozen_real_dev_hcpa=0.0, mode="full",
    )
    assert gates_full["all_passed"] is True and gates_full["n_gates_passed"] == 5

    # Forward smoke check on CPU without GPU
    reader = VisualScalarReader()
    sample_paths = [Path(eval_recs[0]["image_path"])]
    pred_pairs = predict_states_from_images(reader, sample_paths, device="cpu")
    assert len(pred_pairs) == 1
    sx_hat, sy_hat = pred_pairs[0]
    prompt = format_typed_scalar_prompt("E_alfven_speed", sx_hat, sy_hat)
    assert "State X:" in prompt and "State Y:" in prompt and "ANSWER: X or ANSWER: Y" in prompt
    for tok in FORBIDDEN_SUBSTRINGS:
        assert tok not in prompt.lower()


# ---------------------------------------------------------------------------
# Wave-4: v4_readout anti-leakage + F9 + E1 Rao-Blackwell GRPO + E2/E3 gates
# ---------------------------------------------------------------------------
def test_stage2_data_v4_readout_zero_leakage_and_contract(tmp_path: Path, dataset_dir: Path) -> None:
    from hcpa.stage2_eval import get_default_pass1_readout_prompt
    from hcpa.train_lora import load_and_partition_datasets

    # Unit checks on canonical 7-channel prompt + parser
    p1 = render_readout_all7_prompt()
    assert p1 == get_default_pass1_readout_prompt()
    assert_prompt_leak_free(p1)
    assert parse_readout_all7_ratios("<think>unclosed\nn_e(Y)/n_e(X) = 1.20x") is None
    sample_ratios = {obs: round(0.5 + 0.3 * i, 2) for i, (obs, _) in enumerate(READOUT_ALL7_CHANNELS)}
    sample_trace = format_readout_all7_trace(sample_ratios)
    assert parse_readout_all7_ratios(f"<think>checking</think>\n{sample_trace}") == sample_ratios
    assert parse_readout_all7_ratios("n_e(Y)/n_e(X) = 1.20x") is None  # partial rejected by default

    out_dir = tmp_path / "stage2_v4_readout_tiny"
    build_stage2_v4_readout_dataset(
        output_dir=out_dir,
        stage1_dir=dataset_dir,
        seed=20261199,
        n_synth_train_pairs=12,
        n_real_train_pairs=6,
        n_synth_val_pairs=6,
        n_real_val_pairs=4,
        max_real_d3d_shots=20,
        max_real_mast_shots=20,
    )

    dirs_to_check: list[Path] = [out_dir]
    if (DEFAULT_STAGE2_V4_READOUT_DATA_DIR / "manifest.json").exists():
        dirs_to_check.append(DEFAULT_STAGE2_V4_READOUT_DATA_DIR)

    s1_manifest = json.loads((dataset_dir / "manifest.json").read_text(encoding="utf-8"))
    eval_d3d = set(s1_manifest["provenance"]["d3d_dev_shots_used"])
    eval_mast = set(s1_manifest["provenance"]["mast_dev_shots_used"])
    ret_norm = {re.sub(r"\s+", " ", it.prompt.strip().lower()) for it in build_general_retention_suite()}
    txt_norm = {re.sub(r"\s+", " ", it.prompt.strip().lower()) for it in build_text_law_knowledge_suite()}

    for d in dirs_to_check:
        m = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
        assert m["recipe"] == "v4_readout"
        assert m["train_laws"] == ["A_observables"]
        assert m["train_wording_families"] == ["train_readout_all7"]
        assert m["verification"]["anti_leakage_verified"] is True
        assert m["verification"]["only_law_a_observables"] is True
        assert m["provenance"]["sealed_mast_touched"] is False
        assert m["provenance"]["three_way_shot_disjoint"] is True

        tr_d3d = set(m["provenance"]["d3d_train_shots"])
        va_d3d = set(m["provenance"]["d3d_val_shots"])
        tr_mast = set(m["provenance"]["mast_train_shots"])
        va_mast = set(m["provenance"]["mast_val_shots"])
        assert tr_d3d.isdisjoint(va_d3d) and tr_d3d.isdisjoint(eval_d3d) and va_d3d.isdisjoint(eval_d3d)
        assert tr_mast.isdisjoint(va_mast) and tr_mast.isdisjoint(eval_mast) and va_mast.isdisjoint(eval_mast)

        tr = _load_jsonl(d / "stage2_train_abc.jsonl")
        va = _load_jsonl(d / "stage2_val_abc.jsonl")
        assert {r["law_id"] for r in tr + va} == {"A_observables"}
        assert {r["wording_family"] for r in tr + va} == {"train_readout_all7"}
        assert any(r["pair_kind"] == "train_readout_all7_synth" for r in tr)
        assert any(r["pair_kind"] == "train_readout_all7_real" for r in tr)

        by_pair: dict[str, list[dict]] = {}
        for r in tr + va:
            assert r["prompt"] == p1
            assert_prompt_leak_free(r["prompt"])
            norm_p = re.sub(r"\s+", " ", r["prompt"].strip().lower())
            assert norm_p not in ret_norm and norm_p not in txt_norm
            assert "|" not in r["worked_trace"]
            parsed = parse_readout_all7_ratios(r["worked_trace"])
            assert parsed is not None
            for obs in OBSERVABLE_NAMES:
                expected = max(round(float(r["true_ratios_y_over_x"][obs]), 2), 0.01)
                assert abs(parsed[obs] - expected) < 1e-6
            comb = f"{r['prompt']}\n{r['worked_trace']}".lower()
            for bad in HELDOUT_LAW_FORBIDDEN_TOKENS + FORBIDDEN_SUBSTRINGS:
                assert bad not in comb, f"Forbidden token {bad!r} in v4_readout {r['member_id']}"
            by_pair.setdefault(r["pair_id"], []).append(r)

        # Every pair is a reciprocal (X,Y)/(Y,X) flip across all 7 channels
        for pid, members in by_pair.items():
            assert len(members) == 2, f"Pair {pid} has {len(members)} members"
            ra, rb = members[0]["true_ratios_y_over_x"], members[1]["true_ratios_y_over_x"]
            for obs in OBSERVABLE_NAMES:
                assert math.isclose(ra[obs] * rb[obs], 1.0, rel_tol=1e-4, abs_tol=1e-4)

        # Cross-module verification: train_lora loader accepts v4_readout cleanly
        mm_train, val_abc, replay = load_and_partition_datasets(d, None, None, None, replay_ratio=0.0)
        assert len(mm_train) == len(tr) and len(val_abc) == len(va) and len(replay) == 0


def test_run_baselines_f9_key_fix() -> None:
    from hcpa.run_baselines import _render_markdown

    _res_dir = Path(
        os.environ.get("HCPA_RESULTS_DIR")
        or str(Path(os.environ.get("HCPA_ARTIFACTS_DIR") or os.environ.get("HCPA_ARTIFACT_DIR") or "./artifacts") / "results")
    )
    s1_json = _res_dir / "stage1_baselines.json"
    if s1_json.exists():
        payload = json.loads(s1_json.read_text(encoding="utf-8"))
        # Explicitly verify F9: removing legacy alias keeps best_trained_head_proxy_pair_acc (22.9%) intact
        payload["plain_plasma_baseline"] = dict(payload["plain_plasma_baseline"])
        payload["plain_plasma_baseline"].pop("best_head_proxy_pair_acc", None)
        payload["plain_plasma_baseline"]["best_trained_head_proxy_pair_acc"] = 0.2292
        payload["plain_plasma_baseline"]["diagnostic_pressure_head_b_proxy_pair_acc"] = 0.0
    else:
        stub_split = {
            "hcpa": 0.25, "fc_hcpa": 0.20, "item_acc": 0.50, "cutoff_rate": 0.02,
            "hcpa_hits": 12, "n_opposing_pairs": 48, "n_invariance_pairs": 24,
            "n_items": 144, "n_parsed": 140, "cutoff_count": 3,
            "invariance_consistency": 0.50, "invariance_both_correct": 0.25,
            "per_law_hcpa": {l: {"acc": 0.25, "hits": 3, "total": 12} for l in HELDOUT_LAWS},
            "fc_per_law_hcpa": {l: {"acc": 0.20, "hits": 2, "total": 12} for l in HELDOUT_LAWS},
        }
        payload = {
            "quark_snapshot": {"revision": "testrev", "shards_verified": 4},
            "vision_speed_fix": {"stock_conv3d_s": 0.10, "fixed_linear_s": 0.01, "speedup_x": 10.0, "feature_cosine_sim": 0.999999, "feature_max_abs_diff": 0.001},
            "dataset_counts": {"train_abc_items": 600, "eval_defg_synth_items": 144, "eval_defg_real_dev_items": 108},
            "vram_gib": {"allocated_peak": 12.0, "reserved_peak": 13.0},
            "quark_text_law_knowledge_nothink": {
                "n_items": 24, "item_hits": 22, "pair_acc": 0.8333, "pair_hits": 10, "n_pairs": 12,
                "item_acc": 0.9167, "cutoff_rate": 0.0, "fc_pair_acc": 0.0,
                "per_law": {l: {"acc": 0.6667, "hits": 2, "total": 3} for l in HELDOUT_LAWS},
            },
            "quark_text_law_knowledge_think": {
                "n_items": 24, "item_hits": 21, "pair_acc": 0.75, "pair_hits": 9, "n_pairs": 12,
                "item_acc": 0.875, "cutoff_rate": 0.0,
            },
            "plain_plasma_baseline": {
                "heldout_defg_interface_supported": False,
                "heldout_defg_n_pairs": 48,
                "best_trained_head_proxy_pair_acc": 0.2292,
                "best_trained_head_proxy_name": "C_magnetic_pressure",
                "diagnostic_pressure_head_b_proxy_pair_acc": 0.0,
                "train_abc_val_item_acc": 1.0,
                "train_abc_val_n": 120,
            },
            "frozen_quark_synth_intact": stub_split,
            "frozen_quark_synth_shuffled": stub_split,
            "frozen_quark_real_dev_intact": {**stub_split, "n_opposing_pairs": 54, "n_items": 108},
            "frozen_quark_real_dev_shuffled": {**stub_split, "n_opposing_pairs": 54, "n_items": 108},
            "frozen_quark_thinking_cutoff_probe": {
                "hcpa": 0.0, "hcpa_hits": 0, "n_opposing_pairs": 12, "item_acc": 0.0,
                "cutoff_rate": 1.0, "cutoff_count": 24, "n_items": 24, "n_parsed": 0,
            },
            "general_retention_reference": {"acc": 1.0, "hits": 50, "n_items": 50, "cutoff_rate": 0.0},
        }
    md = _render_markdown(payload)
    assert "best-head proxy: 22.9%" in md, "F9 regression: _render_markdown did not read best_trained_head_proxy_pair_acc (22.9%)"
    repo_md = PKG_ROOT / "STAGE1_BASELINES.md"
    if repo_md.exists():
        assert "best-head proxy: 22.9%" in repo_md.read_text(encoding="utf-8")


def test_grpo_e1_rao_blackwell_reward_and_kl_clamp() -> None:
    import torch
    from hcpa.train_grpo import (
        RewardConfig,
        compute_kl_k3,
        score_branch,
        score_rao_blackwell_pair_groups,
    )

    cfg = RewardConfig(pair_bonus=1.0, branch_correct_reward=0.25, unparsed_or_cutoff_penalty=-0.5, concise_bonus=0.1, concise_max_tokens=220)
    # Branch A: all 4 rollouts correct & concise (degenerate zero-std group!)
    a_evals = [score_branch("Step 1...\nANSWER: X", "X", 80, False, cfg) for _ in range(4)]
    # Branch B: 2 correct & concise, 2 wrong & parsed (non-degenerate!)
    b_evals = [
        score_branch("Step 1...\nANSWER: Y", "Y", 80, False, cfg),
        score_branch("Step 1...\nANSWER: X", "Y", 80, False, cfg),
        score_branch("Step 1...\nANSWER: Y", "Y", 80, False, cfg),
        score_branch("Step 1...\nANSWER: X", "Y", 80, False, cfg),
    ]
    rb = score_rao_blackwell_pair_groups(a_evals, b_evals, cfg=cfg)
    rb_perm = score_rao_blackwell_pair_groups(a_evals, list(reversed(b_evals)), cfg=cfg)

    # Exact Rao-Blackwell expectation values: p_a=1.0, p_b=0.5
    assert math.isclose(rb.p_a, 1.0) and math.isclose(rb.p_b, 0.5)
    assert math.isclose(rb.expected_pair_acc, 0.5)
    # R(a_i) = 0.25 + 0.1 + 1.0 * 1 * 0.5 = 0.85 for all i (invariant to permutation of B!)
    assert np.allclose(rb.rewards_a, 0.85)
    assert np.allclose(rb.rewards_a, rb_perm.rewards_a)
    # R(b_j): correct -> 0.25 + 0.1 + 1.0 * 1 * 1.0 = 1.35; wrong -> 0.1 (concise parsed, wrong)
    assert np.allclose(rb.rewards_b, [1.35, 0.10, 1.35, 0.10])
    # Separate branch normalization: A skips (std=0), B STILL trains with clean zero-mean unit-scale advantages!
    assert rb.skip_a is True and np.allclose(rb.adv_a, 0.0)
    assert rb.skip_b is False and abs(float(rb.adv_b.mean())) < 1e-12
    assert rb.adv_b[0] > 0.0 and rb.adv_b[1] < 0.0

    # E4: KL k3 clamps log-ratio delta to [-5.0, 5.0] and stays strictly non-negative & finite
    cur = torch.tensor([0.0, -50.0, 50.0], dtype=torch.float32)
    ref = torch.tensor([0.0, 50.0, -50.0], dtype=torch.float32)
    kl = compute_kl_k3(cur, ref)
    assert torch.all(torch.isfinite(kl)) and torch.all(kl >= 0.0)
    assert float(kl[0]) == pytest.approx(0.0, abs=1e-6)
    assert float(kl[1]) == pytest.approx(math.exp(5.0) - 5.0 - 1.0, rel=1e-5)
    assert float(kl[2]) == pytest.approx(math.exp(-5.0) + 5.0 - 1.0, rel=1e-5)


def test_e2_e3_canonical_gates_and_text_suite_decoupling() -> None:
    from hcpa.stage2_eval import (
        CONCISE_SYSTEM_PROMPT,
        PHYSICS_FIRST_SYSTEM_PROMPT,
        build_arg_parser,
        compute_promotion_gates,
        resolve_system_prompt,
    )

    # E2: G1 & G5 follow literal /goal generative HCPA without hard fc_delta >= +5pp veto,
    # while keeping F14 forced-choice diagnostics recorded.
    syn_in = {
        "hcpa": 0.75, "fc_hcpa": 0.0, "cutoff_rate": 0.02, "completion_rate": 0.98,
        "invariance_consistency": 0.88, "invariance_both_correct": 0.70, "n_invariance_pairs": 24,
        "per_law_hcpa": {l: {"acc": 0.75, "hits": 9, "total": 12} for l in HELDOUT_LAWS},
    }
    syn_sh = {
        "hcpa": 0.25, "fc_hcpa": 0.0, "cutoff_rate": 0.02,
        "per_law_hcpa": {l: {"acc": 0.25, "hits": 3, "total": 12} for l in HELDOUT_LAWS},
    }
    real_in = {"hcpa": 0.65, "fc_hcpa": 0.0, "cutoff_rate": 0.02}
    real_sh = {"hcpa": 0.25, "fc_hcpa": 0.0, "cutoff_rate": 0.02}
    ci_ok = {"delta": 0.50, "ci95_low": 0.30, "ci95_high": 0.70}
    ret_ok = {"acc": 1.0, "hits": 50, "n_items": 50}
    txt_ok = {"pair_acc": 0.9167, "pair_hits": 11, "n_pairs": 12}

    gates = compute_promotion_gates(
        syn_in, syn_sh, ci_ok, real_in, real_sh, ci_ok, ret_ok, txt_ok,
        frozen_synth_hcpa=0.20, frozen_real_dev_hcpa=0.24, mode="full",
    )
    assert gates["gate1_shuffle_sensitivity"]["pass"] is True
    assert gates["gate1_shuffle_sensitivity"]["fc_synth_intact_minus_shuffled"] == 0.0
    assert gates["gate1_shuffle_sensitivity"]["fc_diagnostic_ge_5pp"] is False
    assert gates["gate5_real_dev_emergence"]["pass"] is True
    assert gates["gate5_real_dev_emergence"]["fc_diagnostic_ge_5pp"] is False
    assert gates["n_gates_passed"] == 5 and gates["all_passed"] is True

    # E3: Default text-max-new-tokens is 1280 and prompt presets resolve cleanly
    args = build_arg_parser().parse_args(["--full", "--prompt-style", "physics_first", "--out-json", "dummy.json"])
    assert args.text_max_new_tokens == 1280
    sys_p, style = resolve_system_prompt(args.system_prompt, args.prompt_style)
    assert style == "physics_first" and sys_p == PHYSICS_FIRST_SYSTEM_PROMPT
    assert resolve_system_prompt(None, "concise") == (CONCISE_SYSTEM_PROMPT, "concise")
