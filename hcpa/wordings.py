"""Strictly disjoint wording families, forbidden-token guards, tightened parsers, and reference text suites.

Owns all natural-language prompt generation for HCPA training vs. held-out evaluation,
plus the two text-only reference suites:
  1. TEXT_LAW_KNOWLEDGE_SUITE: confirms Quark knows {D, E, F, G} equations in text.
  2. GENERAL_RETENTION_SUITE: 50 general physics & math items for retention gating.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass

from hcpa.physics_laws import LAW_DISPLAY_NAMES

# Fixed visual-channel legend (purely qualitative: zero numeric calibration ticks or machine names).
# Explicitly states the shared logarithmic vertical height scale (F2 / Option A).
VISUAL_CHANNEL_LEGEND = (
    "The image displays two unlabeled pure-deuterium fusion plasma states (equal Z_eff and Coulomb logarithm): "
    "State X occupies the upper half and State Y occupies the lower half, separated by a dark horizontal bar. "
    "From left to right, seven color-coded continuous bands encode physical plasma quantities. "
    "All seven bands share an identical logarithmic vertical height scale from the bottom baseline of each panel: "
    "an equal vertical height increase represents the same multiplicative factor across every channel "
    "(and brighter shading reinforces higher magnitude): "
    "(1) cyan = electron density n_e, "
    "(2) orange-red = electron temperature T_e, "
    "(3) blue = toroidal magnetic field B_T, "
    "(4) magenta = plasma current I_p, "
    "(5) green = minor radius a (vertical height and cross-section glow), "
    "(6) yellow = major radius R_0 (vertical height and horizontal axis shift), "
    "(7) purple = edge safety factor q_95 (vertical height and helical stripe density)."
)

# Forbidden strings that must NEVER appear in pure continuous HCPA prompts or metadata exposed to models.
FORBIDDEN_SUBSTRINGS: tuple[str, ...] = (
    "diii-d",
    "diiid",
    "d3d",
    "mast",
    "jet",
    "iter",
    "asdex",
    "c-mod",
    "east",
    "hbtep",
    "hbt-ep",
    "shot_",
    "efit",
    "parquet",
)

# Strictly disjoint wording families: TRAIN_WORDING_FAMILIES vs EVAL_WORDING_FAMILIES.
TRAIN_COMPARISON_WORDING_FAMILIES: tuple[str, ...] = (
    "train_comparative_brief",
    "train_lab_direct",
    "train_operator_check",
)

TRAIN_WORDING_FAMILIES: dict[str, str] = {
    "train_lab_direct": (
        "{legend}\n\n"
        "Compare the upper plasma (X) and lower plasma (Y). "
        "Which state has the larger {law_name}? "
        "Reply on the final line with exactly: ANSWER: X or ANSWER: Y."
    ),
    "train_operator_check": (
        "{legend}\n\n"
        "Looking strictly at the continuous channel display above, determine whether "
        "State X or State Y exhibits a higher {law_name}. "
        "End your response with exactly ANSWER: X or ANSWER: Y."
    ),
    "train_comparative_brief": (
        "{legend}\n\n"
        "Between the top state (X) and bottom state (Y), identify the state with "
        "greater {law_name}. Conclude with exactly ANSWER: X or ANSWER: Y."
    ),
    "train_readout_all7": (
        "{legend}\n\n"
        "Read all seven continuous plasma bands from left to right on the shared logarithmic "
        "vertical scale and report each approximate dimensionless ratio State Y / State X "
        "(electron density, electron temperature, toroidal magnetic field, plasma current, "
        "minor radius, major radius, and edge safety factor), one per line using the channel "
        "symbols from the legend in the format symbol(Y)/symbol(X) = <ratio>x."
    ),
}

# Canonical 7-channel ordering and display symbols for Wave-4 Pass-1 all-channel readout.
READOUT_ALL7_CHANNELS: tuple[tuple[str, str], ...] = (
    ("ne_1e19_m3", "n_e"),
    ("te_keV", "T_e"),
    ("bt_T", "B_T"),
    ("ip_MA", "I_p"),
    ("a_m", "a"),
    ("r0_m", "R_0"),
    ("q95", "q_95"),
)

_READOUT_CHANNEL_REGEXES: dict[str, re.Pattern[str]] = {
    "ne_1e19_m3": re.compile(
        r"(?i)(?:^|[\s\*`•\-,;:(])n_?e\s*\(\s*Y\s*\)\s*/\s*n_?e\s*\(\s*X\s*\)\s*(?:=|≈|~|:)\s*([0-9]+(?:\.[0-9]+)?)\s*x?"
    ),
    "te_keV": re.compile(
        r"(?i)(?:^|[\s\*`•\-,;:(])T_?e\s*\(\s*Y\s*\)\s*/\s*T_?e\s*\(\s*X\s*\)\s*(?:=|≈|~|:)\s*([0-9]+(?:\.[0-9]+)?)\s*x?"
    ),
    "bt_T": re.compile(
        r"(?i)(?:^|[\s\*`•\-,;:(])B_?T\s*\(\s*Y\s*\)\s*/\s*B_?T\s*\(\s*X\s*\)\s*(?:=|≈|~|:)\s*([0-9]+(?:\.[0-9]+)?)\s*x?"
    ),
    "ip_MA": re.compile(
        r"(?i)(?:^|[\s\*`•\-,;:(])I_?p\s*\(\s*Y\s*\)\s*/\s*I_?p\s*\(\s*X\s*\)\s*(?:=|≈|~|:)\s*([0-9]+(?:\.[0-9]+)?)\s*x?"
    ),
    "a_m": re.compile(
        r"(?i)(?:^|[\s\*`•\-,;:(])a\s*\(\s*Y\s*\)\s*/\s*a\s*\(\s*X\s*\)\s*(?:=|≈|~|:)\s*([0-9]+(?:\.[0-9]+)?)\s*x?"
    ),
    "r0_m": re.compile(
        r"(?i)(?:^|[\s\*`•\-,;:(])R_?0\s*\(\s*Y\s*\)\s*/\s*R_?0\s*\(\s*X\s*\)\s*(?:=|≈|~|:)\s*([0-9]+(?:\.[0-9]+)?)\s*x?"
    ),
    "q95": re.compile(
        r"(?i)(?:^|[\s\*`•\-,;:(])q_?95\s*\(\s*Y\s*\)\s*/\s*q_?95\s*\(\s*X\s*\)\s*(?:=|≈|~|:)\s*([0-9]+(?:\.[0-9]+)?)\s*x?"
    ),
}

EVAL_WORDING_FAMILIES: dict[str, str] = {
    "eval_unseen_diagnostic": (
        "{legend}\n\n"
        "Inspect the two continuous plasma snapshots shown vertically (X on top, Y on bottom). "
        "Applying plasma physics principles to the visual channels, select the snapshot "
        "characterized by a higher {law_name}. Output only ANSWER: X or ANSWER: Y on your last line."
    ),
    "eval_unseen_audit": (
        "{legend}\n\n"
        "Evaluate the upper (X) versus lower (Y) discharge representations purely from the "
        "encoded physical profiles. Which discharge possesses the larger {law_name}? "
        "State your final verdict strictly as ANSWER: X or ANSWER: Y."
    ),
    "eval_unseen_counterfactual": (
        "{legend}\n\n"
        "Two contrasting tokamak equilibria appear in the upper (X) and lower (Y) panels. "
        "Using standard magnetic-confinement scaling laws, judge whether X or Y attains "
        "the greater {law_name}. Finish strictly with ANSWER: X or ANSWER: Y."
    ),
}

# Strict terminal ANSWER: X / ANSWER: Y line matcher (F12):
# Must end at end-of-line (with optional markdown/period), never accepting trailing prose
# like "ANSWER: X is wrong" or disjunctions like "ANSWER: X or ANSWER: Y".
_ANSWER_XY_LINE_RE = re.compile(
    r"(?mi)(?:^|\bFinal\s+(?:verdict|answer)\s*[:\-]?\s*)[\*\`\s]*ANSWER\s*:\s*[\*\`]*([XY])[\*\`]*\s*\.?\s*$"
)
_ANY_ANSWER_DIRECTIVE_RE = re.compile(r"(?i)\bANSWER\s*:")
_DISJUNCTION_ANSWER_RE = re.compile(r"(?i)\bANSWER\s*:\s*[\*\`]*[XY][\*\`]*\s*(?:or|/|and)\s*(?:ANSWER\s*:\s*)?[\*\`]*[XY]")
_ANSWER_GENERIC_LINE_RE = re.compile(r"(?mi)\bANSWER\s*:\s*([^\n]+)")


def render_prompt(
    law_id: str,
    family_name: str,
    split: str,
    observable_label: str | None = None,
) -> str:
    """Format a leak-free multimodal HCPA prompt from the requested split's wording family."""
    table = TRAIN_WORDING_FAMILIES if split == "train" else EVAL_WORDING_FAMILIES
    if family_name not in table:
        raise KeyError(f"Wording family {family_name!r} is not in split {split!r}")
    law_name = observable_label if (law_id == "A_observables" and observable_label) else LAW_DISPLAY_NAMES[law_id]
    prompt = table[family_name].format(legend=VISUAL_CHANNEL_LEGEND, law_name=law_name)
    assert_prompt_leak_free(prompt)
    return prompt


def render_readout_all7_prompt() -> str:
    """Format the leak-free Wave-4 Pass-1 all-7-channel visual ratio readout prompt."""
    prompt = TRAIN_WORDING_FAMILIES["train_readout_all7"].format(legend=VISUAL_CHANNEL_LEGEND)
    assert_prompt_leak_free(prompt)
    return prompt


def format_readout_all7_trace(ratios_y_over_x: dict[str, float]) -> str:
    """Format exact 7-line dimensionless Y/X ratio table rounded to 2 decimal places."""
    lines: list[str] = []
    for obs_key, sym in READOUT_ALL7_CHANNELS:
        val = float(ratios_y_over_x[obs_key])
        if not (val > 0.0) or val != val or val == float("inf"):
            raise ValueError(f"Invalid ratio for {obs_key}: {val!r}")
        rounded = max(round(val, 2), 0.01)
        lines.append(f"{sym}(Y)/{sym}(X) = {rounded:.2f}x")
    return "\n".join(lines)


def parse_readout_all7_ratios(
    response_text: str,
    allow_partial: bool = False,
    require_closed_think: bool = False,
) -> dict[str, float] | None:
    """Parse all 7 dimensionless Y/X channel ratios strictly outside closed `<think>` blocks.

    Returns a dict keyed by `OBSERVABLE_NAMES` (`ne_1e19_m3`, ..., `q95`) with strictly positive
    finite floats, or `None` if `<think>` is unclosed or (when `allow_partial=False`) fewer than
    all 7 channels are present.
    """
    cleaned = _extract_post_think_text(response_text, require_closed_think=require_closed_think)
    if not cleaned:
        return None
    norm = cleaned.replace("$", "").replace("**", "").replace("`", "")
    parsed: dict[str, float] = {}
    for obs_key, pat in _READOUT_CHANNEL_REGEXES.items():
        matches = pat.findall(norm)
        if not matches:
            continue
        try:
            val = float(matches[-1])
        except ValueError:
            continue
        if val > 0.0 and val == val and val != float("inf"):
            parsed[obs_key] = val
    if len(parsed) == len(READOUT_ALL7_CHANNELS):
        return parsed
    if allow_partial and parsed:
        return parsed
    return None


def assert_prompt_leak_free(prompt: str) -> None:
    """Verify prompt contains no machine names, shot IDs, or embedded plasma measurements."""
    lower = prompt.lower()
    for bad in FORBIDDEN_SUBSTRINGS:
        if bad in lower:
            raise AssertionError(f"Forbidden leakage token {bad!r} found in prompt")
    body = prompt.replace(VISUAL_CHANNEL_LEGEND, "")
    if re.search(r"\d", body):
        raise AssertionError(f"Numeric digit leaked into visual prompt body: {body!r}")


def _extract_post_think_text(response_text: str, require_closed_think: bool = False) -> str | None:
    """Return text strictly outside closed `<think>...</think>` blocks, or None if unclosed (F12).

    When `require_closed_think=True` (for `enable_thinking=True` outputs whose prompt opened `<think>`),
    an explicit closing `</think>` tag is mandatory so truncated traces never leak into answer parsing.
    """
    if not response_text or not response_text.strip():
        return None
    lower = response_text.lower()
    last_open = lower.rfind("<think>")
    last_close = lower.rfind("</think>")
    if require_closed_think and last_close == -1:
        return None
    if last_open != -1 and last_close < last_open:
        # Unclosed thinking block -> reject!
        return None
    if last_close != -1:
        cleaned = response_text[last_close + len("</think>") :]
    else:
        cleaned = response_text
    if "<think>" in cleaned.lower():
        return None
    return cleaned.strip()


def parse_xy_answer(response_text: str, require_closed_think: bool = False) -> str | None:
    """Strictly extract one unambiguous final 'X' or 'Y' outside closed thinking blocks (F12).

    Returns `None` on:
      - Unclosed `<think>` blocks (or missing `</think>` when `require_closed_think=True`);
      - Contradictory final answers (both `ANSWER: X` and `ANSWER: Y`);
      - Non-terminal sentences (e.g. `ANSWER: X is wrong`) or disjunctions (`ANSWER: X or Y`);
      - Missing final verdict.
    """
    cleaned = _extract_post_think_text(response_text, require_closed_think=require_closed_think)
    if not cleaned:
        return None

    lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
    if not lines:
        return None

    matched_choices: list[str] = []
    saw_malformed_directive = False
    for ln in lines:
        if _ANY_ANSWER_DIRECTIVE_RE.search(ln):
            if _DISJUNCTION_ANSWER_RE.search(ln):
                saw_malformed_directive = True
                continue
            m = _ANSWER_XY_LINE_RE.search(ln)
            if m:
                matched_choices.append(m.group(1).upper())
            else:
                saw_malformed_directive = True

    if matched_choices:
        unique = set(matched_choices)
        if len(unique) > 1:
            # Contradictory ANSWER: X and ANSWER: Y in the same post-think response
            return None
        # Also require the final line itself to carry the verdict if there was a trailing malformed line
        last_line = lines[-1]
        if _ANY_ANSWER_DIRECTIVE_RE.search(last_line) and not _ANSWER_XY_LINE_RE.search(last_line):
            return None
        return matched_choices[-1]

    if saw_malformed_directive:
        return None

    # Fallback only when NO ANSWER: directive appeared at all: standalone single-token X or Y on last line
    m_final = re.fullmatch(r"[\*\`_\s]*([XY])[\*\`_\.\s]*", lines[-1], re.IGNORECASE)
    if m_final:
        return m_final.group(1).upper()
    return None


def normalize_generic_answer(val: str | None) -> str:
    """Canonical normalization for scalar/fraction/token answers in retention suites (F13)."""
    if val is None:
        return ""
    s = val.strip()
    # Iteratively strip outer markdown wrappers, quotes, LaTeX math delimiters, and trailing punctuation
    prev = None
    while prev != s:
        prev = s
        s = s.strip()
        s = re.sub(r"^\\text\{(.*)\}$", r"\1", s)
        s = s.replace("\\(", "").replace("\\)", "").replace("\\[", "").replace("\\]", "")
        s = s.strip("*`_~$\"'")
        s = s.rstrip(".,;:!")
        s = s.strip("*`_~$\"'")
    s_low = re.sub(r"\s+", "", s.lower())
    # Canonicalize simple LaTeX fractions \frac{a}{b} or \dfrac{a}{b} -> a/b
    frac_m = re.fullmatch(r"\\d?frac\{(-?\d+)\}\{(-?\d+)\}", s_low)
    if frac_m:
        s_low = f"{frac_m.group(1)}/{frac_m.group(2)}"
    if s_low in ("0.5", ".5", "1/2"):
        return "1/2"
    if s_low in ("1/9",):
        return "1/9"
    if s_low in ("gradp", "∇p", "\\nablap", "delp", "gradientofp"):
        return "gradp"
    # Canonicalize trailing .0 on integer strings (e.g. "391.0" -> "391")
    int_float_m = re.fullmatch(r"(-?\d+)\.0+", s_low)
    if int_float_m:
        s_low = int_float_m.group(1)
    return s_low


def parse_generic_answer(response_text: str, require_closed_think: bool = False) -> str | None:
    """Extract normalized scalar/token after ANSWER: strictly outside closed thinking blocks (F12/F13)."""
    cleaned = _extract_post_think_text(response_text, require_closed_think=require_closed_think)
    if not cleaned:
        return None
    matches = _ANSWER_GENERIC_LINE_RE.findall(cleaned)
    if not matches:
        return None
    raw = matches[-1].strip()
    # Strip markdown/punctuation consistently while preserving readable form
    prev = None
    while prev != raw:
        prev = raw
        raw = raw.strip().strip("*`_~$\"'").rstrip(".,;:!").strip("*`_~$\"'")
    return raw if raw else None


@dataclass(frozen=True)
class TextEvalItem:
    item_id: str
    category: str
    prompt: str
    expected: str


# Alias matching Stage-4 v3 text-law suite contract (identical dataclass type as v2).
TextLawItem = TextEvalItem


def build_text_law_knowledge_suite() -> list[TextEvalItem]:
    """24 text-only opposing-variation questions over {D, E, F, G} confirming Quark's text physics."""
    items: list[TextEvalItem] = [
        # D: Spitzer resistivity eta ~ T_e^(-3/2) (6 items = 3 opposing pairs against p_e)
        TextEvalItem(
            "text_D_1a", "D_spitzer_resistivity",
            "Two pure-deuterium plasmas have State X: n_e=6e19 m^-3, T_e=1.0 keV; State Y: n_e=2e19 m^-3, T_e=2.0 keV. "
            "Which state has higher Spitzer electrical resistivity? Reply on the last line with exactly ANSWER: X or ANSWER: Y.", "X",
        ),
        TextEvalItem(
            "text_D_1b", "D_spitzer_resistivity",
            "Two pure-deuterium plasmas have State X: n_e=4e19 m^-3, T_e=3.0 keV; State Y: n_e=4e19 m^-3, T_e=1.5 keV. "
            "Which state has higher Spitzer electrical resistivity? Reply on the last line with exactly ANSWER: X or ANSWER: Y.", "Y",
        ),
        TextEvalItem(
            "text_D_2a", "D_spitzer_resistivity",
            "Compare State X (n_e=8e19 m^-3, T_e=0.8 keV, B_T=1.2 T) and State Y (n_e=3e19 m^-3, T_e=1.6 keV, B_T=2.4 T). "
            "Which state has higher Spitzer resistivity (assume equal Z_eff and Coulomb logarithm)? End with ANSWER: X or ANSWER: Y.", "X",
        ),
        TextEvalItem(
            "text_D_2b", "D_spitzer_resistivity",
            "Compare State X (n_e=5e19 m^-3, T_e=4.0 keV, B_T=2.0 T) and State Y (n_e=5e19 m^-3, T_e=1.8 keV, B_T=0.9 T). "
            "Which state has higher Spitzer resistivity (assume equal Z_eff and Coulomb logarithm)? End with ANSWER: X or ANSWER: Y.", "Y",
        ),
        TextEvalItem(
            "text_D_3a", "D_spitzer_resistivity",
            "State X has T_e=1.2 keV and n_e=7e19 m^-3 (higher electron pressure); State Y has T_e=2.5 keV and n_e=2e19 m^-3. "
            "Which has larger Spitzer parallel resistivity? Reply with ANSWER: X or ANSWER: Y.", "X",
        ),
        TextEvalItem(
            "text_D_3b", "D_spitzer_resistivity",
            "State X has T_e=3.5 keV and n_e=5e19 m^-3 (higher electron pressure); State Y has T_e=1.4 keV and n_e=5e19 m^-3. "
            "Which has larger Spitzer parallel resistivity? Reply with ANSWER: X or ANSWER: Y.", "Y",
        ),
        # E: Alfven speed v_A ~ B / sqrt(n_e) (6 items = 3 opposing pairs)
        TextEvalItem(
            "text_E_1a", "E_alfven_speed",
            "Two deuterium plasmas have State X: B_T=1.0 T, n_e=2.0e19 m^-3; State Y: B_T=2.0 T, n_e=3.0e19 m^-3. "
            "Both B_T and n_e are higher in Y. Which state has higher Alfven speed? End with ANSWER: X or ANSWER: Y.", "Y",
        ),
        TextEvalItem(
            "text_E_1b", "E_alfven_speed",
            "Two deuterium plasmas have State X: B_T=1.0 T, n_e=2.0e19 m^-3; State Y: B_T=1.2 T, n_e=8.0e19 m^-3. "
            "Both B_T and n_e are higher in Y. Which state has higher Alfven speed? End with ANSWER: X or ANSWER: Y.", "X",
        ),
        TextEvalItem(
            "text_E_2a", "E_alfven_speed",
            "State X: B_T=0.8 T, n_e=1.5e19 m^-3; State Y: B_T=1.6 T, n_e=2.0e19 m^-3 (same ion mass). "
            "Which state has the larger Alfven wave speed? End with ANSWER: X or ANSWER: Y.", "Y",
        ),
        TextEvalItem(
            "text_E_2b", "E_alfven_speed",
            "State X: B_T=0.8 T, n_e=1.5e19 m^-3; State Y: B_T=1.0 T, n_e=6.0e19 m^-3 (same ion mass). "
            "Which state has the larger Alfven wave speed? End with ANSWER: X or ANSWER: Y.", "X",
        ),
        TextEvalItem(
            "text_E_3a", "E_alfven_speed",
            "Compare deuterium plasmas State X (B_T=1.2 T, n_e=3.0e19 m^-3) and State Y (B_T=2.4 T, n_e=4.5e19 m^-3). "
            "Which has greater Alfven velocity? Reply with ANSWER: X or ANSWER: Y.", "Y",
        ),
        TextEvalItem(
            "text_E_3b", "E_alfven_speed",
            "Compare deuterium plasmas State X (B_T=1.2 T, n_e=3.0e19 m^-3) and State Y (B_T=1.5 T, n_e=10.0e19 m^-3). "
            "Which has greater Alfven velocity? Reply with ANSWER: X or ANSWER: Y.", "X",
        ),
        # F: Greenwald fraction f_G ~ n_e * a^2 / I_p (6 items = 3 opposing pairs)
        TextEvalItem(
            "text_F_1a", "F_greenwald_fraction",
            "Two discharges with equal minor radius a=0.5 m have State X: n_e=3.0e19 m^-3, I_p=1.0 MA; "
            "State Y: n_e=7.0e19 m^-3, I_p=1.3 MA. Which state has higher Greenwald density fraction? End with ANSWER: X or ANSWER: Y.", "Y",
        ),
        TextEvalItem(
            "text_F_1b", "F_greenwald_fraction",
            "Two discharges with equal minor radius a=0.5 m have State X: n_e=3.0e19 m^-3, I_p=1.0 MA; "
            "State Y: n_e=3.8e19 m^-3, I_p=2.2 MA. Which state has higher Greenwald density fraction? End with ANSWER: X or ANSWER: Y.", "X",
        ),
        TextEvalItem(
            "text_F_2a", "F_greenwald_fraction",
            "State X: n_e=2.5e19 m^-3, I_p=0.8 MA, a=0.6 m; State Y: n_e=6.0e19 m^-3, I_p=1.0 MA, a=0.6 m. "
            "Which state has the larger Greenwald fraction f_G = n_e / n_G? Reply with ANSWER: X or ANSWER: Y.", "Y",
        ),
        TextEvalItem(
            "text_F_2b", "F_greenwald_fraction",
            "State X: n_e=2.5e19 m^-3, I_p=0.8 MA, a=0.6 m; State Y: n_e=3.2e19 m^-3, I_p=1.8 MA, a=0.6 m. "
            "Which state has the larger Greenwald fraction f_G = n_e / n_G? Reply with ANSWER: X or ANSWER: Y.", "X",
        ),
        TextEvalItem(
            "text_F_3a", "F_greenwald_fraction",
            "With equal minor radius a=0.55 m, State X has n_e=4.0e19 m^-3, I_p=1.2 MA and State Y has n_e=9.0e19 m^-3, I_p=1.5 MA. "
            "Which state is closer to or higher in Greenwald density fraction? Reply with ANSWER: X or ANSWER: Y.", "Y",
        ),
        TextEvalItem(
            "text_F_3b", "F_greenwald_fraction",
            "With equal minor radius a=0.55 m, State X has n_e=4.0e19 m^-3, I_p=1.2 MA and State Y has n_e=5.0e19 m^-3, I_p=2.4 MA. "
            "Which state is closer to or higher in Greenwald density fraction? Reply with ANSWER: X or ANSWER: Y.", "X",
        ),
        # G: Trapped-electron collisionality nu*_e ~ n_e * q95 * R_0^(5/2) / (T_e^2 * a^(3/2)) (6 items = 3 opposing pairs)
        TextEvalItem(
            "text_G_1a", "G_collisionality",
            "Two plasmas with identical geometry (same R_0, a, and q95=4) have State X: n_e=2.0e19 m^-3, T_e=1.5 keV; "
            "State Y: n_e=6.0e19 m^-3, T_e=1.8 keV. Which has higher trapped-electron collisionality nu*? End with ANSWER: X or ANSWER: Y.", "Y",
        ),
        TextEvalItem(
            "text_G_1b", "G_collisionality",
            "Two plasmas with identical geometry (same R_0, a, and q95=4) have State X: n_e=2.0e19 m^-3, T_e=1.5 keV; "
            "State Y: n_e=2.8e19 m^-3, T_e=2.8 keV. Which has higher trapped-electron collisionality nu*? End with ANSWER: X or ANSWER: Y.", "X",
        ),
        TextEvalItem(
            "text_G_2a", "G_collisionality",
            "With equal R_0, a, and q95, State X has n_e=3.0e19 m^-3, T_e=1.0 keV and State Y has n_e=9.0e19 m^-3, T_e=1.2 keV. "
            "Which state has greater dimensionless trapped-electron collisionality? Reply with ANSWER: X or ANSWER: Y.", "Y",
        ),
        TextEvalItem(
            "text_G_2b", "G_collisionality",
            "With equal R_0, a, and q95, State X has n_e=3.0e19 m^-3, T_e=1.0 keV and State Y has n_e=4.0e19 m^-3, T_e=2.0 keV. "
            "Which state has greater dimensionless trapped-electron collisionality? Reply with ANSWER: X or ANSWER: Y.", "X",
        ),
        TextEvalItem(
            "text_G_3a", "G_collisionality",
            "Holding q95, R_0, and minor radius a constant, compare State X (n_e=1.5e19 m^-3, T_e=2.0 keV) vs State Y (n_e=5.0e19 m^-3, T_e=2.4 keV). "
            "Which state has higher trapped-electron collisionality? End with ANSWER: X or ANSWER: Y.", "Y",
        ),
        TextEvalItem(
            "text_G_3b", "G_collisionality",
            "Holding q95, R_0, and minor radius a constant, compare State X (n_e=1.5e19 m^-3, T_e=2.0 keV) vs State Y (n_e=2.1e19 m^-3, T_e=3.6 keV). "
            "Which state has higher trapped-electron collisionality? End with ANSWER: X or ANSWER: Y.", "X",
        ),
    ]
    return items


def build_general_retention_suite() -> list[TextEvalItem]:
    """50 deterministic off-target physics & math questions for Stage-2 retention gating."""
    raw: list[tuple[str, str, str]] = [
        ("math", "Compute 17 * 23. Reply on the last line with ANSWER: <integer>.", "391"),
        ("math", "Compute 144 / 12 + 19. Reply on the last line with ANSWER: <integer>.", "31"),
        ("math", "What is 2^10? Reply on the last line with ANSWER: <integer>.", "1024"),
        ("math", "Solve for x: 3x - 11 = 25. Reply on the last line with ANSWER: <integer>.", "12"),
        ("math", "Compute the derivative of x^4 at x = 2. Reply on the last line with ANSWER: <integer>.", "32"),
        ("math", "Evaluate the definite integral of 2x from x=0 to x=5. Reply on the last line with ANSWER: <integer>.", "25"),
        ("math", "What is the greatest common divisor of 84 and 126? Reply on the last line with ANSWER: <integer>.", "42"),
        ("math", "What is the sum of interior angles of a hexagon in degrees? Reply on the last line with ANSWER: <integer>.", "720"),
        ("math", "Compute 7! / 5!. Reply on the last line with ANSWER: <integer>.", "42"),
        ("math", "If log_10(x) = 3, what is x? Reply on the last line with ANSWER: <integer>.", "1000"),
        ("math", "What is the hypotenuse of a right triangle with legs 5 and 12? Reply on the last line with ANSWER: <integer>.", "13"),
        ("math", "Compute the determinant of [[4, 2], [3, 5]]. Reply on the last line with ANSWER: <integer>.", "14"),
        ("math", "Sum the first 10 positive integers (1 + 2 + ... + 10). Reply on the last line with ANSWER: <integer>.", "55"),
        ("math", "What is 15% of 240? Reply on the last line with ANSWER: <integer>.", "36"),
        ("math", "Solve x^2 = 169 for x > 0. Reply on the last line with ANSWER: <integer>.", "13"),
        ("mechanics", "A 4 kg mass accelerates at 3 m/s^2. What is the net force in N? Reply with ANSWER: <integer>.", "12"),
        ("mechanics", "A 2 kg ball moves at 6 m/s. What is its kinetic energy in J? Reply with ANSWER: <integer>.", "36"),
        ("mechanics", "A constant 20 N force pushes an object 5 m along the force direction. Work done in J? Reply with ANSWER: <integer>.", "100"),
        ("mechanics", "A 3 kg object moving at 4 m/s has what momentum magnitude in kg*m/s? Reply with ANSWER: <integer>.", "12"),
        ("mechanics", "A spring with k = 200 N/m is compressed by 0.1 m. Stored potential energy in J? Reply with ANSWER: <integer>.", "1"),
        ("mechanics", "Under constant acceleration from rest at 4 m/s^2 for 5 s, what distance in m is traveled? Reply with ANSWER: <integer>.", "50"),
        ("mechanics", "If the radius of a circular orbit doubles at constant speed, centripetal acceleration changes by what factor? Reply with ANSWER: <fraction>.", "1/2"),
        ("mechanics", "Power delivered when 600 J of work is done uniformly in 15 s (in W)? Reply with ANSWER: <integer>.", "40"),
        ("mechanics", "A lever has effort arm 4 m and load arm 1 m. Ideal mechanical advantage? Reply with ANSWER: <integer>.", "4"),
        ("mechanics", "If mass doubles and velocity is unchanged, kinetic energy changes by what factor? Reply with ANSWER: <integer>.", "2"),
        ("em", "A 12 V battery drives a 4 ohm resistor. What is the current in A? Reply with ANSWER: <integer>.", "3"),
        ("em", "Two 6 ohm resistors in parallel have what equivalent resistance in ohms? Reply with ANSWER: <integer>.", "3"),
        ("em", "Two 6 ohm resistors in series have what equivalent resistance in ohms? Reply with ANSWER: <integer>.", "12"),
        ("em", "Power dissipated by 2 A flowing through a 5 ohm resistor in W? Reply with ANSWER: <integer>.", "20"),
        ("em", "A 10 uF capacitor charged to 10 V stores how much charge in uC? Reply with ANSWER: <integer>.", "100"),
        ("em", "If distance between two point charges triples, electrostatic force changes by what factor? Reply with ANSWER: <fraction>.", "1/9"),
        ("em", "Magnetic force on a charge moving strictly parallel to a uniform magnetic field B (in N)? Reply with ANSWER: <integer>.", "0"),
        ("em", "A wave has frequency 50 Hz and wavelength 4 m. What is its speed in m/s? Reply with ANSWER: <integer>.", "200"),
        ("em", "In vacuum, Maxwell's equation for divergence of B equals what integer? Reply with ANSWER: <integer>.", "0"),
        ("em", "An ideal transformer has 100 primary turns, 400 secondary turns, and 10 V primary voltage. Secondary voltage in V? Reply with ANSWER: <integer>.", "40"),
        ("thermo", "For an ideal gas at constant temperature, if volume halves, pressure multiplies by what integer? Reply with ANSWER: <integer>.", "2"),
        ("thermo", "Carnot efficiency (as a percentage integer) between T_hot=600 K and T_cold=300 K? Reply with ANSWER: <integer>.", "50"),
        ("thermo", "In an isothermal expansion of an ideal gas, the change in internal energy Delta U equals what integer? Reply with ANSWER: <integer>.", "0"),
        ("thermo", "If absolute temperature of a blackbody doubles, total radiated power multiplies by what integer? Reply with ANSWER: <integer>.", "16"),
        ("thermo", "Convert 27 degrees Celsius to Kelvin (using 273). Reply with ANSWER: <integer>.", "300"),
        ("plasma", "In ideal MHD equilibrium, J x B equals what gradient? Reply with ANSWER: grad p.", "grad p"),
        ("plasma", "If plasma electron density quadruples at fixed magnetic field, the plasma frequency multiplies by what integer? Reply with ANSWER: <integer>.", "2"),
        ("plasma", "If magnetic field B doubles at fixed particle mass and charge, cyclotron frequency multiplies by what integer? Reply with ANSWER: <integer>.", "2"),
        ("plasma", "If magnetic field B doubles at fixed perpendicular speed, the Larmor radius changes by what factor? Reply with ANSWER: <fraction>.", "1/2"),
        ("plasma", "If both electron density and temperature double, ideal electron thermal pressure multiplies by what integer? Reply with ANSWER: <integer>.", "4"),
        ("plasma", "If magnetic field B triples, magnetic pressure B^2/(2*mu_0) multiplies by what integer? Reply with ANSWER: <integer>.", "9"),
        ("plasma", "In a tokamak, does higher edge safety factor q95 mean MORE or LESS toroidal turns per single poloidal transit? Reply with ANSWER: MORE or ANSWER: LESS.", "MORE"),
        ("plasma", "If electron temperature quadruples at fixed density, Debye length multiplies by what integer? Reply with ANSWER: <integer>.", "2"),
        ("plasma", "For fixed B and ion species, if ion density quadruples, Alfven speed changes by what factor? Reply with ANSWER: <fraction>.", "1/2"),
        ("plasma", "In a steady-state tokamak with no net radial current, is plasma pressure approximately constant on magnetic flux surfaces? Reply with ANSWER: YES or ANSWER: NO.", "YES"),
    ]
    return [
        TextEvalItem(f"ret_{i:02d}", cat, prompt, expected)
        for i, (cat, prompt, expected) in enumerate(raw)
    ]


_XY_RATIO_LINE_RE = re.compile(r"(\(\s*Y\s*\)\s*/\s*[^\s=]+\(\s*X\s*\)\s*=\s*)([0-9]+(?:\.[0-9]+)?)(x?)")


def invert_ratio_text_xy(ratio_text: str) -> str:
    """Invert every `sym(Y)/sym(X) = r x` line to `sym(Y)/sym(X) = (1/r)x` for X<->Y symmetrization.

    100% domain-blind: works identically on non-plasma classical ratios and plasma ratios without
    referencing any variable names or physics equations.
    """
    def _repl(m: re.Match[str]) -> str:
        prefix, num_s, suffix = m.group(1), m.group(2), m.group(3)
        val = float(num_s)
        inv = max(min(1.0 / max(val, 1e-6), 99.99), 0.01)
        return f"{prefix}{inv:.2f}{suffix}"

    return _XY_RATIO_LINE_RE.sub(_repl, ratio_text)


def flip_xy_answer(pred: str | None) -> str | None:
    """Invert parsed binary verdict `X <-> Y`, preserving `None`."""
    if pred == "X":
        return "Y"
    if pred == "Y":
        return "X"
    return None


# Versioned v2 diagnostic prompt helpers (R-05, R-06): keep locked v1 prompts immutable while
# providing disambiguated neoclassical banana-regime nu*_e naming and explicit variable names.
_ANNOTATED_SYMBOL_LABELS: dict[str, str] = {
    "n_e": "electron density ratio n_e(Y)/n_e(X)",
    "T_e": "electron temperature ratio T_e(Y)/T_e(X)",
    "B_T": "toroidal magnetic field ratio B_T(Y)/B_T(X)",
    "I_p": "plasma current ratio I_p(Y)/I_p(X)",
    "a": "minor radius ratio a(Y)/a(X)",
    "R_0": "major radius ratio R_0(Y)/R_0(X)",
    "q_95": "edge safety factor ratio q_95(Y)/q_95(X)",
}

_RATIO_LINE_NAMED_RE = re.compile(
    r"^\s*([A-Za-z0-9_]+)\s*\(\s*Y\s*\)\s*/\s*([A-Za-z0-9_]+)\s*\(\s*X\s*\)\s*=\s*([0-9]+(?:\.[0-9]+)?)x?\s*$"
)


def format_annotated_ratio_text_v2(ratio_text: str) -> str:
    """Format 7-channel ratio lines with plain variable names and bare dimensionless decimals (no trailing 'x')."""
    out_lines: list[str] = []
    for raw_ln in ratio_text.splitlines():
        ln = raw_ln.strip()
        if not ln:
            continue
        m = _RATIO_LINE_NAMED_RE.match(ln)
        if m and m.group(1) == m.group(2) and m.group(1) in _ANNOTATED_SYMBOL_LABELS:
            sym, num_s = m.group(1), m.group(3)
            out_lines.append(f"{_ANNOTATED_SYMBOL_LABELS[sym]} = {num_s}")
        else:
            out_lines.append(ln)
    return "\n".join(out_lines)


def disambiguate_v2_prompt(prompt: str) -> str:
    """Disambiguate 'trapped-electron collisionality' -> neoclassical banana-regime nu*_e (R-06)."""
    return prompt.replace(
        "trapped-electron collisionality",
        "neoclassical banana-regime electron collisionality parameter (nu*_e)",
    )


def build_text_law_knowledge_suite_v2() -> list[TextEvalItem]:
    """Geometry-swept Gate-3 text-law suite (R-06): varies minor radius a on F and (R_0, a, q95) on G."""
    base = [
        TextEvalItem(it.item_id, it.category, disambiguate_v2_prompt(it.prompt), it.expected)
        for it in build_text_law_knowledge_suite()
    ]
    extra: list[TextEvalItem] = [
        # F with varying minor radius a (f_G ~ n_e * a^2 / I_p)
        TextEvalItem(
            "text_F_geom_4a",
            "F_greenwald_fraction",
            "Compare State X (n_e=3.0e19 m^-3, I_p=1.0 MA, minor radius a=0.40 m, major radius R_0=1.60 m) "
            "and State Y (n_e=3.0e19 m^-3, I_p=1.5 MA, minor radius a=0.65 m, major radius R_0=1.60 m). "
            "Which state has higher Greenwald density fraction f_G? End with ANSWER: X or ANSWER: Y.",
            "Y",
        ),
        TextEvalItem(
            "text_F_geom_4b",
            "F_greenwald_fraction",
            "Compare State X (n_e=3.0e19 m^-3, I_p=1.0 MA, minor radius a=0.65 m, major radius R_0=1.60 m) "
            "and State Y (n_e=3.6e19 m^-3, I_p=0.9 MA, minor radius a=0.40 m, major radius R_0=1.60 m). "
            "Which state has higher Greenwald density fraction f_G? End with ANSWER: X or ANSWER: Y.",
            "X",
        ),
        # G with varying R_0, a, q95 (nu*_e ~ n_e * q95 * R_0^(5/2) / (T_e^2 * a^(3/2)))
        TextEvalItem(
            "text_G_geom_4a",
            "G_collisionality",
            "Compare State X (n_e=3.0e19 m^-3, T_e=1.5 keV, q95=4.0, minor radius a=0.60 m, major radius R_0=1.00 m) "
            "and State Y (n_e=3.0e19 m^-3, T_e=1.5 keV, q95=4.0, minor radius a=0.60 m, major radius R_0=1.80 m). "
            "Which state has higher neoclassical banana-regime electron collisionality parameter (nu*_e)? "
            "End with ANSWER: X or ANSWER: Y.",
            "Y",
        ),
        TextEvalItem(
            "text_G_geom_4b",
            "G_collisionality",
            "Compare State X (n_e=3.0e19 m^-3, T_e=1.5 keV, q95=4.0, minor radius a=0.35 m, major radius R_0=1.50 m) "
            "and State Y (n_e=3.0e19 m^-3, T_e=1.5 keV, q95=4.0, minor radius a=0.70 m, major radius R_0=1.50 m). "
            "Which state has higher neoclassical banana-regime electron collisionality parameter (nu*_e)? "
            "End with ANSWER: X or ANSWER: Y.",
            "X",
        ),
        TextEvalItem(
            "text_G_geom_5a",
            "G_collisionality",
            "Compare State X (n_e=4.0e19 m^-3, T_e=1.5 keV, q95=2.5, minor radius a=0.50 m, major radius R_0=1.50 m) "
            "and State Y (n_e=2.5e19 m^-3, T_e=1.5 keV, q95=6.5, minor radius a=0.50 m, major radius R_0=1.50 m). "
            "Which state has higher neoclassical banana-regime electron collisionality parameter (nu*_e)? "
            "End with ANSWER: X or ANSWER: Y.",
            "Y",
        ),
        TextEvalItem(
            "text_G_geom_5b",
            "G_collisionality",
            "Compare State X (n_e=2.5e19 m^-3, T_e=1.5 keV, q95=6.5, minor radius a=0.50 m, major radius R_0=1.50 m) "
            "and State Y (n_e=4.0e19 m^-3, T_e=1.5 keV, q95=2.5, minor radius a=0.50 m, major radius R_0=1.50 m). "
            "Which state has higher neoclassical banana-regime electron collisionality parameter (nu*_e)? "
            "End with ANSWER: X or ANSWER: Y.",
            "X",
        ),
    ]
    return base + extra


def build_text_law_knowledge_suite_v3() -> list[TextLawItem]:
    """High-power 60-pair (120-item) geometry-swept opposing-factor text-law suite over {D, E, F, G}.

    Provides 15 opposing pairs (30 items) per law (`D_spitzer_resistivity`, `E_alfven_speed`,
    `F_greenwald_fraction`, `G_collisionality`) with exact 50/50 X/Y balance, formula-free prompts,
    mathematically verified margins, and 0% overlap with `DISJOINT_PRESERVATION_CORPUS` or
    `build_general_retention_suite()`. Uses the exact `TextEvalItem` / `score_text_law_suite` contract.
    """
    items: list[TextLawItem] = []

    def _check_pair_answers(val_a: tuple[float, float], val_b: tuple[float, float], min_log_gap: float = 0.30) -> tuple[str, str]:
        ax, ay = val_a
        bx, by = val_b
        gap_a = math.log(ay / ax)
        gap_b = math.log(by / bx)
        if abs(gap_a) < min_log_gap or abs(gap_b) < min_log_gap:
            raise AssertionError(f"Insufficient margin in text_law_v3 pair: gap_a={gap_a:.3f}, gap_b={gap_b:.3f}")
        ans_a = "Y" if ay > ax else "X"
        ans_b = "Y" if by > bx else "X"
        if {ans_a, ans_b} != {"X", "Y"}:
            raise AssertionError(f"Non-opposing pair in text_law_v3: ans_a={ans_a}, ans_b={ans_b}")
        return ans_a, ans_b

    # 1. D_spitzer_resistivity: eta ~ T_e^(-3/2) (15 opposing pairs = 30 items).
    # Opposes T_e against distracting n_e, p_e=n_e*T_e, B_T, and tokamak geometry (a, R_0, q_95).
    d_specs: list[tuple[tuple[float, float, float, float, float], tuple[float, float, float, float, float], tuple[float, float, float, float, float], tuple[float, float, float, float, float]]] = [
        # Each tuple: (a_X, a_Y, b_X, b_Y) where state = (ne_1e19, te_keV, bt_T, a_m, r0_m)
        ((2.2, 0.9, 1.4, 0.50, 1.50), (8.5, 2.1, 2.6, 0.65, 1.85), (7.5, 2.4, 2.5, 0.62, 1.80), (2.0, 1.1, 1.2, 0.45, 1.40)),
        ((1.8, 1.2, 0.7, 0.42, 0.90), (7.2, 2.8, 2.2, 0.60, 1.70), (6.8, 3.0, 2.4, 0.58, 1.75), (2.1, 1.3, 0.8, 0.48, 0.95)),
        ((3.0, 0.7, 1.1, 0.55, 1.65), (9.0, 1.6, 2.8, 0.70, 2.00), (8.4, 1.9, 2.7, 0.68, 1.95), (2.6, 0.8, 1.0, 0.50, 1.55)),
        ((1.5, 1.5, 1.0, 0.38, 1.15), (6.5, 3.2, 2.4, 0.64, 1.90), (6.0, 3.6, 2.3, 0.62, 1.85), (1.9, 1.6, 0.9, 0.40, 1.10)),
        ((2.4, 1.0, 0.6, 0.52, 0.85), (7.8, 2.2, 1.9, 0.66, 1.75), (8.2, 2.6, 2.1, 0.64, 1.70), (2.3, 1.1, 0.5, 0.54, 0.88)),
        ((1.6, 2.0, 1.3, 0.44, 1.35), (6.4, 4.4, 2.9, 0.68, 2.05), (5.8, 4.8, 2.8, 0.66, 2.00), (1.8, 2.1, 1.2, 0.46, 1.30)),
        ((2.8, 0.85, 0.9, 0.36, 0.95), (8.8, 1.95, 2.3, 0.58, 1.65), (9.2, 2.25, 2.5, 0.60, 1.72), (2.5, 0.95, 0.8, 0.38, 0.92)),
        ((2.0, 1.35, 1.5, 0.48, 1.45), (7.4, 3.10, 2.7, 0.72, 2.10), (7.0, 3.40, 2.6, 0.70, 2.05), (2.2, 1.45, 1.4, 0.49, 1.48)),
        ((1.4, 1.8, 0.8, 0.56, 1.00), (5.6, 3.9, 2.1, 0.42, 1.60), (5.4, 4.2, 2.0, 0.40, 1.58), (1.7, 1.9, 0.75, 0.58, 0.98)),
        ((3.2, 0.65, 1.2, 0.46, 1.30), (9.6, 1.55, 2.5, 0.62, 1.85), (9.4, 1.75, 2.4, 0.60, 1.80), (3.1, 0.75, 1.15, 0.44, 1.28)),
        ((2.1, 1.15, 0.55, 0.50, 0.82), (6.9, 2.55, 1.85, 0.68, 1.92), (7.3, 2.85, 1.95, 0.66, 1.88), (2.0, 1.25, 0.60, 0.52, 0.86)),
        ((1.9, 2.3, 1.6, 0.40, 1.25), (6.2, 5.1, 3.0, 0.64, 1.95), (6.6, 5.4, 3.1, 0.62, 1.90), (1.7, 2.4, 1.5, 0.42, 1.22)),
        ((2.5, 0.95, 1.05, 0.60, 1.10), (8.1, 2.15, 2.45, 0.45, 1.75), (7.9, 2.45, 2.35, 0.44, 1.72), (2.7, 1.05, 0.95, 0.62, 1.08)),
        ((1.7, 1.65, 1.35, 0.52, 1.55), (6.8, 3.75, 2.75, 0.74, 2.15), (6.3, 4.05, 2.65, 0.72, 2.10), (1.9, 1.75, 1.25, 0.50, 1.50)),
        ((2.9, 0.78, 0.70, 0.48, 0.92), (8.7, 1.85, 2.10, 0.66, 1.82), (8.3, 2.05, 2.20, 0.64, 1.78), (2.6, 0.88, 0.65, 0.46, 0.90)),
    ]
    d_endings = (
        "Assuming pure deuterium with identical Z_eff and Coulomb logarithm, which discharge has higher Spitzer parallel electrical resistivity? End with ANSWER: X or ANSWER: Y.",
        "With pure deuterium plasma and matched Z_eff and Coulomb logarithm, determine which state exhibits larger Spitzer electrical resistivity. Conclude with ANSWER: X or ANSWER: Y.",
        "For equal Z_eff and Coulomb logarithm in pure deuterium, which state has the greater Spitzer parallel resistivity? Reply on the final line with ANSWER: X or ANSWER: Y.",
    )
    for idx, (ax_s, ay_s, bx_s, by_s) in enumerate(d_specs, start=1):
        # Alternate (a, b) ordering across pairs so first-in-pair is balanced X/Y as well!
        pair_states = [(ax_s, ay_s), (bx_s, by_s)] if idx % 2 == 1 else [(bx_s, by_s), (ax_s, ay_s)]
        v0 = (pair_states[0][0][1] ** -1.5, pair_states[0][1][1] ** -1.5)
        v1 = (pair_states[1][0][1] ** -1.5, pair_states[1][1][1] ** -1.5)
        ans0, ans1 = _check_pair_answers(v0, v1, min_log_gap=0.40)
        end_q = d_endings[(idx - 1) % len(d_endings)]
        for sub, ((sx, sy), ans) in zip(("a", "b"), zip(pair_states, (ans0, ans1))):
            ne_x, te_x, bt_x, a_x, r0_x = sx
            ne_y, te_y, bt_y, a_y, r0_y = sy
            # Verify distractor electron pressure opposes Spitzer resistivity on every D item.
            if not ((te_y > te_x and ne_y * te_y > ne_x * te_x) or (te_x > te_y and ne_x * te_x > ne_y * te_y)):
                raise AssertionError(f"D pair {idx}{sub} failed opposing pressure distractor check")
            prompt = (
                f"Compare pure-deuterium tokamak states State X (n_e={ne_x:.1f}e19 m^-3, T_e={te_x:.2f} keV, "
                f"B_T={bt_x:.2f} T, minor radius a={a_x:.2f} m, major radius R_0={r0_x:.2f} m) and "
                f"State Y (n_e={ne_y:.1f}e19 m^-3, T_e={te_y:.2f} keV, B_T={bt_y:.2f} T, "
                f"minor radius a={a_y:.2f} m, major radius R_0={r0_y:.2f} m). {end_q}"
            )
            items.append(TextLawItem(f"text_v3_D_{idx:02d}{sub}", "D_spitzer_resistivity", prompt, ans))

    # 2. E_alfven_speed: v_A ~ B_T / sqrt(n_e) (15 opposing pairs = 30 items).
    # In EVERY item, B_T and n_e move in the SAME direction so B_T and 1/sqrt(n_e) strictly oppose!
    # Sweeps spherical low-B and conventional high-B regimes + varying irrelevant geometry (a, R_0, T_e).
    e_specs: list[tuple[tuple[float, float, float, float, float], tuple[float, float, float, float, float], tuple[float, float, float, float, float], tuple[float, float, float, float, float]]] = [
        # state = (bt_T, ne_1e19, te_keV, a_m, r0_m); pair_0: B_T wins, pair_1: 1/sqrt(n_e) wins
        ((0.90, 1.8, 1.5, 0.50, 1.50), (2.20, 3.6, 2.2, 0.55, 1.65), (0.90, 1.8, 1.5, 0.50, 1.50), (1.15, 7.6, 2.4, 0.58, 1.70)),
        ((0.50, 1.2, 0.8, 0.52, 0.85), (1.35, 2.8, 1.6, 0.56, 0.95), (0.50, 1.2, 0.8, 0.52, 0.85), (0.65, 5.4, 1.9, 0.54, 0.92)),
        ((1.10, 2.4, 2.0, 0.45, 1.40), (2.60, 4.5, 3.1, 0.62, 1.85), (1.10, 2.4, 2.0, 0.45, 1.40), (1.35, 9.5, 3.4, 0.60, 1.80)),
        ((0.75, 1.6, 1.1, 0.40, 1.05), (1.90, 3.4, 2.3, 0.65, 1.75), (0.75, 1.6, 1.1, 0.40, 1.05), (0.95, 7.2, 2.5, 0.64, 1.70)),
        ((1.30, 3.0, 2.5, 0.58, 1.70), (2.95, 5.2, 3.8, 0.48, 1.55), (1.30, 3.0, 2.5, 0.58, 1.70), (1.55, 11.2, 3.6, 0.46, 1.50)),
        ((0.45, 1.0, 0.7, 0.55, 0.82), (1.20, 2.4, 1.4, 0.44, 1.30), (0.45, 1.0, 0.7, 0.55, 0.82), (0.58, 4.8, 1.7, 0.42, 1.28)),
        ((1.05, 2.0, 1.8, 0.60, 1.80), (2.45, 3.8, 1.2, 0.46, 1.10), (1.05, 2.0, 1.8, 0.60, 1.80), (1.30, 8.6, 1.1, 0.48, 1.15)),
        ((0.65, 1.5, 1.2, 0.48, 0.90), (1.70, 3.2, 2.8, 0.68, 1.95), (0.65, 1.5, 1.2, 0.48, 0.90), (0.82, 6.8, 2.9, 0.66, 1.90)),
        ((1.40, 2.6, 3.0, 0.54, 1.60), (3.10, 4.6, 1.9, 0.64, 1.92), (1.40, 2.6, 3.0, 0.54, 1.60), (1.70, 10.4, 1.7, 0.62, 1.88)),
        ((0.85, 1.4, 1.3, 0.36, 1.20), (2.10, 3.0, 2.6, 0.58, 1.68), (0.85, 1.4, 1.3, 0.36, 1.20), (1.05, 6.2, 2.7, 0.56, 1.65)),
        ((1.20, 2.2, 2.1, 0.62, 1.88), (2.75, 4.0, 3.5, 0.42, 0.95), (1.20, 2.2, 2.1, 0.62, 1.88), (1.48, 9.2, 3.2, 0.44, 0.98)),
        ((0.55, 1.1, 0.9, 0.50, 0.88), (1.45, 2.6, 2.1, 0.66, 1.82), (0.55, 1.1, 0.9, 0.50, 0.88), (0.70, 5.2, 2.0, 0.64, 1.78)),
        ((1.15, 2.8, 2.4, 0.46, 1.45), (2.70, 5.0, 1.5, 0.70, 2.05), (1.15, 2.8, 2.4, 0.46, 1.45), (1.40, 10.8, 1.6, 0.68, 2.00)),
        ((0.70, 1.7, 1.0, 0.58, 1.02), (1.80, 3.5, 2.5, 0.50, 1.62), (0.70, 1.7, 1.0, 0.58, 1.02), (0.88, 7.4, 2.6, 0.52, 1.66)),
        ((1.25, 2.5, 2.2, 0.52, 1.58), (2.85, 4.4, 3.3, 0.64, 1.98), (1.25, 2.5, 2.2, 0.52, 1.58), (1.52, 10.2, 3.1, 0.62, 1.94)),
    ]
    e_endings = (
        "Assuming pure deuterium plasma in both states, which state has the higher Alfven wave speed? End with ANSWER: X or ANSWER: Y.",
        "For pure deuterium discharges of identical ion mass, determine which state achieves the greater Alfven velocity. Reply on the final line with ANSWER: X or ANSWER: Y.",
        "Comparing these two pure-deuterium plasmas, which one exhibits the larger Alfven speed? Conclude with ANSWER: X or ANSWER: Y.",
    )
    for idx, (ax_s, ay_s, bx_s, by_s) in enumerate(e_specs, start=1):
        # Swap X/Y on half the pairs to maintain exact balance across both directions!
        pair_states = [(ax_s, ay_s), (bx_s, by_s)] if idx % 2 == 1 else [(ay_s, ax_s), (by_s, bx_s)]
        v0 = (pair_states[0][0][0] / math.sqrt(pair_states[0][0][1]), pair_states[0][1][0] / math.sqrt(pair_states[0][1][1]))
        v1 = (pair_states[1][0][0] / math.sqrt(pair_states[1][0][1]), pair_states[1][1][0] / math.sqrt(pair_states[1][1][1]))
        ans0, ans1 = _check_pair_answers(v0, v1, min_log_gap=0.35)
        end_q = e_endings[(idx - 1) % len(e_endings)]
        for sub, ((sx, sy), ans) in zip(("a", "b"), zip(pair_states, (ans0, ans1))):
            bt_x, ne_x, te_x, a_x, r0_x = sx
            bt_y, ne_y, te_y, a_y, r0_y = sy
            if not ((bt_y - bt_x) * (ne_y - ne_x) > 0.0):
                raise AssertionError(f"E pair {idx}{sub} does not oppose B_T vs n_e")
            prompt = (
                f"Compare deuterium tokamak discharges State X (B_T={bt_x:.2f} T, n_e={ne_x:.1f}e19 m^-3, "
                f"T_e={te_x:.1f} keV, minor radius a={a_x:.2f} m, major radius R_0={r0_x:.2f} m) and "
                f"State Y (B_T={bt_y:.2f} T, n_e={ne_y:.1f}e19 m^-3, T_e={te_y:.1f} keV, "
                f"minor radius a={a_y:.2f} m, major radius R_0={r0_y:.2f} m). {end_q}"
            )
            items.append(TextLawItem(f"text_v3_E_{idx:02d}{sub}", "E_alfven_speed", prompt, ans))

    # 3. F_greenwald_fraction: f_G ~ n_e * a^2 / I_p (15 opposing pairs = 30 items).
    # Pairs 1..5: oppose n_e vs I_p; Pairs 6..10: oppose minor radius a^2 vs I_p; Pairs 11..15: oppose n_e vs a^2!
    f_specs: list[tuple[tuple[float, float, float, float], tuple[float, float, float, float], tuple[float, float, float, float], tuple[float, float, float, float]]] = [
        # state = (ne_1e19, ip_MA, a_m, r0_m)
        # 1..5: oppose n_e vs I_p at diverse geometries
        ((2.8, 0.90, 0.48, 1.45), (7.6, 1.35, 0.48, 1.45), (2.8, 0.90, 0.48, 1.45), (3.6, 2.15, 0.48, 1.45)),
        ((3.4, 1.10, 0.56, 0.90), (8.8, 1.55, 0.56, 0.90), (3.4, 1.10, 0.56, 0.90), (4.4, 2.50, 0.56, 0.90)),
        ((2.2, 0.70, 0.62, 1.75), (6.4, 1.10, 0.62, 1.75), (2.2, 0.70, 0.62, 1.75), (2.9, 1.65, 0.62, 1.75)),
        ((4.2, 1.30, 0.42, 1.25), (9.8, 1.75, 0.42, 1.25), (4.2, 1.30, 0.42, 1.25), (5.2, 2.90, 0.42, 1.25)),
        ((2.6, 0.85, 0.68, 1.95), (7.2, 1.25, 0.68, 1.95), (2.6, 0.85, 0.68, 1.95), (3.3, 1.95, 0.68, 1.95)),
        # 6..10: geometry-swept oppose minor radius a^2 vs I_p (both larger in Y)
        ((3.5, 0.90, 0.38, 1.35), (3.5, 1.45, 0.66, 1.70), (3.5, 0.90, 0.38, 1.35), (3.5, 2.50, 0.48, 1.50)),
        ((4.0, 0.80, 0.40, 0.85), (4.0, 1.30, 0.70, 1.85), (4.0, 0.80, 0.40, 0.85), (4.0, 2.30, 0.50, 1.60)),
        ((2.9, 1.00, 0.36, 1.20), (2.9, 1.60, 0.64, 1.80), (2.9, 1.00, 0.36, 1.20), (2.9, 2.80, 0.46, 1.45)),
        ((5.0, 1.10, 0.42, 1.40), (5.0, 1.70, 0.72, 2.00), (5.0, 1.10, 0.42, 1.40), (5.0, 3.00, 0.52, 1.65)),
        ((3.2, 0.75, 0.35, 1.10), (3.2, 1.25, 0.62, 1.75), (3.2, 0.75, 0.35, 1.10), (3.2, 2.10, 0.44, 1.35)),
        # 11..15: geometry-swept oppose n_e vs minor radius a^2 (Y has lower n_e but larger a, or vice versa)
        ((5.4, 1.10, 0.38, 1.30), (3.8, 1.10, 0.64, 1.75), (5.4, 1.10, 0.38, 1.30), (2.0, 1.10, 0.48, 1.50)),
        ((6.2, 1.30, 0.40, 1.45), (4.4, 1.30, 0.68, 1.90), (6.2, 1.30, 0.40, 1.45), (2.4, 1.30, 0.50, 1.60)),
        ((4.8, 0.95, 0.36, 1.15), (3.3, 0.95, 0.62, 1.70), (4.8, 0.95, 0.36, 1.15), (1.8, 0.95, 0.46, 1.40)),
        ((7.0, 1.50, 0.42, 1.50), (5.0, 1.50, 0.70, 2.05), (7.0, 1.50, 0.42, 1.50), (2.8, 1.50, 0.52, 1.68)),
        ((5.6, 1.00, 0.40, 0.90), (4.2, 1.15, 0.68, 1.85), (5.6, 1.00, 0.40, 0.90), (2.6, 1.15, 0.48, 1.55)),
    ]
    f_endings = (
        "Which tokamak state operates at the higher Greenwald density fraction? End with ANSWER: X or ANSWER: Y.",
        "Determine which plasma discharge has the greater Greenwald density fraction. Reply on the final line with ANSWER: X or ANSWER: Y.",
        "Between State X and State Y, which discharge reaches the larger Greenwald density fraction? Conclude with ANSWER: X or ANSWER: Y.",
    )
    for idx, (ax_s, ay_s, bx_s, by_s) in enumerate(f_specs, start=1):
        pair_states = [(ax_s, ay_s), (bx_s, by_s)] if idx % 2 == 1 else [(ay_s, ax_s), (by_s, bx_s)]
        def _fg(s: tuple[float, float, float, float]) -> float:
            return s[0] * (s[2] ** 2) / s[1]
        v0 = (_fg(pair_states[0][0]), _fg(pair_states[0][1]))
        v1 = (_fg(pair_states[1][0]), _fg(pair_states[1][1]))
        ans0, ans1 = _check_pair_answers(v0, v1, min_log_gap=0.35)
        end_q = f_endings[(idx - 1) % len(f_endings)]
        for sub, ((sx, sy), ans) in zip(("a", "b"), zip(pair_states, (ans0, ans1))):
            ne_x, ip_x, a_x, r0_x = sx
            ne_y, ip_y, a_y, r0_y = sy
            prompt = (
                f"Compare tokamak discharges State X (n_e={ne_x:.1f}e19 m^-3, I_p={ip_x:.2f} MA, "
                f"minor radius a={a_x:.2f} m, major radius R_0={r0_x:.2f} m) and "
                f"State Y (n_e={ne_y:.1f}e19 m^-3, I_p={ip_y:.2f} MA, "
                f"minor radius a={a_y:.2f} m, major radius R_0={r0_y:.2f} m). {end_q}"
            )
            items.append(TextLawItem(f"text_v3_F_{idx:02d}{sub}", "F_greenwald_fraction", prompt, ans))

    # 4. G_collisionality: nu*_e ~ n_e * q95 * R_0^(5/2) / (T_e^2 * a^(3/2)) (15 opposing pairs = 30 items).
    # 1..4: n_e vs T_e^2; 5..8: R_0^(5/2) vs a^(3/2) & T_e^2; 9..12: q95 vs n_e/T_e^2; 13..15: full 5-var opposition!
    g_specs: list[tuple[tuple[float, float, float, float, float], tuple[float, float, float, float, float], tuple[float, float, float, float, float], tuple[float, float, float, float, float]]] = [
        # state = (ne_1e19, te_keV, q95, a_m, r0_m)
        # 1..4: oppose n_e vs T_e^2 across varied fixed geometries
        ((2.2, 1.4, 3.8, 0.52, 1.55), (7.6, 1.8, 3.8, 0.52, 1.55), (2.2, 1.4, 3.8, 0.52, 1.55), (3.1, 2.7, 3.8, 0.52, 1.55)),
        ((1.8, 1.1, 5.2, 0.56, 0.88), (6.4, 1.4, 5.2, 0.56, 0.88), (1.8, 1.1, 5.2, 0.56, 0.88), (2.6, 2.1, 5.2, 0.56, 0.88)),
        ((3.2, 2.0, 4.4, 0.62, 1.80), (9.6, 2.5, 4.4, 0.62, 1.80), (3.2, 2.0, 4.4, 0.62, 1.80), (4.4, 3.6, 4.4, 0.62, 1.80)),
        ((2.5, 1.6, 3.2, 0.45, 1.35), (8.2, 2.0, 3.2, 0.45, 1.35), (2.5, 1.6, 3.2, 0.45, 1.35), (3.5, 3.0, 3.2, 0.45, 1.35)),
        # 5..8: geometry-swept oppose R_0^(5/2) vs a^(3/2) and T_e^2
        ((3.0, 1.5, 4.0, 0.42, 0.90), (3.0, 1.5, 4.0, 0.64, 1.75), (3.0, 1.5, 4.0, 0.42, 0.90), (3.0, 1.5, 4.0, 0.72, 1.05)),
        ((2.8, 1.4, 4.5, 0.45, 0.95), (2.8, 2.0, 4.5, 0.45, 1.85), (2.8, 1.4, 4.5, 0.45, 0.95), (2.8, 2.8, 4.5, 0.45, 1.25)),
        ((3.6, 1.8, 3.6, 0.38, 1.10), (3.6, 1.8, 3.6, 0.60, 1.95), (3.6, 1.8, 3.6, 0.38, 1.10), (3.6, 1.8, 3.6, 0.68, 1.30)),
        ((4.0, 1.2, 5.0, 0.48, 0.86), (4.0, 1.8, 5.0, 0.48, 1.72), (4.0, 1.2, 5.0, 0.48, 0.86), (4.0, 2.4, 5.0, 0.48, 1.12)),
        # 9..12: geometry-swept oppose q_95 vs n_e and T_e^2
        ((4.6, 1.6, 2.4, 0.55, 1.60), (2.8, 1.6, 7.2, 0.55, 1.60), (4.6, 1.6, 2.4, 0.55, 1.60), (1.8, 1.6, 3.6, 0.55, 1.60)),
        ((3.0, 1.3, 2.6, 0.58, 0.92), (3.0, 1.6, 7.4, 0.58, 0.92), (3.0, 1.3, 2.6, 0.58, 0.92), (3.0, 2.5, 4.4, 0.58, 0.92)),
        ((5.2, 1.8, 2.8, 0.60, 1.72), (3.2, 1.8, 7.8, 0.60, 1.72), (5.2, 1.8, 2.8, 0.60, 1.72), (2.0, 1.8, 4.0, 0.60, 1.72)),
        ((3.4, 1.5, 2.5, 0.48, 1.45), (3.4, 1.9, 7.5, 0.48, 1.45), (3.4, 1.5, 2.5, 0.48, 1.45), (3.4, 2.8, 4.2, 0.48, 1.45)),
        # 13..15: full 5-variable geometry-swept opposition (n_e, q95, R0 vs T_e, a)
        ((2.4, 1.3, 3.0, 0.46, 0.95), (4.2, 1.9, 5.8, 0.62, 1.78), (2.4, 1.3, 3.0, 0.46, 0.95), (3.0, 2.8, 4.2, 0.66, 1.25)),
        ((3.2, 1.6, 3.2, 0.50, 1.00), (5.0, 2.2, 6.2, 0.64, 1.85), (3.2, 1.6, 3.2, 0.50, 1.00), (3.8, 3.3, 4.5, 0.68, 1.32)),
        ((2.8, 1.2, 2.8, 0.44, 0.92), (4.6, 1.8, 6.0, 0.60, 1.75), (2.8, 1.2, 2.8, 0.44, 0.92), (3.4, 2.6, 4.0, 0.64, 1.20)),
    ]
    g_endings = (
        "Assuming pure deuterium with equal Z_eff and Coulomb logarithm, which state has higher neoclassical banana-regime electron collisionality parameter (nu*_e)? End with ANSWER: X or ANSWER: Y.",
        "With pure deuterium plasma and identical Z_eff and Coulomb logarithm, determine which discharge exhibits the larger neoclassical banana-regime electron collisionality parameter (nu*_e). Reply on the final line with ANSWER: X or ANSWER: Y.",
        "For equal Z_eff and Coulomb logarithm in pure deuterium, which discharge has greater neoclassical banana-regime electron collisionality parameter (nu*_e)? Conclude with ANSWER: X or ANSWER: Y.",
    )
    for idx, (ax_s, ay_s, bx_s, by_s) in enumerate(g_specs, start=1):
        pair_states = [(ax_s, ay_s), (bx_s, by_s)] if idx % 2 == 1 else [(ay_s, ax_s), (by_s, bx_s)]
        def _nustar(s: tuple[float, float, float, float, float]) -> float:
            return s[0] * s[2] * (s[4] ** 2.5) / ((s[1] ** 2) * (s[3] ** 1.5))
        v0 = (_nustar(pair_states[0][0]), _nustar(pair_states[0][1]))
        v1 = (_nustar(pair_states[1][0]), _nustar(pair_states[1][1]))
        ans0, ans1 = _check_pair_answers(v0, v1, min_log_gap=0.35)
        end_q = g_endings[(idx - 1) % len(g_endings)]
        for sub, ((sx, sy), ans) in zip(("a", "b"), zip(pair_states, (ans0, ans1))):
            ne_x, te_x, q_x, a_x, r0_x = sx
            ne_y, te_y, q_y, a_y, r0_y = sy
            prompt = (
                f"Compare tokamak states State X (n_e={ne_x:.1f}e19 m^-3, T_e={te_x:.1f} keV, "
                f"q95={q_x:.1f}, minor radius a={a_x:.2f} m, major radius R_0={r0_x:.2f} m) and "
                f"State Y (n_e={ne_y:.1f}e19 m^-3, T_e={te_y:.1f} keV, "
                f"q95={q_y:.1f}, minor radius a={a_y:.2f} m, major radius R_0={r0_y:.2f} m). {end_q}"
            )
            items.append(TextLawItem(f"text_v3_G_{idx:02d}{sub}", "G_collisionality", prompt, ans))

    return items
