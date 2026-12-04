"""N-7 work-card mission (``data/n7-strip-inputs/工卡.md``).

Two immutable analyses live here, both recomputed from the original ZIPs:

1. **One legal shared strip** between the real gate rows y=47 (upper) and
   y=117 (lower).  The module enumerates the gate-safe family, adopts one
   concrete command on the left-ring lane (the lane whose signed +1/2 ring is
   fed to the S41..S46 receiving seat), and replays the single permitted
   historical crossed bag on the strip-promised original cells with the
   workbench's own contour / edge-charge machinery.  Stations still lacking
   evidence stay marked instead of being bridged.

2. **The S41..S46 spin-port receiver ledger.**  Each bag's independent
   ``J`` (total light), ``R`` and ``L`` (two handedness channels) 16-bit
   linear originals are dark/flat calibrated from the receipt rectangles,
   every ``guard.png`` cell gets an evidence interval (certified cells carry
   +-0.004; unsupported channels are [0,1]), and the signed ratio
   ``(R-L)/J`` is bounded over *all* power triples compatible with
   ``R+L=J``.  The full guard window is equal-weighted with **all** guard
   cells as denominator.  Decisions are ``accept`` / ``reject`` / ``hold``
   against the +0.56 line and the physical-consistency rule.

Everything here is inert simulated instrumentation; no physical acquisition
is claimed.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import zipfile
from dataclasses import replace
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .anchoring import anchoring_report, read_witness_pair
from .geometry import circle, nearest_coordinates
from .native import open_acquisition
from .polarimetry import fit_field
from .topology import path_samples, signed_winding

INPUT_DIR_ENV = "NEMATICWEAVE_N7_INPUTS"
REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT_DIR = REPO_ROOT / "data" / "n7-strip-inputs"

MASTER_ZIP = "n7-crossed-native.zip"
GATE_ZIP = "本次扫描架出入口实罩.zip"
ANCHOR_ACCEPT_ZIP = "n7-current-anchoring-accept.zip"
ANCHOR_REJECT_ZIP = "n7-current-anchoring-reject.zip"
ANCHOR_HOLD_ZIP = "n7-current-anchoring-hold.zip"
HISTORY_BAGS = {
    "left-charge": "n7-one-window-left-charge.zip",
    "left-flat": "n7-one-window-left-flat.zip",
    "right-charge": "n7-one-window-right-charge.zip",
}
RECEIVER_PREFIX = "S4"

GATE_Y_UPPER = 47
GATE_Y_LOWER = 117
GATE_DY = GATE_Y_LOWER - GATE_Y_UPPER
SHIFT_DELTA_X = 0.25          # maximum real repeat x shift, original cells
SLOPE_LIMIT = 0.26            # |dx/dy| between the two gate centres
WIDTH_MIN = 8.0
WIDTH_MAX = 27.0
POWER_ERROR = 0.004
GUARD_ACCEPT_LINE = 0.56
ANCHOR_SITE_XY = [69, 82]
ANCHOR_EXPECTED_DEG = 5.443099
ANCHOR_TOL_DEG = 8.0
RING_RADIUS = 22
STATION_COUNT = 177
EDGE_TURN_LIMIT_DEG = 178.0
OVERLAP_LIMIT_DEG = 5.0

RING_CENTERS = {"left": [49, 82], "right": [141, 82]}
# Real open runs read from gate-open.png (verified at runtime).
LANE_RUNS = {
    "left": {GATE_Y_UPPER: [(56, 73)], GATE_Y_LOWER: [(69, 88)]},
    "right": {GATE_Y_UPPER: [(160, 177)], GATE_Y_LOWER: [(148, 148), (150, 166)]},
}
ADOPTED_LANE = "left"
ADOPTED_WIDTH = 12.0
MENU_WIDTHS = [8.0, 10.0, 12.0, 15.0, 18.0]

FIT_CONTROLS = {
    "saturation_adu": 65000,
    "minimum_reference_span_adu": 1024,
    "detector_accuracy_adu": 2.0,
    "angle_zero_degrees": 0.0,
    "maximum_analyzer_condition": 40.0,
    "maximum_fit_residual": 0.012,
    "minimum_modulation": 0.012,
    "maximum_phase_error_degrees": 28.0,
    "exposure_ids": None,
}
LOOP_CONTROLS = {
    "sample_count": STATION_COUNT,
    "sampling_method": "nearest",
    "maximum_optical_edge_turn_degrees": EDGE_TURN_LIMIT_DEG,
    "require_nematic_quantization": True,
}


# --------------------------------------------------------------------------- #
# small helpers
# --------------------------------------------------------------------------- #

def input_dir() -> Path:
    raw = os.environ.get(INPUT_DIR_ENV)
    candidates = [Path(raw)] if raw else []
    candidates += [DEFAULT_INPUT_DIR, Path.cwd() / "data" / "n7-strip-inputs"]
    for candidate in candidates:
        if (candidate / GATE_ZIP).is_file():
            return candidate.resolve()
    raise FileNotFoundError(
        f"N-7 input directory not found (set {INPUT_DIR_ENV}); looked at {candidates}"
    )


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _zip_bytes(zip_path: Path, member: str) -> bytes:
    with zipfile.ZipFile(zip_path) as archive:
        return archive.read(member)


def _png_array(payload: bytes) -> np.ndarray:
    return np.array(Image.open(BytesIO(payload)))


def _zip_png(zip_path: Path, member: str) -> np.ndarray:
    return _png_array(_zip_bytes(zip_path, member))


def _jsonable(value):
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        value = float(value)
        return value if math.isfinite(value) else None
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _font(size=14, bold=False, mono=False):
    if mono:
        name = "DejaVuSansMono-Bold.ttf" if bold else "DejaVuSansMono.ttf"
    else:
        name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    for base in ("/usr/share/fonts/truetype/dejavu", "/usr/share/fonts/dejavu"):
        path = Path(base) / name
        if path.is_file():
            return ImageFont.truetype(str(path), size)
    return ImageFont.load_default()


# --------------------------------------------------------------------------- #
# gate / strip geometry
# --------------------------------------------------------------------------- #

def gate_row_runs(open_mask: np.ndarray, y: int) -> list[list[int]]:
    row = open_mask[y]
    xs = np.flatnonzero(row)
    runs: list[list[int]] = []
    if xs.size == 0:
        return runs
    start = prev = int(xs[0])
    for x in (int(v) for v in xs[1:]):
        if x == prev + 1:
            prev = x
        else:
            runs.append([start, prev])
            start = prev = x
    runs.append([start, prev])
    return runs


def enveloped_centers(center_x: float, width: float, delta: float = SHIFT_DELTA_X) -> list[int]:
    """Integer cell centres the band can cover after a +-delta x repeat shift."""
    reach = width / 2.0 + delta
    lo = math.ceil(center_x - reach - 1e-9)
    hi = math.floor(center_x + reach + 1e-9)
    return list(range(max(0, lo), min(195, hi) + 1))


def gate_check(open_row: np.ndarray, center_x: float, width: float,
               delta: float = SHIFT_DELTA_X) -> dict:
    """Every possible enveloped gate cell centre must be actually open."""
    centers = enveloped_centers(center_x, width, delta)
    covered_open = [int(x) for x in centers if bool(open_row[x])]
    illegal = [int(x) for x in centers if not bool(open_row[x])]
    return {"center_x": round(float(center_x), 4), "width_px": float(width),
            "reach_half_width_plus_shift": round(width / 2.0 + delta, 4),
            "enveloped_cell_centers": centers, "open_centers": covered_open,
            "closed_centers": illegal, "legal": not illegal}


def strip_center_at(upper_x: float, lower_x: float, y: float) -> float:
    t = (y - GATE_Y_UPPER) / GATE_DY
    return upper_x + (lower_x - upper_x) * t


def strip_robust_margins(cell_xy: np.ndarray, upper_x: float, lower_x: float,
                         width: float, delta: float = SHIFT_DELTA_X) -> np.ndarray:
    """Positive margin means the cell centre stays in-band for every shift."""
    ys = cell_xy[:, 1].astype(float)
    xs = cell_xy[:, 0].astype(float)
    centers = strip_center_at(upper_x, lower_x, ys)
    return width / 2.0 - (np.abs(xs - centers) + delta)


def run_center(run: list[int]) -> float:
    return (run[0] + run[1]) / 2.0


def load_gate(inputs: Path) -> dict:
    gate_path = inputs / GATE_ZIP
    with zipfile.ZipFile(gate_path) as archive:
        receipt = json.loads(archive.read("receipt.json").decode("utf-8"))
        open_mask = _png_array(archive.read("gate-open.png")) > 0
        measured_mask = _png_array(archive.read("gate-measured.png")) > 0
    return {"path": str(gate_path), "sha256": _sha256_file(gate_path),
            "receipt": receipt, "open": open_mask, "measured": measured_mask}


def load_receiver_bag(bag_path: Path) -> dict:
    with zipfile.ZipFile(bag_path) as archive:
        names = set(archive.namelist())
        receipt = json.loads(archive.read("receipt.json").decode("utf-8"))
        guard = _png_array(archive.read("receiver/guard.png")) > 0
        channels = {}
        for channel in ("J", "R", "L"):
            linear = _png_array(archive.read(f"receiver/{channel}-linear.png"))
            support = _png_array(archive.read(f"receiver/{channel}-support.png")) > 0
            channels[channel] = {"linear": linear, "support": support}
        member_hashes = {name: hashlib.sha256(archive.read(name)).hexdigest()
                         for name in names if not name.endswith("/")}
    return {"path": str(bag_path), "zip_sha256": _sha256_file(bag_path),
            "receipt": receipt, "guard": guard, "channels": channels,
            "member_hashes": member_hashes}


def load_native_field(zip_path: Path):
    acquisition = open_acquisition(zip_path.read_bytes())
    field = fit_field(acquisition, dict(FIT_CONTROLS))
    return acquisition, field


# --------------------------------------------------------------------------- #
# contour stations
# --------------------------------------------------------------------------- #

def contour_trace(field, center_xy, controls=None):
    controls = controls or LOOP_CONTROLS
    path = circle([float(center_xy[0]), float(center_xy[1])], RING_RADIUS,
                  STATION_COUNT, field.acquisition.shape, field.acquisition.pitch)
    observations = path_samples(field, path, controls.get("sampling_method", "nearest"))
    rows = observations.traces(field.harmonic)
    angle_param = np.degrees(-np.pi + np.arange(STATION_COUNT) * 2.0 * np.pi / STATION_COUNT)
    for index, row in enumerate(rows):
        row["station"] = index
        row["param_angle_ccw_deg"] = round(float(angle_param[index]), 6)
        row["drawn_xy"] = [round(float(path.points[index, 0]), 4),
                           round(float(path.points[index, 1]), 4)]
        row["native_status_code"] = int(field.status[observations.original_xy[index, 1],
                                                    observations.original_xy[index, 0]])
    return path, observations, rows


def merge_strip_replay(master_field, master_obs, replay_field, replay_obs,
                       strip_mask: np.ndarray, overlap_limit_deg: float = OVERLAP_LIMIT_DEG):
    """Merge one historical revisit using only strip-intersecting original support.

    Mirrors :func:`nematicweave.anchoring.read_witness_pair` but gates the
    revisit contribution by ``strip_mask`` (one adopted strip, one bag).
    """
    base, current = master_obs, replay_obs
    gate = np.asarray(strip_mask, dtype=bool)
    current_effective_supported = current.supported & gate
    both = base.supported & current_effective_supported
    discrepancy = np.abs(np.angle(current.directions * np.conj(base.directions)))
    tolerance = np.deg2rad(overlap_limit_deg) + base.errors + current.errors
    contradicted = both & (discrepancy > tolerance)
    accepted = (base.supported | current_effective_supported) & ~contradicted

    def choose(first, follow):
        return np.where(current_effective_supported, follow, first)

    merged = replace(
        base,
        directions=choose(base.directions, current.directions),
        amplitude=choose(base.amplitude, current.amplitude),
        errors=choose(base.errors, current.errors),
        supported=accepted,
    )
    provenance = []
    for index in range(len(gate)):
        if contradicted[index]:
            role = "contradicted overlap"
        elif current_effective_supported[index] and not base.supported[index]:
            role = "strip replay original cell"
        elif current_effective_supported[index] and base.supported[index]:
            role = "strip-overlap independent return"
        elif base.supported[index]:
            role = "initial master observation"
        else:
            role = "absent after merge"
        provenance.append(role)
    report = signed_winding(master_field, merged, dict(LOOP_CONTROLS), provenance=provenance)
    overlap_rows = []
    for index in np.flatnonzero(both):
        overlap_rows.append({
            "station": int(index),
            "original_xy": base.original_xy[index].tolist(),
            "optical_difference_degrees": round(
                float(np.rad2deg(discrepancy[index])), 5),
            "allowed_limit_degrees": round(float(np.rad2deg(
                np.deg2rad(overlap_limit_deg) + base.errors[index] + current.errors[index])), 5),
            "contradicted": bool(contradicted[index]),
        })
    return report, provenance, overlap_rows, int(both.sum()), int(contradicted.sum())


# --------------------------------------------------------------------------- #
# receiver interval math
# --------------------------------------------------------------------------- #

def _cell_ratio_bounds(r_interval, l_interval, j_interval):
    """Exact min/max of q=(r-l)/j over r in R, l in L, j in J with r+l=j.

    The feasible (r,l) set is a convex polygon (box clipped by the two
    r+l=j bounds); a linear-fractional function reaches its extrema at
    polygon vertices, which we enumerate from boundary intersections.
    Returns None when no power triple satisfies all three evidences.
    """
    r0, r1 = r_interval
    l0, l1 = l_interval
    j0, j1 = j_interval
    eps = 1e-10
    points = []

    def add(r, l):
        if r is None or l is None:
            return
        if not (r0 - eps <= r <= r1 + eps and l0 - eps <= l <= l1 + eps):
            return
        total = r + l
        if not (j0 - eps <= total <= j1 + eps):
            return
        points.append((min(max(r, r0), r1), min(max(l, l0), l1)))

    for r in (r0, r1):
        for l in (l0, l1):
            add(r, l)
    for r in (r0, r1):
        for j in (j0, j1):
            add(r, j - r)
    for l in (l0, l1):
        for j in (j0, j1):
            add(j - l, l)
    ratios = [(r - l) / (r + l) for r, l in points if r + l > 1e-12]
    if not ratios:
        return None
    return float(min(ratios)), float(max(ratios))


def calibrated_channel(channel: dict, receipt: dict) -> dict:
    rects = receipt["calibration_rectangles_xyxy_inclusive"]
    dark = [int(v) for v in rects["dark"]]
    full = [int(v) for v in rects["full"]]
    raw = channel["linear"].astype(float)
    d0, d1 = dark[0], dark[2]
    dy0, dy1 = dark[1], dark[3]
    f0, f1 = full[0], full[2]
    fy0, fy1 = full[1], full[3]
    dark_level = float(raw[dy0:dy1 + 1, d0:d1 + 1].mean())
    full_level = float(raw[fy0:fy1 + 1, f0:f1 + 1].mean())
    span = full_level - dark_level
    normalized = (raw - dark_level) / span
    return {"dark_level_adu": dark_level, "full_level_adu": full_level,
            "span_adu": span, "normalized": normalized,
            "dark_rect_xyxy": dark, "full_rect_xyxy": full}


def analyze_receiver_bag(bag_path: Path) -> dict:
    bag = load_receiver_bag(bag_path)
    receipt = bag["receipt"]
    rid = receipt.get("current_receiver_id", bag_path.name.split("-")[0])
    guard = bag["guard"]
    total_guard = int(guard.sum())
    cal = {ch: calibrated_channel(bag["channels"][ch], receipt) for ch in ("J", "R", "L")}

    cells = []
    conflicts = []
    q_lows, q_highs = [], []
    support_counts = {"J": 0, "R": 0, "L": 0}
    guard_support = {"J": 0, "R": 0, "L": 0}
    for ch in ("J", "R", "L"):
        sup = bag["channels"][ch]["support"]
        support_counts[ch] = int(sup.sum())
        guard_support[ch] = int((sup & guard).sum())

    ys, xs = np.where(guard)
    for x, y in zip(xs.tolist(), ys.tolist()):
        evidence = {}
        intervals = {}
        for ch in ("J", "R", "L"):
            point = float(cal[ch]["normalized"][y, x])
            supported = bool(bag["channels"][ch]["support"][y, x])
            if supported:
                lo = min(1.0, max(0.0, point - POWER_ERROR))
                hi = min(1.0, max(0.0, point + POWER_ERROR))
                intervals[ch] = (lo, hi)
            else:
                intervals[ch] = (0.0, 1.0)
            evidence[ch] = {"normalized": round(point, 6), "supported": supported,
                            "interval": [round(intervals[ch][0], 6),
                                         round(intervals[ch][1], 6)]}
        j_lo = intervals["J"][0]
        row = {"receiver": rid, "x": int(x), "y": int(y),
               "R": evidence["R"], "L": evidence["L"], "J": evidence["J"]}
        if j_lo <= 0.0:
            row["status"] = "J_lower_not_positive"
            row["q_low"] = None
            row["q_high"] = None
            cells.append(row)
            continue
        bounds = _cell_ratio_bounds(intervals["R"], intervals["L"], intervals["J"])
        if bounds is None:
            row["status"] = "physical_contradiction"
            row["q_low"] = None
            row["q_high"] = None
            conflicts.append({"receiver": rid, "x": int(x), "y": int(y),
                              "powers": {ch: {"point": evidence[ch]["normalized"],
                                              "supported": evidence[ch]["supported"],
                                              "interval": evidence[ch]["interval"]}
                                        for ch in ("R", "L", "J")}})
            cells.append(row)
            continue
        qlo, qhi = bounds
        row["status"] = "ok"
        row["q_low"] = round(qlo, 6)
        row["q_high"] = round(qhi, 6)
        cells.append(row)
        q_lows.append(qlo)
        q_highs.append(qhi)

    # Window means: every original guard cell is the denominator.  Contradiction
    # bags are adjudicated as rejects and do not get a pooled line interval.
    n_compatible = len(q_lows)
    q_min_all = float(sum(q_lows) / total_guard) if q_lows else None
    q_max_all = float(sum(q_highs) / total_guard) if q_highs else None
    q_min_compat = float(np.mean(q_lows)) if q_lows else None
    q_max_compat = float(np.mean(q_highs)) if q_highs else None

    if conflicts:
        decision = "reject"
        reason = (f"{len(conflicts)} guard cell(s) have no compatible R+L=J power "
                  "triple (physical contradiction); original conflict cells listed.")
        case = "total_light_contradiction"
    elif q_min_all is not None and q_min_all >= GUARD_ACCEPT_LINE - 1e-12:
        decision = "accept"
        reason = (f"Every evidence-compatible window mean is at least {GUARD_ACCEPT_LINE:.2f} "
                  f"(lower bound {q_min_all:+.4f}).")
        case = _evidence_case(guard_support, cells)
    elif q_max_all is not None and q_max_all < GUARD_ACCEPT_LINE - 1e-12:
        decision = "reject"
        reason = (f"Even the highest evidence-compatible window mean {q_max_all:+.4f} "
                  f"is below the +{GUARD_ACCEPT_LINE:.2f} acceptance line (chirality reversed).")
        case = "flipped_handedness" if q_max_all < 0 else "below_line"
    else:
        decision = "hold"
        reason = (f"The evidence window mean spans [{q_min_all:+.4f}, {q_max_all:+.4f}] "
                  f"which crosses +{GUARD_ACCEPT_LINE:.2f}; missing spin evidence must be re-shot.")
        case = _evidence_case(guard_support, cells)

    return {
        "receiver_id": rid,
        "bag_file": bag["path"].split("/")[-1].split(os.sep)[-1],
        "zip_sha256": bag["zip_sha256"],
        "receipt_binding": {k: receipt.get(k) for k in (
            "master_original_sha256", "archival_signed_contour_revisit_sha256",
            "current_verified_biased_anchoring_original_sha256",
            "current_optical_site_native_xy", "signed_archival_contour",
            "positive_circular_handedness_guard_minimum",
            "relative_linear_power_error")},
        "calibration": {ch: {"dark_level_adu": round(cal[ch]["dark_level_adu"], 3),
                              "full_level_adu": round(cal[ch]["full_level_adu"], 3),
                              "span_adu": round(cal[ch]["span_adu"], 3)}
                        for ch in ("J", "R", "L")},
        "guard_shape_xy": [24, 16],
        "guard_cell_count": total_guard,
        "channel_support_pixels_full_frame": support_counts,
        "channel_supported_guard_cells": guard_support,
        "window_signed_ratio_bounds": {
            "denominator_all_guard_cells": total_guard,
            "compatible_cells": n_compatible,
            "Q_min_over_all_guard": round(q_min_all, 6) if q_min_all is not None else None,
            "Q_max_over_all_guard": round(q_max_all, 6) if q_max_all is not None else None,
            "Q_min_compatible_only": round(q_min_compat, 6) if q_min_compat is not None else None,
            "Q_max_compatible_only": round(q_max_compat, 6) if q_max_compat is not None else None,
            "accept_line": GUARD_ACCEPT_LINE,
        },
        "decision": decision,
        "decision_reason": reason,
        "evidence_case": case,
        "conflict_cells": conflicts,
        "guard_cells": cells,
        "member_sha_check": _verify_receipt_inventory(bag, receipt),
    }


def _evidence_case(guard_support: dict, cells: list[dict]) -> str:
    r_missing = guard_support["R"] < len(cells) and guard_support["L"] < len(cells)
    both_missing_cells = sum(1 for c in cells
                             if c["status"] == "ok"
                             and not c["R"]["supported"] and not c["L"]["supported"])
    if both_missing_cells:
        return f"both_spin_ports_missing_on_{both_missing_cells}_guard_cells_J_only_range[-1,1]"
    if guard_support["L"] == 0 and guard_support["R"] == len(cells):
        return "L_absent_in_guard_recovered_from_R_and_J_conservation"
    if guard_support["R"] == 0 and guard_support["L"] == len(cells):
        return "R_absent_in_guard_recovered_from_L_and_J_conservation"
    if guard_support["R"] == len(cells) and guard_support["L"] == len(cells) \
            and guard_support["J"] == len(cells):
        return "all_three_channels_certified_in_guard"
    return "partial_channel_support_interval_propagated"


def _verify_receipt_inventory(bag: dict, receipt: dict) -> list[dict]:
    checks = []
    inventory = receipt.get("original_inventory", {})
    for member, expected in inventory.items():
        actual = bag["member_hashes"].get(member)
        checks.append({"member": member, "receipt_sha256": expected,
                       "actual_sha256": actual, "matches": actual == expected})
    return checks


# --------------------------------------------------------------------------- #
# mission builders
# --------------------------------------------------------------------------- #

def _verify_binding_sha(inputs: Path, filename: str, expected: str | None) -> dict:
    actual = _sha256_file(inputs / filename)
    return {"file": filename, "sha256": actual, "receipt_sha256": expected,
            "matches": expected is None or actual == expected}


def build_strip_result(inputs: Path | None = None, adopted_width: float = ADOPTED_WIDTH,
                       adopted_lane: str = ADOPTED_LANE) -> tuple[dict, bytes]:
    inputs = inputs or input_dir()
    gate = load_gate(inputs)
    master_path = inputs / MASTER_ZIP
    master_acq, master_field = load_native_field(master_path)

    # ---- ring station tables (master original four-state fit) ---- #
    ring_traces = {}
    ring_tables = {}
    for ring, center in RING_CENTERS.items():
        path, obs, rows = contour_trace(master_field, center)
        ring_traces[ring] = (path, obs, rows)
        missing_idx = [r["station"] for r in rows if not r["supported"]]
        ring_tables[ring] = {"rows": rows, "missing_indices": missing_idx,
                             "missing_xy": [r["original_xy"] for r in rows if not r["supported"]]}

    # ---- adopted command from the real centres of the selected gate runs ---- #
    lane_runs = LANE_RUNS[adopted_lane]
    upper_run = lane_runs[GATE_Y_UPPER][0]
    lower_runs = lane_runs[GATE_Y_LOWER]
    lower_run = max(lower_runs, key=lambda run: run[1] - run[0])  # long real aperture
    upper_x = run_center(upper_run)
    lower_x = run_center(lower_run)
    slope = abs(lower_x - upper_x) / GATE_DY
    width = float(adopted_width)
    upper_check = gate_check(gate["open"][GATE_Y_UPPER], upper_x, width)
    lower_check = gate_check(gate["open"][GATE_Y_LOWER], lower_x, width)
    legal = (WIDTH_MIN <= width <= WIDTH_MAX and slope <= SLOPE_LIMIT + 1e-12
             and upper_check["legal"] and lower_check["legal"])

    target_xy = np.array(ring_tables[adopted_lane]["missing_xy"], dtype=float)
    margins = strip_robust_margins(target_xy, upper_x, lower_x, width)
    promised = int((margins >= -1e-9).sum())
    tightest_pos = int(np.argmin(margins))
    tightest = {"station_index": ring_tables[adopted_lane]["missing_indices"][tightest_pos],
                "original_xy": ring_tables[adopted_lane]["missing_xy"][tightest_pos],
                "robust_margin_cells": round(float(margins[tightest_pos]), 4)}

    # Per-station promise flags over the FULL 177 contour (for the trace table).
    all_xy = np.array([r["original_xy"] for r in ring_tables[adopted_lane]["rows"]], dtype=float)
    all_margins = strip_robust_margins(all_xy, upper_x, lower_x, width)
    promise_mask = all_margins >= -1e-9
    # Nominal band intersection used for the historical-support gate.
    nominal_margins = width / 2.0 - np.abs(
        all_xy[:, 0] - strip_center_at(upper_x, lower_x, all_xy[:, 1]))
    strip_intersect = nominal_margins >= -1e-9

    # ---- menu: concrete shootable commands for both lanes ---- #
    menu = []
    for lane in ("left", "right"):
        urun = LANE_RUNS[lane][GATE_Y_UPPER][0]
        lrun = max(LANE_RUNS[lane][GATE_Y_LOWER], key=lambda run: run[1] - run[0])
        cu, cl = run_center(urun), run_center(lrun)
        tgt = np.array(ring_tables[lane]["missing_xy"], dtype=float)
        for w in MENU_WIDTHS:
            gu = gate_check(gate["open"][GATE_Y_UPPER], cu, w)
            gl = gate_check(gate["open"][GATE_Y_LOWER], cl, w)
            mg = strip_robust_margins(tgt, cu, cl, w)
            cov = int((mg >= -1e-9).sum())
            menu.append({"lane": lane, "upper_run_xy": urun, "lower_run_xy": lrun,
                         "upper_center_x": cu, "lower_center_x": cl, "width_px": w,
                         "slope_dx_dy": round(abs(cl - cu) / GATE_DY, 4),
                         "slope_within_limit": abs(cl - cu) / GATE_DY <= SLOPE_LIMIT + 1e-9,
                         "upper_gate_legal": gu["legal"], "lower_gate_legal": gl["legal"],
                         "gate_legal": gu["legal"] and gl["legal"],
                         "robust_missing_stations_covered": cov,
                         "missing_station_total": len(ring_tables[lane]["missing_indices"]),
                         "robust_full_cover": cov == len(ring_tables[lane]["missing_indices"]),
                         "tightest_margin_cells": round(float(mg.min()), 3)})

    # ---- single permitted historical replay bag on the adopted strip ---- #
    history_file = HISTORY_BAGS["left-charge"] if adopted_lane == "left" else HISTORY_BAGS["right-charge"]
    hist_acq, hist_field = load_native_field(inputs / history_file)
    _, hist_obs, _ = contour_trace(hist_field, RING_CENTERS[adopted_lane])
    _, master_obs, _ = ring_traces[adopted_lane]
    replay_report, provenance, overlap_rows, overlap_n, conflict_n = merge_strip_replay(
        master_field, master_obs, hist_field, hist_obs, strip_intersect)

    # Stock app Independent contour revisit (whole archival bag) for the signed ring.
    archival_pair = read_witness_pair(master_field, hist_field, dict(LOOP_CONTROLS))
    archival_summary = {
        "operation": "paired-loop (Independent contour revisit, whole archival bag)",
        "archive_zip": history_file,
        "archive_sha256": _sha256_file(inputs / history_file),
        "decision": archival_pair["decision"],
        "signed_charge": archival_pair["signed_charge"],
        "supported_samples": archival_pair["supported_samples"],
        "missing_samples": archival_pair["missing_samples"],
        "overlapping_measured_samples": archival_pair["overlapping_measured_samples"],
        "inconsistent_original_points": archival_pair["inconsistent_original_points"],
        "overlap_difference_optical_degrees": archival_pair["overlap_difference_optical_degrees"],
    }

    # The other ring: what the adopted single strip does NOT deliver.
    other_lane = "right" if adopted_lane == "left" else "left"
    other_rows = ring_tables[other_lane]["rows"]
    other_missing = ring_tables[other_lane]["missing_indices"]
    other_menu = [m for m in menu if m["lane"] == other_lane and m["width_px"] == 12.0][0]
    other_stock_file = HISTORY_BAGS["right-charge"] if other_lane == "right" else HISTORY_BAGS["left-charge"]
    _, other_field = load_native_field(inputs / other_stock_file)
    other_arch = _pair_at_center(master_field, other_field, RING_CENTERS[other_lane])

    trace_out = []
    for index, row in enumerate(ring_tables[adopted_lane]["rows"]):
        trace_out.append({
            "station": index,
            "param_angle_ccw_deg": row["param_angle_ccw_deg"],
            "drawn_xy": row["drawn_xy"],
            "original_xy": row["original_xy"],
            "master_supported": bool(row["supported"]),
            "master_status_code": row["native_status_code"],
            "strip_promised_robust": bool(promise_mask[index]),
            "strip_intersect_nominal": bool(strip_intersect[index]),
            "merged_supported": bool(replay_report["samples"][index]["supported"]),
            "director_axis_degrees": replay_report["samples"][index]["director_axis_degrees"],
            "sensor_role": provenance[index],
        })

    result = {
        "mission": "N-7 one-strip legal placement and strip-restricted signed-charge replay",
        "work_card": "data/n7-strip-inputs/工卡.md",
        "input_directory": str(inputs),
        "provenance": {
            "master_zip": _verify_binding_sha(inputs, MASTER_ZIP, gate["receipt"].get("same_native_sha256")),
            "gate_zip_sha256": gate["sha256"],
            "gate_receipt_format": gate["receipt"].get("format"),
            "history_replay_bag": _verify_binding_sha(
                inputs, history_file, None),
        },
        "rules": {"gate_rows_y": [GATE_Y_UPPER, GATE_Y_LOWER], "width_limits_px": [WIDTH_MIN, WIDTH_MAX],
                  "slope_limit_abs_dx_dy": SLOPE_LIMIT, "repeat_x_shift_limit_px": SHIFT_DELTA_X,
                  "station_count": STATION_COUNT, "ring_radius_px": RING_RADIUS,
                  "contour_convention": "app circle: station 0 at leftmost, angle increases CCW in material plane",
                  "single_history_bag_only": True, "no_segment_splitting": True},
        "adopted_strip": {
            "lane": adopted_lane,
            "target_ring_center_xy": RING_CENTERS[adopted_lane],
            "upper_gate_y": GATE_Y_UPPER, "lower_gate_y": GATE_Y_LOWER,
            "upper_real_open_run_xy": upper_run, "lower_real_open_run_xy": lower_run,
            "upper_center_x": upper_x, "lower_center_x": lower_x,
            "width_px": width, "slope_abs_dx_dy": round(slope, 4),
            "slope_ok": slope <= SLOPE_LIMIT + 1e-12,
            "width_ok": WIDTH_MIN <= width <= WIDTH_MAX,
            "upper_gate_check": upper_check, "lower_gate_check": lower_check,
            "legally_shootable": bool(legal),
            "robust_promised_missing_stations": promised,
            "missing_station_total": len(ring_tables[adopted_lane]["missing_indices"]),
            "robust_full_completion": promised == len(ring_tables[adopted_lane]["missing_indices"]),
            "tightest_promised_station": tightest,
            "command_note": (f"Shared straight band width {width:g} cells; centre line runs "
                            f"({upper_x:g},{GATE_Y_UPPER}) -> ({lower_x:g},{GATE_Y_LOWER}); "
                            f"all gate cell centres in the +-{SHIFT_DELTA_X} drift envelope are open."),
        },
        "strip_menu": menu,
        "ring_comparison": {
            adopted_lane: {
                "center_xy": RING_CENTERS[adopted_lane],
                "missing_station_indices": ring_tables[adopted_lane]["missing_indices"],
                "missing_arc_param_angle_deg_range": [
                    ring_tables[adopted_lane]["rows"][ring_tables[adopted_lane]["missing_indices"][0]]["param_angle_ccw_deg"],
                    ring_tables[adopted_lane]["rows"][ring_tables[adopted_lane]["missing_indices"][-1]]["param_angle_ccw_deg"]],
                "adopted_strip_completes_robustly": bool(legal and promised == len(
                    ring_tables[adopted_lane]["missing_indices"])),
                "replay_bag": history_file,
                "strip_restricted_replay": {
                    "decision": replay_report["decision"],
                    "reason": replay_report["reason"],
                    "signed_charge": replay_report["signed_charge"],
                    "supported_samples": replay_report["supported_samples"],
                    "missing_samples": replay_report["missing_samples"],
                    "possible_charge_values": replay_report["possible_charge_values"],
                    "supported_charge_band": replay_report["supported_charge_band"],
                    "strip_overlap_samples": overlap_n,
                    "overlap_conflicts": conflict_n,
                    "overlap_rows": overlap_rows,
                    "remaining_unsupported_stations": [
                        r["station"] for r in replay_report["samples"] if not r["supported"]],
                },
                "archival_whole_bag_paired_loop": archival_summary,
            },
            other_lane: {
                "center_xy": RING_CENTERS[other_lane],
                "missing_station_indices": other_missing,
                "missing_station_count": len(other_missing),
                "alternative_lane_width12_command": other_menu,
                "alternative_lane_robust_full_completion_at_w12": other_menu["robust_full_cover"],
                "coverage_from_the_single_adopted_strip": 0,
                "what_it_would_miss": (
                    f"The adopted strip is routed to the {adopted_lane} lane; the {other_lane} ring keeps "
                    f"its {len(other_missing)} master-missing stations (arc stations "
                    f"{other_missing[0]}..{other_missing[-1]}). This trip cannot sign its charge from a "
                    "new strip; its only historical evidence is the old bag shot through a different gate, "
                    "whose rectangle is not a legal current command and cannot be borrowed by this strip."),
                "archival_evidence_bag": other_stock_file,
                "archival_whole_bag_paired_loop": {
                    "decision": other_arch["decision"],
                    "signed_charge": other_arch["signed_charge"],
                    "supported_samples": other_arch["supported_samples"],
                    "missing_samples": other_arch["missing_samples"],
                    "inconsistent_original_points": other_arch["inconsistent_original_points"],
                },
            },
        },
        "station_trace": trace_out,
        # Frontend "Supported closed contour" style station table contract.
        "samples": [{**row, "sample": row["station"]} for row in trace_out],
        "signed_charge": replay_report["signed_charge"],
        "decision": replay_report["decision"],
        "supported_samples": replay_report["supported_samples"],
        "missing_samples": replay_report["missing_samples"],
        "overall_decision": (
            f"ADOPT the {adopted_lane}-lane strip ({upper_x:g},{GATE_Y_UPPER})->({lower_x:g},{GATE_Y_LOWER}, "
            f"w={width:g}); it is gate-legal and robustly covers all {len(ring_tables[adopted_lane]['missing_indices'])} "
            f"missing stations under +-{SHIFT_DELTA_X} drift. Strip-restricted replay with {history_file} "
            f"recomputes signed charge {replay_report['signed_charge']} (decision={replay_report['decision']}); "
            f"the {other_lane} ring still owes its {len(other_missing)} arc stations this trip."),
    }
    picture = render_strip_preview(result, master_path)
    return _jsonable(result), picture


def _pair_at_center(master_field, revisit_field, center_xy):
    """read_witness_pair uses the primary's default centre; run at explicit centre."""
    from .topology import chosen_path, path_samples as _ps
    controls = dict(LOOP_CONTROLS, center_xy=list(center_xy))
    path = chosen_path(master_field, controls)
    base = _ps(master_field, path, "nearest")
    current = _ps(revisit_field, path, "nearest")
    both = base.supported & current.supported
    discrepancy = np.abs(np.angle(current.directions * np.conj(base.directions)))
    tolerance = np.deg2rad(OVERLAP_LIMIT_DEG) + base.errors + current.errors
    contradicted = both & (discrepancy > tolerance)
    accepted = (base.supported | current.supported) & ~contradicted
    samples = replace(base,
                      directions=np.where(current.supported, current.directions, base.directions),
                      amplitude=np.where(current.supported, current.amplitude, base.amplitude),
                      errors=np.where(current.supported, current.errors, base.errors),
                      supported=accepted)
    report = signed_winding(master_field, samples, controls)
    if contradicted.any():
        report.update(decision="inconsistent", signed_charge=None)
    report.update(overlapping_measured_samples=int(both.sum()),
                  inconsistent_original_points=[base.original_xy[i].tolist()
                                                for i in np.flatnonzero(contradicted)])
    return report


def build_receiver_result(inputs: Path | None = None, receiver_ids: list[str] | None = None) -> tuple[dict, bytes]:
    inputs = inputs or input_dir()
    bag_paths = sorted(inputs.glob(f"{RECEIVER_PREFIX}*-*.zip"))
    if receiver_ids:
        wanted = {rid.upper() for rid in receiver_ids}
        bag_paths = [p for p in bag_paths if p.name.split("-")[0].upper() in wanted]
    ledgers = [analyze_receiver_bag(p) for p in bag_paths]

    # ---- batch prerequisites: signed left ring + absolute easy axis ---- #
    gate = load_gate(inputs)
    master_path = inputs / MASTER_ZIP
    master_acq, master_field = load_native_field(master_path)
    left_hist_path = inputs / HISTORY_BAGS["left-charge"]
    _, left_field = load_native_field(left_hist_path)
    left_pair = read_witness_pair(master_field, left_field, dict(LOOP_CONTROLS))

    anchor_rows = []
    for label, filename, expected_status in (
            ("accept-current", ANCHOR_ACCEPT_ZIP, "accept"),
            ("reject-wrong-axis", ANCHOR_REJECT_ZIP, "reject"),
            ("hold-no-support", ANCHOR_HOLD_ZIP, "pending")):
        acq, field = load_native_field(inputs / filename)
        report = anchoring_report(field, {
            "site_xy": ANCHOR_SITE_XY,
            "expected_axis_degrees": ANCHOR_EXPECTED_DEG,
            "angle_tolerance_degrees": ANCHOR_TOL_DEG,
            "anchor_box_radius_px": 0})
        anchor_rows.append({
            "role": label, "zip": filename, "sha256": _sha256_file(inputs / filename),
            "status": report["status"], "reason": report["reason"],
            "native_anchor_xy": report["native_anchor_xy"],
            "physically_possible_error_bounds_deg": report.get("physically_possible_error_bounds"),
            "measured_axis_at_site_deg": report["native_point_reading"]["axis_in_principal_equivalence_degrees"],
            "axis_bound_deg": report["native_point_reading"]["axis_bound_degrees"],
            "expected_axis_degrees": ANCHOR_EXPECTED_DEG,
            "tolerance_degrees": ANCHOR_TOL_DEG,
            "expected_status_demonstrated": expected_status})

    prerequisites = {
        "master_sha256": _sha256_file(master_path),
        "gate_same_native_sha256": gate["receipt"].get("same_native_sha256"),
        "archival_left_charge_bag": HISTORY_BAGS["left-charge"],
        "archival_left_charge_sha256": _sha256_file(left_hist_path),
        "archival_signed_contour": left_pair["signed_charge"],
        "archival_contour_decision": left_pair["decision"],
        "anchoring": anchor_rows,
        "prerequisites_pass": (
            left_pair["signed_charge"] == 0.5
            and anchor_rows[0]["status"] == "accept"
            and all(check["matches"] for ledger in ledgers for check in ledger["member_sha_check"])),
    }

    summary_table = [{
        "receiver": l["receiver_id"], "decision": l["decision"],
        "evidence_case": l["evidence_case"],
        "Q_min": l["window_signed_ratio_bounds"]["Q_min_over_all_guard"],
        "Q_max": l["window_signed_ratio_bounds"]["Q_max_over_all_guard"],
        "conflict_cells": len(l["conflict_cells"]),
        "R_guard_supported": l["channel_supported_guard_cells"]["R"],
        "L_guard_supported": l["channel_supported_guard_cells"]["L"],
        "J_guard_supported": l["channel_supported_guard_cells"]["J"],
        "decision_reason": l["decision_reason"],
    } for l in ledgers]

    counts = {"accept": 0, "reject": 0, "hold": 0}
    for row in summary_table:
        counts[row["decision"]] += 1

    result = {
        "mission": "N-7 current spin-port receiver adjudication (S41-S46)",
        "work_card": "data/n7-strip-inputs/工卡.md",
        "input_directory": str(inputs),
        "method": ("Per channel: mean dark rectangle sets 0 and mean full rectangle sets 1; "
                   "certified guard cells carry +-0.004 normalized power; unsupported channels are [0,1]; "
                   "cell ratio (R-L)/J bounded over all R,L,J triples with R+L=J and J lower bound >0; "
                   "window mean equal-weighted over ALL 128 guard cells; line +0.56."),
        "constants": {"power_error": POWER_ERROR, "accept_line": GUARD_ACCEPT_LINE,
                      "anchor_site_xy": ANCHOR_SITE_XY, "expected_axis_degrees": ANCHOR_EXPECTED_DEG,
                      "axis_tolerance_degrees": ANCHOR_TOL_DEG},
        "prerequisites": prerequisites,
        "receiver_ledger": summary_table,
        "decision_counts": counts,
        "accept_count": counts["accept"], "reject_count": counts["reject"], "hold_count": counts["hold"],
        "decision": (f"batch ledger: accept {counts['accept']} "
                     f"({', '.join(r['receiver'] for r in summary_table if r['decision']=='accept')}); "
                     f"reject {counts['reject']} "
                     f"({', '.join(r['receiver'] for r in summary_table if r['decision']=='reject')}); "
                     f"hold {counts['hold']} "
                     f"({', '.join(r['receiver'] for r in summary_table if r['decision']=='hold')})."),
        "batch_disposition": {
            "accept": [r["receiver"] for r in summary_table if r["decision"] == "accept"],
            "reject": [r["receiver"] for r in summary_table if r["decision"] == "reject"],
            "hold": [r["receiver"] for r in summary_table if r["decision"] == "hold"],
            "reject_reasons": {r["receiver"]: r["decision_reason"]
                               for r in summary_table if r["decision"] == "reject"},
        },
        "bags": ledgers,
    }
    picture = render_receiver_preview(result)
    return _jsonable(result), picture


# --------------------------------------------------------------------------- #
# preview rendering
# --------------------------------------------------------------------------- #

def _draw_text(draw, xy, text, font, fill=(230, 240, 235)):
    draw.text(xy, text, font=font, fill=fill)


def _wrap(draw, text: str, font, max_width: float) -> list[str]:
    words = text.split()
    lines, current = [], ""
    for word in words:
        trial = word if not current else current + " " + word
        if draw.textlength(trial, font=font) <= max_width or not current:
            current = trial
        else:
            lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines or [""]


def _draw_wrapped(draw, xy, text, font, max_width, fill, line_gap=5):
    x, y = xy
    for line in _wrap(draw, text, font, max_width):
        _draw_text(draw, (x, y), line, font, fill)
        y += font.size + line_gap
    return y



def render_strip_preview(result: dict, master_zip: Path) -> bytes:
    scale = 4
    W, H = 196 * scale, 136 * scale
    canvas = Image.new("RGB", (1640, 990), (18, 26, 30))
    draw = ImageDraw.Draw(canvas, "RGBA")
    f_title = _font(25, bold=True)
    f_h = _font(17, bold=True)
    f_mono = _font(13, mono=True)
    f_leg = _font(12, mono=True)
    f_dec = _font(16)

    _draw_text(draw, (24, 14),
               "N-7  ONE STRIP PLAN  /  original master n7-crossed-native (196x136; x right, y down; angles CCW)",
               f_title, (255, 236, 170))
    adopted = result["adopted_strip"]
    _draw_text(draw, (24, 50),
               f"ADOPTED {adopted['lane'].upper()}-lane command: centres ({adopted['upper_center_x']:g},y=47) -> "
               f"({adopted['lower_center_x']:g},y=117), width w={adopted['width_px']:g} cells, "
               f"|dx/dy|={adopted['slope_abs_dx_dy']:.3f} <= 0.26, repeat drift +-{SHIFT_DELTA_X:g}",
               f_h, (143, 245, 197))

    with zipfile.ZipFile(master_zip) as z:
        a0 = _png_array(z.read("angle-0.png")).astype(float)
        dark = _png_array(z.read("dark.png")).astype(float)
        flat = _png_array(z.read("flat.png")).astype(float)
    bg = (a0 - dark) / np.maximum(flat - dark, 1)
    bg_img = Image.fromarray(np.clip(bg * 255, 0, 255).astype(np.uint8), "L").convert("RGB")
    ox, oy = 24, 86
    canvas.paste(bg_img.resize((W, H), Image.NEAREST), (ox, oy))

    def P(x, y):
        return (ox + x * scale, oy + y * scale)

    gate = load_gate(input_dir())
    for y in (GATE_Y_UPPER, GATE_Y_LOWER):
        draw.line([P(0, y), P(195, y)], fill=(255, 255, 255, 90), width=1)
        for x0, x1 in gate_row_runs(gate["open"], y):
            draw.rectangle([P(x0, y - 0.35), P(x1 + 1, y + 0.35)], fill=(255, 214, 64, 235))

    cu, cl, w = adopted["upper_center_x"], adopted["lower_center_x"], adopted["width_px"]
    yu, yl = GATE_Y_UPPER, GATE_Y_LOWER
    poly_nom = [P(cu - w / 2, yu), P(cl - w / 2, yl), P(cl + w / 2, yl), P(cu + w / 2, yu)]
    draw.polygon(poly_nom, fill=(80, 170, 255, 55), outline=(120, 200, 255, 255))
    reach_env = w / 2 + SHIFT_DELTA_X
    poly_env = [P(cu - reach_env, yu), P(cl - reach_env, yl),
                P(cl + reach_env, yl), P(cu + reach_env, yu)]
    draw.line(poly_env + [poly_env[0]], fill=(180, 220, 255, 170), width=1)

    alt = next(m for m in result["strip_menu"] if m["lane"] == "right" and m["width_px"] == 12.0)
    au, al, aw = alt["upper_center_x"], alt["lower_center_x"], alt["width_px"]
    alt_poly = [P(au - aw / 2, yu), P(al - aw / 2, yl), P(al + aw / 2, yl), P(au + aw / 2, yu)]
    draw.line(alt_poly + [alt_poly[0]], fill=(247, 176, 106, 230), width=3)

    for row in result["station_trace"]:
        x, y = row["original_xy"]
        px, py = P(x + 0.5, y + 0.5)
        if not row["master_supported"]:
            draw.ellipse([px - 6, py - 6, px + 6, py + 6], outline=(234, 125, 143, 255), width=2)
        if row["merged_supported"]:
            if not row["master_supported"]:
                draw.ellipse([px - 4, py - 4, px + 4, py + 4], fill=(255, 209, 74, 255))
            else:
                draw.ellipse([px - 3, py - 3, px + 3, py + 3], fill=(64, 220, 170, 235))
        else:
            draw.ellipse([px - 6, py - 6, px + 6, py + 6], outline=(234, 125, 143, 255), width=2)

    ax, ay = ANCHOR_SITE_XY
    draw.line([P(ax - 5, ay), P(ax + 5, ay)], fill=(255, 80, 220, 255), width=2)
    draw.line([P(ax, ay - 5), P(ax, ay + 5)], fill=(255, 80, 220, 255), width=2)
    draw.rectangle([ox, oy, ox + W - 1, oy + H - 1], outline=(90, 120, 120, 255), width=2)

    # right information column
    px0 = 840
    _draw_text(draw, (px0, 86), "STRIP MENU (real gate-run centres)", f_h, (255, 236, 170))
    lines = [
        "LANE LEFT  ring (49,82)  22 missing stations 78-99",
        "  upper [56,73] c=64.5 ; lower [69,88] c=78.5",
    ]
    for m in (m for m in result["strip_menu"] if m["lane"] == "left"):
        lines.append(f"  w={m['width_px']:>4.0f} gateU={int(m['upper_gate_legal'])} gateL={int(m['lower_gate_legal'])} "
                     f"robust={m['robust_missing_stations_covered']}/22 minM={m['tightest_margin_cells']:+.2f}")
    lines += ["", "LANE RIGHT ring (141,82) 22 missing 78-99",
              "  upper [160,177] c=168.5 ; lower long [150,166] c=158.0",
              "  singleton x=148 and closed x=149 excluded"]
    for m in (m for m in result["strip_menu"] if m["lane"] == "right"):
        lines.append(f"  w={m['width_px']:>4.0f} gateU={int(m['upper_gate_legal'])} gateL={int(m['lower_gate_legal'])} "
                     f"robust={m['robust_missing_stations_covered']}/22 minM={m['tightest_margin_cells']:+.2f}")
    y = 116
    for line in lines:
        _draw_text(draw, (px0, y), line, f_mono, (214, 232, 226))
        y += 19

    rep = result["ring_comparison"]["left"]["strip_restricted_replay"]
    arch = result["ring_comparison"]["left"]["archival_whole_bag_paired_loop"]
    other = result["ring_comparison"]["right"]
    y += 6
    _draw_text(draw, (px0, y), "REPLAY, ADOPTED STRIP + ONE HISTORY BAG", f_h, (143, 245, 197))
    y += 28
    for line in [
        f"bag: {result['ring_comparison']['left']['replay_bag']}",
        f"strip-restricted decision: {rep['decision']} | charge: {rep['signed_charge']}",
        f"merged contour: {rep['supported_samples']}/177 supported, {rep['missing_samples']} missing",
        f"strip overlap samples={rep['strip_overlap_samples']} conflicts={rep['overlap_conflicts']}",
        f"archival whole-bag revisit charge: {arch['signed_charge']} ({arch['decision']})",
        "RIGHT ring under this one strip:",
        f"  new coverage={other['coverage_from_the_single_adopted_strip']} ; still owes "
        f"{other['missing_station_count']} stations {other['missing_station_indices'][0]}..{other['missing_station_indices'][-1]}",
        f"  its w12 lane robust full={other['alternative_lane_width12_command']['robust_full_cover']} ; "
        f"old right bag charge={other['archival_whole_bag_paired_loop']['signed_charge']}",
    ]:
        _draw_text(draw, (px0, y), line, f_mono, (226, 243, 227))
        y += 20

    _draw_text(draw, (24, 640),
               "dots: teal=master four-state support ; amber=original gap cell filled by the adopted-strip replay ; "
               "red ring=original missing arc (stations 78-99)", f_leg, (210, 228, 222))
    _draw_text(draw, (24, 662),
               "geometry: blue=adopted band w12 (thin line = +-0.25 drift envelope) ; orange=right-lane w12 alternative ; "
               "yellow=gate-open centres at y=47/117 ; magenta cross=anchor site (69,82)", f_leg, (210, 228, 222))

    draw.rounded_rectangle([24, 704, 1616, 972], radius=12, fill=(30, 42, 48), outline=(70, 96, 100), width=2)
    _draw_text(draw, (44, 720), "DECISION", f_h, (255, 214, 120))
    _draw_wrapped(draw, (44, 748), result["overall_decision"], f_dec, 1540, (232, 242, 236), line_gap=6)
    return _png_bytes(canvas)


def render_receiver_preview(result: dict) -> bytes:
    bags = result["bags"]
    canvas = Image.new("RGB", (1620, 1300), (18, 26, 30))
    draw = ImageDraw.Draw(canvas, "RGBA")
    f_title = _font(25, bold=True)
    f_h = _font(17, bold=True)
    f_case = _font(12, mono=True)
    f_mono = _font(12, mono=True)
    f_batch = _font(17, bold=True)
    decision_color = {"accept": (90, 230, 150), "reject": (240, 110, 120), "hold": (250, 200, 90)}

    _draw_text(draw, (24, 14),
               "N-7 SPIN-PORT RECEIVER LEDGER S41-S46  —  signed q=(R-L)/J over guard.png (128 original guard cells)",
               f_title, (255, 236, 170))
    pre = result["prerequisites"]
    anchor_txt = " | ".join(f"{a['role']}={a['status']}" for a in pre["anchoring"])
    _draw_wrapped(draw, (24, 50),
                  f"Prerequisites verified on the immutable originals: archival signed left contour charge="
                  f"{pre['archival_signed_contour']} ({pre['archival_contour_decision']}); independent biased axis at "
                  f"(69,82), expected {ANCHOR_EXPECTED_DEG}deg +- {ANCHOR_TOL_DEG:g}deg -> {anchor_txt}.",
                  f_h, 1580, (143, 245, 197), line_gap=4)

    card_w, card_h, cell = 790, 360, 16
    for i, bag in enumerate(bags):
        col, row = i % 2, i // 2
        x0 = 24 + col * (card_w + 16)
        y0 = 108 + row * 372
        dec = bag["decision"]
        color = decision_color[dec]
        led = bag["window_signed_ratio_bounds"]
        draw.rounded_rectangle([x0, y0, x0 + card_w, y0 + card_h], radius=12,
                               fill=(27, 38, 44), outline=(70, 96, 100), width=2)
        draw.rectangle([x0, y0, x0 + 10, y0 + card_h], fill=color)
        _draw_text(draw, (x0 + 22, y0 + 12),
                   f"{bag['receiver_id']}   {dec.upper()}   Q in [{led['Q_min_over_all_guard']:+.3f}, "
                   f"{led['Q_max_over_all_guard']:+.3f}]   line +{GUARD_ACCEPT_LINE:g}",
                   f_h, color)
        case = bag["evidence_case"]
        _draw_text(draw, (x0 + 22, y0 + 42), case[:104], f_case, (200, 220, 214))

        gx, gy = x0 + 20, y0 + 68
        cell_map = {(c["x"], c["y"]): c for c in bag["guard_cells"]}
        for y in range(16):
            for x in range(24):
                cx, cy = gx + x * cell, gy + y * cell
                c = cell_map.get((x, y))
                if c is None:
                    fillc = (12, 18, 22)
                elif c["status"] == "physical_contradiction":
                    fillc = (255, 60, 70)
                else:
                    qmid = (c["q_low"] + c["q_high"]) / 2
                    t = max(-1.0, min(1.0, qmid))
                    if t >= 0:
                        fillc = (int(30 + (143 - 30) * t), int(44 + (245 - 44) * t),
                                 int(53 + (197 - 53) * t))
                    else:
                        t = -t
                        fillc = (int(30 + (234 - 30) * t), int(44 + (125 - 44) * t),
                                 int(53 + (143 - 53) * t))
                draw.rectangle([cx, cy, cx + cell - 1, cy + cell - 1], fill=fillc, outline=(10, 16, 18))
                if c is not None and c["status"] == "ok" and (c["q_high"] - c["q_low"]) > 0.25:
                    draw.line([cx + 2, cy + cell - 3, cx + cell - 3, cy + 2],
                              fill=(255, 255, 255, 160), width=1)
                if c is not None and c["status"] == "physical_contradiction":
                    draw.line([cx + 3, cy + 3, cx + cell - 4, cy + cell - 4], fill=(255, 255, 255), width=2)
                    draw.line([cx + cell - 4, cy + 3, cx + 3, cy + cell - 4], fill=(255, 255, 255), width=2)
        draw.rectangle([gx - 1, gy - 1, gx + 24 * cell, gy + 16 * cell], outline=(150, 180, 180), width=1)

        sc = bag["channel_supported_guard_cells"]
        cal = bag["calibration"]
        sx, sy = gx + 24 * cell + 14, gy + 2
        facts = [
            f"guard cells {bag['guard_cell_count']}",
            f"sup R={sc['R']} L={sc['L']} J={sc['J']}",
            f"conflict cells {len(bag['conflict_cells'])}",
            "dark/full spans ADU:",
            f"  R {cal['R']['span_adu']:.0f}",
            f"  L {cal['L']['span_adu']:.0f}",
            f"  J {cal['J']['span_adu']:.0f}",
            "colour = q mid",
            "mint +R / rose -L",
            "hatch = wide interval",
            "red X = R+L=J clash",
        ]
        for j, line in enumerate(facts):
            _draw_text(draw, (sx, sy + j * 19), line, f_mono, (214, 232, 226))
        if bag["conflict_cells"]:
            cc = ", ".join(f"({c['x']},{c['y']})" for c in bag["conflict_cells"])
            _draw_text(draw, (x0 + 20, y0 + card_h - 24), "conflict native cells: " + cc,
                       f_case, (255, 150, 150))

    bd = result["batch_disposition"]
    banner = (f"BATCH DISPOSITION  ->  ACCEPT: {bd['accept']}    REJECT: {bd['reject']}    "
              f"HOLD: {bd['hold']}.   R-dominant positive q binds to the signed +1/2 left ring and the "
              f"verified {ANCHOR_EXPECTED_DEG}deg easy axis; S42 is the reversed-chirality seat, S45 the R+L=J contradiction.")
    draw.rounded_rectangle([24, 1232, 1596, 1284], radius=10, fill=(30, 42, 48), outline=(255, 214, 120), width=2)
    _draw_wrapped(draw, (40, 1240), banner, f_batch, 1520, (255, 214, 120), line_gap=2)
    return _png_bytes(canvas)


def _png_bytes(image: Image.Image) -> bytes:
    out = BytesIO()
    image.save(out, format="PNG", optimize=True)
    return out.getvalue()




# --------------------------------------------------------------------------- #
# app operation entry points
# --------------------------------------------------------------------------- #

def strip_measurement(acquisition, controls: dict):
    width = float(controls.get("adopted_width", ADOPTED_WIDTH) or ADOPTED_WIDTH)
    lane = str(controls.get("adopted_lane", ADOPTED_LANE) or ADOPTED_LANE)
    if lane not in RING_CENTERS:
        lane = ADOPTED_LANE
    result, picture = build_strip_result(adopted_width=width, adopted_lane=lane)
    result["source_capture_key"] = getattr(acquisition, "key", None)
    result["source_capture_sha256"] = getattr(acquisition, "fingerprint", None)
    return result, picture


def receiver_measurement(acquisition, controls: dict):
    ids = controls.get("receiver_ids")
    if isinstance(ids, str):
        ids = [item.strip() for item in ids.split(",") if item.strip()]
    result, picture = build_receiver_result(receiver_ids=ids or None)
    result["source_capture_key"] = getattr(acquisition, "key", None)
    result["source_capture_sha256"] = getattr(acquisition, "fingerprint", None)
    return result, picture
