#!/usr/bin/env python3
"""Drive the NematicWeave Measurements API: run + save the N-7 findings."""
import json
import sys
import urllib.request
from pathlib import Path

BASE = "http://127.0.0.1:20692"
OUT = Path("/workspace/n7-analysis/out")

ids = {}
for p in (OUT / "imports_placeholder").parent.glob("import_*.json"):
    d = json.loads(p.read_text())
    o = d["original"]
    key = p.stem.replace("import_", "")
    ids[key] = o["id"]

MASTER = ids["n7-crossed-native"]
LEFT_CH = ids["n7-one-window-left-charge"]
LEFT_FLAT = ids["n7-one-window-left-flat"]
RIGHT_CH = ids["n7-one-window-right-charge"]
ANCHOR_A = ids["n7-current-anchoring-accept"]
ANCHOR_R = ids["n7-current-anchoring-reject"]
ANCHOR_H = ids["n7-current-anchoring-hold"]
print("MASTER", MASTER)

def call(method, path, body=None):
    data = None
    headers = {}
    if body is not None:
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(BASE + path, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=300) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        print("HTTP ERROR", e.code, e.read().decode("utf-8")[:2000])
        raise

def measure(source, operation, settings=None, related=None):
    body = {"operation": operation, "settings": settings or {},
            "related_capture_ids": related or []}
    r = call("POST", f"/api/captures/{source}/measure", body)
    return r

def save(source, label, recipe):
    r = call("POST", f"/api/captures/{source}/findings",
             {"label": label, "recipe": recipe})
    return r["finding"]

plan = [
    ("loop-left-baseline", MASTER, "N-7 原站·左圈默认177站闭合（原四态缺22站，待本趟带位）",
     "loop", {}, []),
    ("loop-right-baseline", MASTER, "N-7 原站·右圈(141,82)177站闭合（原四态缺22站，待本趟带位）",
     "loop", {"center_xy": [141, 82]}, []),
    ("paired-left-charge", MASTER, "N-7 已签原圈·左圈+1/2（主包×左补照 Independent contour revisit）",
     "paired-loop", {}, [LEFT_CH]),
    ("paired-right-charge", MASTER, "N-7 右圈-1/2固定缺陷记录（主包×右补照 Independent contour revisit）",
     "paired-loop", {"center_xy": [141, 82]}, [RIGHT_CH]),
    ("anchor-accept", ANCHOR_A, "N-7 真轴·独立偏置照 accept 包 (69,82) 验 5.443099°±8°",
     "anchor", {"site_xy": [69, 82], "expected_axis_degrees": 5.443099,
                "angle_tolerance_degrees": 8.0, "anchor_box_radius_px": 0}, []),
    ("anchor-reject", ANCHOR_R, "N-7 真轴对照·reject 偏置包（错轴约90°，旧流程应拒）",
     "anchor", {"site_xy": [69, 82], "expected_axis_degrees": 5.443099,
                "angle_tolerance_degrees": 8.0, "anchor_box_radius_px": 0}, []),
    ("anchor-hold", ANCHOR_H, "N-7 真轴对照·hold 偏置包 (69,82) 无支持（旧流程保留缺证）",
     "anchor", {"site_xy": [69, 82], "expected_axis_degrees": 5.443099,
                "angle_tolerance_degrees": 8.0, "anchor_box_radius_px": 0}, []),
    ("n7-strip", MASTER, "N-7 本趟采用带位·左车道(64.5,47)->(78.5,117) w12 实打带 + 单袋重放复算左圈有号荷",
     "n7-strip", {"adopted_lane": "left", "adopted_width": 12.0}, [LEFT_CH]),
    ("n7-receiver", MASTER, "N-7 本次接收·S41-S46 旋向口R/L+实总光J 原格区间台账与接/退/待补",
     "n7-receiver", {"receiver_ids": None}, [ANCHOR_A, LEFT_CH]),
]

saved = []
for key, source, label, op, settings, related in plan:
    print(f"\n=== {key}: measure {op} ===")
    m = measure(source, op, settings, related)
    meas = m["result"]["measurement"]
    if op == "loop":
        print("  loop decision:", meas.get("decision"), "charge:", meas.get("signed_charge"),
              "supported:", meas.get("supported_samples"), "missing:", meas.get("missing_samples"))
    elif op == "paired-loop":
        print("  pair decision:", meas.get("decision"), "charge:", meas.get("signed_charge"),
              "supported:", meas.get("supported_samples"), "missing:", meas.get("missing_samples"),
              "conflicts:", len(meas.get("inconsistent_original_points", [])))
    elif op == "anchor":
        print("  anchor status:", meas.get("status"), "axis:",
              meas.get("native_point_reading", {}).get("axis_in_principal_equivalence_degrees"),
              "bounds:", meas.get("physically_possible_error_bounds"))
    elif op == "n7-strip":
        a = meas["adopted_strip"]
        print("  strip legal:", a["legally_shootable"], "promised:",
              a["robust_promised_missing_stations"], "/", a["missing_station_total"],
              "replay charge:", meas["signed_charge"], meas["decision"])
    elif op == "n7-receiver":
        print("  receiver counts:", meas["decision_counts"], "prereq:",
              meas["prerequisites"]["prerequisites_pass"])
        for row in meas["receiver_ledger"]:
            print("   ", row["receiver"], row["decision"], row["Q_min"], row["Q_max"],
                  "conflicts", row["conflict_cells"])
    f = save(source, label, m["recipe"])
    print("  SAVED finding:", f["id"], "replay_hash", f["replay_hash"][:16])
    saved.append({"key": key, "finding_id": f["id"], "label": label,
                  "source": source, "replay_hash": f["replay_hash"]})
    (OUT / f"finding_{key}.json").write_text(json.dumps(
        {"measure_result": m["result"], "recipe": m["recipe"], "finding": f},
        ensure_ascii=False, indent=1))

(OUT / "saved_findings.json").write_text(json.dumps(saved, ensure_ascii=False, indent=1))
print("\nALL SAVED:", len(saved))
