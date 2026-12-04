#!/usr/bin/env python3
"""Save the two N-7 mission findings through the running workbench API."""
import json
import urllib.request
import urllib.error
from pathlib import Path

BASE = "http://127.0.0.1:20692"
OUT = Path("/workspace/n7-analysis/out")
ids = {}
for p in OUT.glob("import_*.json"):
    ids[p.stem.replace("import_", "")] = json.loads(p.read_text())["original"]["id"]
MASTER = ids["n7-crossed-native"]

def call(method, path, body=None):
    data = json.dumps(body, ensure_ascii=False).encode("utf-8") if body is not None else None
    req = urllib.request.Request(BASE + path, data=data,
                                 headers={"Content-Type": "application/json"}, method=method)
    try:
        with urllib.request.urlopen(req, timeout=300) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        print("HTTP ERROR", e.code, e.read().decode("utf-8")[:3000])
        raise

saved = json.loads((OUT / "saved_findings.json").read_text()) if (OUT / "saved_findings.json").exists() else []
plan = [
    ("n7-strip", MASTER,
     "N-7 本趟采用带位·左车道(64.5,47)->(78.5,117) w12 实打带 + 单袋重放复算左圈有号荷(+1/2)",
     "n7-strip", {"adopted_lane": "left", "adopted_width": 12.0}),
    ("n7-receiver", MASTER,
     "N-7 本次接收·S41-S46 旋向口R/L+实总光J 真原格区间台账：接S41/S44/S46 退S42/S45 待补S43",
     "n7-receiver", {"receiver_ids": None}),
]
for key, source, label, op, settings in plan:
    print(f"=== {key} ===")
    m = call("POST", f"/api/captures/{source}/measure",
             {"operation": op, "settings": settings, "related_capture_ids": []})
    meas = m["result"]["measurement"]
    if op == "n7-strip":
        a = meas["adopted_strip"]
        print("legal", a["legally_shootable"], "promised", a["robust_promised_missing_stations"],
              "/", a["missing_station_total"], "charge", meas["signed_charge"], meas["decision"])
    else:
        print("counts", meas["decision_counts"], "prereq", meas["prerequisites"]["prerequisites_pass"])
        for row in meas["receiver_ledger"]:
            print(" ", row["receiver"], row["decision"], row["Q_min"], row["Q_max"],
                  "conflicts", row["conflict_cells"])
    f = call("POST", f"/api/captures/{source}/findings",
             {"label": label, "recipe": m["recipe"]})["finding"]
    print("SAVED", f["id"], f["replay_hash"][:16])
    (OUT / f"finding_{key}.json").write_text(json.dumps(
        {"measure_result": m["result"], "recipe": m["recipe"], "finding": f},
        ensure_ascii=False, indent=1))
    saved = [s for s in saved if s["key"] != key]
    saved.append({"key": key, "finding_id": f["id"], "label": label,
                  "source": source, "replay_hash": f["replay_hash"]})
(OUT / "saved_findings.json").write_text(json.dumps(saved, ensure_ascii=False, indent=1))
print("total saved index entries:", len(saved))
