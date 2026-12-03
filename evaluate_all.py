"""Compare every method on the same 35 videos and the same labels.

Methods: majority class, TITAN (leave-one-video-out), rule-based traffic-flow tool
(tool 1 + tool 2, no LLM), and the three Claude modes (prompt / agent / hybrid).
Writes results/comparison/{comparison.json, comparison.md, confusion.png}.
"""

import json
import os
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from agent.harness import REG, TITAN_DIR, CLASSES, OUT as AGENT_OUT
from traffic_state.incident import detect_incident

ROOT = Path(__file__).parent
TS = ROOT / "results/traffic_state"
NO_TOOL2 = os.environ.get("TITAN_NO_TOOL2") == "1"   # agent without the incident detector
NO_MODEL = os.environ.get("TITAN_NO_MODEL") == "1"   # agentic only: no trained classifier
OUT = ROOT / ("results/comparison_no_model" if NO_MODEL else
              "results/comparison_no_tool2" if NO_TOOL2 else "results/comparison")


def pipeline_seconds():
    """Tool-1 wall time per video from the batch log (detection+tracking+camera+Edie)."""
    sec = {}
    for log in TS.glob("run_all*.log"):
        for m in re.finditer(r"\] \w+/(.+?)\.\w+ \((\d+)s\)", log.read_text(encoding="utf-8")):
            sec[m.group(1)] = int(m.group(2))
    return sec


def collect():
    titan = {}
    for f in TITAN_DIR.glob("fold_*/result.json"):
        r = json.loads(f.read_text())
        titan[r["video_name"]] = CLASSES[int(np.argmax(r["traffic_probs"]))]
    psec = pipeline_seconds()
    rows = []
    for vid, v in sorted(REG.items()):
        row = {"video_id": vid, "video": v["stem"], "true": v["label"],
               "majority": "incident", "titan": titan.get(v["stem"]),
               "pipeline_s": psec.get(v["stem"])}
        d = TS / v["stem"]
        if not NO_TOOL2 and (d / "trajectories.npz").exists():
            dec, _ = detect_incident(d)
            row["rules"] = dec["label"]
        for mode in ("prompt", "agent", "hybrid", "agent_v2", "hybrid_v2"):
            f = AGENT_OUT / mode / f"{vid}.json"
            if f.exists():
                r = json.loads(f.read_text())
                dec = r.get("decision") or {}
                row[mode] = dec.get("label")
                row[f"{mode}_cost"] = r.get("cost_usd", 0)
                row[f"{mode}_s"] = r.get("seconds", 0)
                row[f"{mode}_review"] = bool(dec.get("needs_human_review"))
                if mode.startswith("hybrid"):
                    row[f"{mode}_reviewed"] = r.get("reviewed", False)
        rows.append(row)
    return rows


def metrics(rows, key):
    pairs = [(r["true"], r[key]) for r in rows if r.get(key)]
    if not pairs:
        return None
    y, p = zip(*pairs)
    yb = [t == "incident" for t in y]
    pb = [t == "incident" for t in p]
    out = {"n": len(pairs), "accuracy": accuracy_score(y, p),
           "macro_f1": f1_score(y, p, labels=CLASSES, average="macro", zero_division=0),
           "incident_f1": f1_score(yb, pb, zero_division=0),
           "confusion": confusion_matrix(y, p, labels=CLASSES).tolist()}
    for extra in ("cost", "s"):
        vals = [r.get(f"{key}_{extra}") for r in rows if r.get(f"{key}_{extra}") is not None]
        if vals:
            out[f"total_{'cost_usd' if extra == 'cost' else 'seconds'}"] = round(float(np.sum(vals)), 3)
            out[f"mean_{'cost_usd' if extra == 'cost' else 'seconds'}"] = round(float(np.mean(vals)), 3)
    rv = [r.get(f"{key}_review") for r in rows if r.get(f"{key}_review") is not None]
    if rv:
        out["flagged_for_human"] = int(np.sum(rv))
    if key.startswith("hybrid"):
        out["reviewed_by_agent"] = int(sum(r.get(f"{key}_reviewed", False) for r in rows))
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = collect()
    names = {"majority": "Majority class", "titan": "TITAN (LOVO)",
             "rules": "Traffic-flow tools (no LLM)", "prompt": "Claude, prompt only (6 frames)",
             "agent": "Claude agent + skill + tools", "hybrid": "TITAN first, agent reviews unsure",
             "agent_v2": "Agent, codebook v2 (post-hoc)", "hybrid_v2": "TITAN first + agent v2 (post-hoc)"}
    if NO_TOOL2:
        names.pop("rules")
    if NO_MODEL:
        for k in ("titan", "hybrid", "hybrid_v2"):
            names.pop(k)
        names["rules"] = "Tools 1 + 2 only (no LLM)"
        names["agent"] = "Agent: codebook v1 + tools 1, 2 + images"
        names["agent_v2"] = "Agent: codebook v2 (post-hoc)"
    res = {k: metrics(rows, k) for k in names}
    ps = [r["pipeline_s"] for r in rows if r.get("pipeline_s")]
    json.dump({"rows": rows, "metrics": res, "pipeline_seconds_mean": float(np.mean(ps)) if ps else None},
              open(OUT / "comparison.json", "w"), indent=2)

    md = ["| Method | n | Accuracy | Macro F1 | Incident F1 | Cost (35 videos) | Time / video |",
          "|---|---|---|---|---|---|---|"]
    for k, nm in names.items():
        m = res[k]
        if not m:
            continue
        cost = f"${m['total_cost_usd']:.2f}" if "total_cost_usd" in m else "$0"
        t = f"{m['mean_seconds']:.0f} s LLM" if "mean_seconds" in m else "-"
        md.append(f"| {nm} | {m['n']} | {m['accuracy']:.3f} | {m['macro_f1']:.3f} | "
                  f"{m['incident_f1']:.3f} | {cost} | {t} |")
    if ps:
        md.append(f"\nVideo processing (detector + tracking + camera + Edie) averages "
                  f"{np.mean(ps):.0f} s per video on an RTX 5060 laptop GPU; every method except "
                  "prompt-only depends on it (TITAN uses the same detector + tracker).")
    (OUT / "comparison.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))

    ks = [k for k in names if res[k]]
    fig, ax = plt.subplots(1, len(ks), figsize=(3.4 * len(ks), 3.4), constrained_layout=True)
    for a, k in zip(np.atleast_1d(ax), ks):
        cm = np.array(res[k]["confusion"])
        a.imshow(cm, cmap="Blues")
        for i in range(3):
            for j in range(3):
                a.text(j, i, cm[i, j], ha="center", va="center",
                       color="white" if cm[i, j] > cm.max() / 2 else "black")
        a.set_xticks(range(3), ["N", "C", "I"])
        a.set_yticks(range(3), ["N", "C", "I"])
        a.set_title(f"{names[k]}\nacc {res[k]['accuracy']:.2f}, macro F1 {res[k]['macro_f1']:.2f}", fontsize=8)
        a.set_xlabel("predicted")
        a.set_ylabel("true")
    fig.savefig(OUT / "confusion.png", dpi=150)


if __name__ == "__main__":
    main()
