"""The agentic way: Claude classifies a drone video, calling our tools.

Modes (the course's ladder, same 35 videos, same labels for every mode):
  prompt   - prompt only: 6 video frames, no tools, no skill
  agent    - skill (codebook) + tools: TITAN, traffic-state tool, incident tool,
             figure viewer, frame viewer; ends at the submit_decision checkpoint
  hybrid   - TITAN goes first; the agent reviews only videos where TITAN's top
             probability < REVIEW_BELOW (the cases the model is unsure about)

The model never sees file names (they contain the labels): videos are v01..v35.

    set ANTHROPIC_API_KEY first (environment variable, never in code)
    python -m agent.harness --mode agent --videos v03 v17
    python -m agent.harness --mode all
"""

import argparse
import base64
import json
import random
import time
from pathlib import Path

import os

# The conda env sets SSL_CERT_FILE to a file that does not exist; fall back to certifi's bundle.
if os.environ.get("SSL_CERT_FILE") and not os.path.exists(os.environ["SSL_CERT_FILE"]):
    import certifi
    os.environ["SSL_CERT_FILE"] = certifi.where()

import anthropic
import cv2
import numpy as np

from traffic_state.incident import detect_incident, format_text

PROJECT = Path(__file__).resolve().parents[1]
VID_ROOT = PROJECT / "data/master/videos/darts_35"
TS_ROOT = PROJECT / "results/traffic_state"
TITAN_DIR = PROJECT / "results/traj_only_20261112_065449"
OUT = PROJECT / "results/agent"
SKILL = (Path(__file__).parent / "skills/incident_codebook.md").read_text(encoding="utf-8")
# v2 (post-hoc, written after seeing v1 results): event-level incident definition + base rates
SKILL_V2 = (Path(__file__).parent / "skills/incident_codebook_v2.md").read_text(encoding="utf-8")

MODEL = "claude-opus-5-5"
EFFORT = "medium"
PRICE_IN, PRICE_OUT = 4.0 / 1e6, 20.0 / 1e6       # $ per token, Claude Opus 5.5
MAX_TURNS = 12
REVIEW_BELOW = 0.80
CLASSES = ["normal", "congestion", "incident"]


# ---------------------------------------------------------------- video registry
def registry():
    """Stable anonymous IDs. Order is shuffled with a fixed seed, so IDs carry no label."""
    vids = sorted(VID_ROOT.glob("*/*.[mM][pP]4"))
    if not vids:   # videos not present (e.g. a code-only checkout): use the saved registry
        saved = json.loads((Path(__file__).parent / "registry.json").read_text())
        return {vid: {"path": VID_ROOT / r["label"] / r["file"], "stem": r["stem"],
                      "label": r["label"]} for vid, r in saved.items()}
    rnd = random.Random(2026)
    rnd.shuffle(vids)
    return {f"v{i+1:02d}": {"path": v, "stem": v.stem, "label": v.parent.name}
            for i, v in enumerate(vids)}


REG = registry()


def _vid(video_id):
    if video_id not in REG:
        raise ValueError(f"unknown video_id {video_id}; valid ids are v01-v{len(REG):02d}")
    return REG[video_id]


def _jpeg_b64(img, width=640):
    h, w = img.shape[:2]
    if w > width:
        img = cv2.resize(img, (width, int(h * width / w)))
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
    return base64.standard_b64encode(buf.tobytes()).decode()


def _image_block(b64):
    return {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": b64}}


# ---------------------------------------------------------------- tools
def get_titan_prediction(video_id):
    v = _vid(video_id)
    for f in TITAN_DIR.glob("fold_*/result.json"):
        r = json.loads(f.read_text())
        if r["video_name"] == v["stem"]:
            p = r["traffic_probs"]
            top = int(np.argmax(p))
            return (f"TITAN (trained trajectory transformer, held-out prediction for {video_id}): "
                    f"P(normal)={p[0]:.2f}, P(congestion)={p[1]:.2f}, P(incident)={p[2]:.2f} "
                    f"-> {CLASSES[top]}. Note: trained on 29/35 incident videos, leans to incident.")
    return f"No TITAN prediction stored for {video_id}."


def get_traffic_state(video_id):
    v = _vid(video_id)
    d = TS_ROOT / v["stem"]
    if not (d / "summary.json").exists():
        return f"Traffic-state results for {video_id} are not ready yet."
    s = json.loads((d / "summary.json").read_text())
    m = s["meta"]
    lines = [f"{video_id}: {m['duration_s']:.0f} s of video, {m['n_tracks']} tracked vehicles, "
             f"scale {m['m_per_px']*100:.1f} cm/px ({m['scale_source']}), camera fit good on "
             f"{m['camera_fit_ok_frac']:.0%} of frames."]
    for r in s["directions"]:
        lines.append(
            f"Direction {r['direction']}: {r['vehicles']} vehicles, {r['road_seen_m']:.0f} m of road seen; "
            f"median speed {r['median_speed_kmh']:.0f} km/h, 85th pct {r['p85_speed_kmh']:.0f}; lowest "
            f"space-mean speed {r['min_space_mean_speed_kmh']:.0f} km/h; max density "
            f"{r['max_density_veh_km']:.0f} veh/km and max flow {r['max_flow_veh_h']:.0f} veh/h (all lanes); "
            f"congested cells {r['congested_cells']}/{r['observed_cells']}; "
            f"stopped vehicles (>=5 s) {len(r['stopped_vehicles'])}.")
    if m["warnings"]:
        lines.append("WARNINGS: " + " ".join(m["warnings"]))
    return "\n".join(lines)


def detect_incident_tool(video_id):
    v = _vid(video_id)
    d = TS_ROOT / v["stem"]
    if not (d / "trajectories.npz").exists():
        return f"Traffic-state results for {video_id} are not ready yet."
    dec, evs = detect_incident(d)
    return format_text(video_id, dec, evs)


def view_traffic_state_figure(video_id, direction):
    v = _vid(video_id)
    if direction not in ("+", "-"):
        return "Rejected: direction must be '+' or '-'."
    f = TS_ROOT / v["stem"] / f"traffic_state_{'pos' if direction == '+' else 'neg'}.png"
    if not f.exists():
        return f"No figure for {video_id} direction {direction} (too few vehicles that way)."
    img = cv2.imread(str(f))
    img = img[int(img.shape[0] * 0.035):]                  # crop the title (it holds the file name)
    return [_image_block(_jpeg_b64(img, 1400)),
            {"type": "text", "text": f"Traffic state figure, {video_id}, direction {direction}: "
             "(a) time-space trajectories coloured by speed, grey = camera view; (b) Edie speed; "
             "(c) density; (d) flow; (e) flow-density; (f) space-mean speed over time. "
             "Red = slow, blue = fast."}]


def view_video_frames(video_id, times_s):
    v = _vid(video_id)
    if not isinstance(times_s, list) or not 1 <= len(times_s) <= 4:
        return "Rejected: give 1-4 times in seconds."
    cap = cv2.VideoCapture(str(v["path"]))
    fps = cap.get(cv2.CAP_PROP_FPS)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    out = []
    for t in times_s:
        f = int(np.clip(float(t) * fps, 0, n - 1))
        cap.set(cv2.CAP_PROP_POS_FRAMES, f)
        ok, img = cap.read()
        if ok:
            out += [{"type": "text", "text": f"{video_id} frame at t={f/fps:.1f} s"},
                    _image_block(_jpeg_b64(img))]
    cap.release()
    return out or "Could not read those frames."



def view_stopped_vehicles(video_id):
    """Show each vehicle tool 1 found stopped, boxed in red on the full frame plus a 3x zoom.

    A car is ~60 px in a 640 px frame, so a bare frame does not say which object the
    detector means. This tool shows it."""
    v = _vid(video_id)
    d = TS_ROOT / v["stem"]
    if not (d / "summary.json").exists():
        return f"No traffic state yet for {video_id}."
    summ = json.loads((d / "summary.json").read_text())
    stopped = [(s.get("direction"), sv) for s in summ["directions"] for sv in s.get("stopped_vehicles", [])]
    if not stopped:
        return f"{video_id}: tool 1 found no stopped vehicles (>=5 s under 5 km/h)."
    z = np.load(d / "tracks.npz")
    det, fps = z["det"], float(z["fps"])
    cap = cv2.VideoCapture(str(v["path"]))
    out = [{"type": "text", "text": f"{video_id}: {len(stopped)} stopped vehicle(s); showing up to 3. "
            "The red box is the object the tracker followed. Decide if it is a vehicle stopped in a "
            "lane or on the shoulder, a slow queue, or a false detection (sign, barrier, shadow)."}]
    for direction, sv in stopped[:3]:
        rows = det[(det[:, 1] == sv["id"]) & (det[:, 0] >= sv["from_s"] * fps - 1)
                   & (det[:, 0] <= sv["to_s"] * fps + 1)]
        if len(rows) == 0:
            continue
        for r in (rows[len(rows) // 4], rows[3 * len(rows) // 4]):
            f, _, cx, cy, w, h = r[:6]
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(f))
            ok, img = cap.read()
            if not ok:
                continue
            H, W = img.shape[:2]
            x0, y0, x1, y1 = int(cx - w / 2), int(cy - h / 2), int(cx + w / 2), int(cy + h / 2)
            full = img.copy()
            cv2.rectangle(full, (x0, y0), (x1, y1), (0, 0, 255), 2)
            cw, ch = 160, 128
            ax = int(np.clip(cx - cw / 2, 0, W - cw)); ay = int(np.clip(cy - ch / 2, 0, H - ch))
            zoom = cv2.resize(full[ay:ay + ch, ax:ax + cw], (cw * 3, ch * 3), interpolation=cv2.INTER_CUBIC)
            out += [{"type": "text", "text": f"vehicle {sv['id']} (dir {direction}, x={sv['x_m']} m, "
                     f"stopped {sv['from_s']}-{sv['to_s']} s), frame at t={f / fps:.1f} s: full view, then 3x zoom"},
                    _image_block(_jpeg_b64(full)), _image_block(_jpeg_b64(zoom, width=480))]
    cap.release()
    return out


TOOLS = {
    "get_titan_prediction": (get_titan_prediction, {
        "description": "Ask the trained TITAN model (a trajectory transformer trained on this "
                       "dataset) for its class probabilities for a video. Held-out: TITAN did not "
                       "train on this video. Leans toward incident; not calibrated.",
        "properties": {"video_id": {"type": "string", "description": "e.g. v07"}},
    }),
    "get_traffic_state": (get_traffic_state, {
        "description": "Traffic state of the video from drone trajectories (Edie's definitions): "
                       "speeds, density, flow, congested cells, stopped vehicles, per direction. "
                       "Distances assume a 4.5 m median car.",
        "properties": {"video_id": {"type": "string"}},
    }),
    "detect_incident": (detect_incident_tool, {
        "description": "Rule-based incident detector built on kinematic-wave theory. Looks for an "
                       "obstruction (a vehicle that never moves while traffic passes it) and a "
                       "fixed queue/free-flow bottleneck. Returns a label, evidence, time, "
                       "location and delay. It cannot see what a stopped vehicle IS.",
        "properties": {"video_id": {"type": "string"}},
    }),
    "view_traffic_state_figure": (view_traffic_state_figure, {
        "description": "See the 6-panel traffic state figure (time-space diagram, speed, density, "
                       "flow maps) for one direction. Use when the numbers are ambiguous.",
        "properties": {"video_id": {"type": "string"},
                       "direction": {"type": "string", "enum": ["+", "-"]}},
    }),
    "view_video_frames": (view_video_frames, {
        "description": "See 1-4 thermal frames of the video at given times (seconds). Use to check "
                       "what a stopped vehicle is (crash, emergency truck, shoulder stop) or whether "
                       "a queue has a visible cause. Costs more than the other tools.",
        "properties": {"video_id": {"type": "string"},
                       "times_s": {"type": "array", "items": {"type": "number"}}},
    }),
    "view_stopped_vehicles": (view_stopped_vehicles, {
        "description": "See every vehicle tool 1 found stopped (>=5 s under 5 km/h), boxed in red "
                       "on the full frame plus a 3x zoom. Use this, not bare frames, to check an "
                       "obstruction: a car is only ~60 px wide, easy to miss in a full frame.",
        "properties": {"video_id": {"type": "string"}},
    }),
    "submit_decision": (None, {
        "description": "Submit the final classification. This ends the task; a person reviews it.",
        "properties": {
            "video_id": {"type": "string"},
            "label": {"type": "string", "enum": CLASSES},
            "confidence": {"type": "number", "description": "0-1"},
            "incident_time_s": {"type": "number",
                                "description": "seconds into the video; -1 if no incident"},
            "incident_location": {"type": "string",
                                  "description": "direction and x in m, or 'none'"},
            "needs_human_review": {"type": "boolean"},
            "rationale": {"type": "string", "description": "2-4 sentences citing the evidence"},
        },
    }),
}


def tool_schemas(names):
    out = []
    for n in names:
        _, spec = TOOLS[n]
        props = spec["properties"]
        out.append({"name": n, "description": spec["description"], "strict": True,
                    "input_schema": {"type": "object", "properties": props,
                                     "required": list(props), "additionalProperties": False}})
    return out


def run_tool(name, args):
    """Every failure comes back as text the model can read (lecture 10, slide 27)."""
    if name not in TOOLS or TOOLS[name][0] is None:
        return f"Error: there is no tool named {name}."
    try:
        return TOOLS[name][0](**args)
    except Exception as e:
        return f"Error: {type(e).__name__}: {e}"


# ---------------------------------------------------------------- no tool 2 (user decision, 2026-12-03)
# TITAN_NO_TOOL2=1: the agent gets no rule-based incident detector; it works from TITAN,
# the traffic state (tool 1, incl. stopped vehicles) and the images. Results go to a
# separate folder so the earlier runs stay as they were.
if os.environ.get("TITAN_NO_TOOL2") == "1":
    TOOLS.pop("detect_incident", None)
    OUT = PROJECT / "results/agent_no_tool2"
    for _old, _new in [
        ("- Start with the trained model (TITAN) and the incident detector; they are cheap.",
         "- Start with the trained model (TITAN) and the traffic state; they are cheap."),
        ("- If the detector reports an obstruction, check it with view_stopped_vehicles",
         "- If the traffic state lists a stopped vehicle, check it with view_stopped_vehicles"),
    ]:
        assert _old in SKILL and _old in SKILL_V2, _old
        SKILL, SKILL_V2 = SKILL.replace(_old, _new), SKILL_V2.replace(_old, _new)

# ---------------------------------------------------------------- no trained model (user decision, 2026-12-03)
# TITAN_NO_MODEL=1: the agent works only from the traffic-flow tools on the trajectories
# (tool 1 traffic state, tool 2 incident check) and the video images. No trained classifier.
if os.environ.get("TITAN_NO_MODEL") == "1":
    TOOLS.pop("get_titan_prediction", None)
    OUT = PROJECT / "results/agent_no_model"
    for _old, _new in [
        ("- Start with the trained model (TITAN) and the incident detector; they are cheap.",
         "- Start with the traffic state and the incident detector; they are cheap."),
        ("- TITAN was trained on 35 videos (29 incident) and leans toward INCIDENT. Its\n"
         "  probability is a held-out (leave-one-video-out) prediction, but it is not calibrated.\n", ""),
        ("uniform free flow with TITAN agreeing)", "uniform free flow in every direction)"),
    ]:
        for _name in ("SKILL", "SKILL_V2"):
            _txt = globals()[_name]
            if _old in _txt:
                globals()[_name] = _txt.replace(_old, _new)
    assert "TITAN" not in SKILL and "TITAN" not in SKILL_V2, "codebook still mentions TITAN"

# ---------------------------------------------------------------- the loop
SYSTEM_AGENT = ("You review thermal drone videos of freeways for a traffic management "
                "center. For the video you are given, decide NORMAL, CONGESTION or INCIDENT "
                "using your tools, then call submit_decision exactly once. Be efficient: "
                "look at images only when the cheaper tools leave doubt.\n\n" + SKILL)
SYSTEM_AGENT_V2 = SYSTEM_AGENT.replace(SKILL, SKILL_V2)
SYSTEM_PROMPT_ONLY = ("You review thermal drone videos of freeways. Classify the video as "
                      "normal (free flow), congestion (recurrent slow traffic, no visible cause) "
                      "or incident (crash, stopped/disabled vehicle, emergency or service "
                      "vehicle, debris). Answer by calling submit_decision.")


def _usage_add(acc, u):
    acc["in"] += u.input_tokens + (u.cache_read_input_tokens or 0) + (u.cache_creation_input_tokens or 0)
    acc["out"] += u.output_tokens


def run_episode(client, video_id, mode):
    t0 = time.time()
    usage = {"in": 0, "out": 0}
    log = []
    if mode == "prompt":
        v = _vid(video_id)
        cap = cv2.VideoCapture(str(v["path"]))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        content = [{"type": "text", "text": f"Video {video_id}: six evenly spaced frames."}]
        for f in np.linspace(0, n - 1, 6).astype(int):
            cap.set(cv2.CAP_PROP_POS_FRAMES, f)
            ok, img = cap.read()
            if ok:
                content += [{"type": "text", "text": f"t={f/fps:.1f} s"}, _image_block(_jpeg_b64(img))]
        cap.release()
        system, names = SYSTEM_PROMPT_ONLY, ["submit_decision"]
    else:
        content = (f"Classify video {video_id}. Video ids are anonymous; ignore any guess "
                   "from the id itself.")
        system = SYSTEM_AGENT_V2 if mode.endswith("_v2") else SYSTEM_AGENT
        names = [n for n in TOOLS]
    messages = [{"role": "user", "content": content}]
    tools = tool_schemas(names)
    decision = None
    for turn in range(MAX_TURNS):
        resp = client.messages.create(
            model=MODEL, max_tokens=16000, system=system, tools=tools,
            tool_choice={"type": "auto"}, output_config={"effort": EFFORT},
            messages=messages)
        _usage_add(usage, resp.usage)
        if resp.stop_reason == "refusal":
            log.append({"turn": turn, "refusal": True})
            break
        messages.append({"role": "assistant", "content": resp.content})
        calls = [b for b in resp.content if b.type == "tool_use"]
        if not calls:
            messages.append({"role": "user", "content":
                             "Please finish by calling submit_decision."})
            continue
        results = []
        for c in calls:
            if c.name == "submit_decision":
                decision = dict(c.input)
                results.append({"type": "tool_result", "tool_use_id": c.id,
                                "content": "Decision recorded."})
                continue
            out = run_tool(c.name, c.input)
            log.append({"turn": turn, "tool": c.name, "input": c.input,
                        "result": out if isinstance(out, str) else "[image content]"})
            results.append({"type": "tool_result", "tool_use_id": c.id,
                            "content": out, "is_error": isinstance(out, str) and out.startswith(("Error", "Rejected"))})
        messages.append({"role": "user", "content": results})
        if decision:
            break
    cost = usage["in"] * PRICE_IN + usage["out"] * PRICE_OUT
    return {"video_id": video_id, "mode": mode, "decision": decision, "tool_calls": log,
            "turns": turn + 1, "seconds": round(time.time() - t0, 1),
            "tokens_in": usage["in"], "tokens_out": usage["out"], "cost_usd": round(cost, 4)}


def titan_top(video_id):
    v = _vid(video_id)
    for f in TITAN_DIR.glob("fold_*/result.json"):
        r = json.loads(f.read_text())
        if r["video_name"] == v["stem"]:
            return CLASSES[int(np.argmax(r["traffic_probs"]))], float(max(r["traffic_probs"]))
    return None, 0.0


def run(mode, ids):
    client = anthropic.Anthropic()
    out_dir = OUT / mode
    out_dir.mkdir(parents=True, exist_ok=True)
    for vid in ids:
        f = out_dir / f"{vid}.json"
        if f.exists():
            continue
        if mode.startswith("hybrid"):
            lab, p = titan_top(vid)
            if p >= REVIEW_BELOW:
                rec = {"video_id": vid, "mode": mode, "reviewed": False, "seconds": 0, "cost_usd": 0,
                       "decision": {"label": lab, "confidence": p, "needs_human_review": False,
                                    "rationale": f"TITAN confident ({p:.2f}); not reviewed."}}
            else:
                agent_mode = mode.replace("hybrid", "agent")
                agent_f = OUT / agent_mode / f"{vid}.json"
                rec = (json.loads(agent_f.read_text()) if agent_f.exists()
                       else run_episode(client, vid, agent_mode))
                rec["mode"], rec["reviewed"] = mode, True
        else:
            rec = run_episode(client, vid, mode)
        f.write_text(json.dumps(rec, indent=2, default=str))
        d = rec.get("decision") or {}
        print(f"{mode} {vid}: {d.get('label')} ({d.get('confidence')}) "
              f"${rec.get('cost_usd', 0):.3f} {rec.get('seconds', 0)} s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["prompt", "agent", "hybrid", "all", "agent_v2", "hybrid_v2"], required=True)
    ap.add_argument("--videos", nargs="*", default=None)
    a = ap.parse_args()
    ids = a.videos or sorted(REG)
    modes = ["prompt", "agent", "hybrid"] if a.mode == "all" else [a.mode]
    for m in modes:
        run(m, ids)


if __name__ == "__main__":
    main()
