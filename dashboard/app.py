"""Agentic incident detection dashboard: traffic state + incident check + query + Claude agent.

Runs on this machine only (127.0.0.1), so the Claude API key stays in the
ANTHROPIC_API_KEY environment variable and never reaches a browser.

    python -m dashboard.app            # then open http://127.0.0.1:8050
"""
import json
import os
import subprocess
import threading
import time
import uuid
from pathlib import Path

if not os.environ.get("ANTHROPIC_API_KEY") and os.name == "nt":
    # a Windows *User* variable is not visible to shells opened before it was set
    try:
        k = subprocess.run(["powershell", "-NoProfile", "-c",
                            '[Environment]::GetEnvironmentVariable("ANTHROPIC_API_KEY","User")'],
                           capture_output=True, text=True, timeout=20).stdout.strip()
        if k:
            os.environ["ANTHROPIC_API_KEY"] = k
    except Exception:
        pass

os.environ["TITAN_NO_MODEL"] = "1"     # agentic only: traffic-flow tools + video, no trained model

from flask import Flask, Response, jsonify, request, send_file, abort

from agent import harness as H
from dashboard.query import query, query_text, extent
from dashboard.figures import two_panel

ROOT = Path(__file__).resolve().parent.parent
app = Flask(__name__, static_folder=str(Path(__file__).parent / "static"), static_url_path="/static")
app.json.sort_keys = False
CHATS = {}          # chat id -> list of API messages (kept in memory, this machine only)

# ------------------------------------------------------------------ agent tools
QUERY_SPEC = {
    "description": "Edie density (veh/km), flow (veh/h, all lanes) and space-mean speed (km/h) "
                   "over a time-space region of one direction, from tool 1's 5 s x 10 m cells, "
                   "plus the slowest and densest cell in it. Use -1 for any bound to mean 'no "
                   "limit'. Only cells the drone saw for at least half their area count; the "
                   "view moves, so not every x is seen at every t.",
    "properties": {"video_id": {"type": "string"},
                   "direction": {"type": "string", "enum": ["+", "-"]},
                   "t_from_s": {"type": "number"}, "t_to_s": {"type": "number"},
                   "x_from_m": {"type": "number"}, "x_to_m": {"type": "number"}},
}
TOOLS = {n: spec for n, spec in H.TOOLS.items() if n != "submit_decision"}
TOOLS["query_traffic_state"] = (query_text, QUERY_SPEC)

SYSTEM_CHAT = (
    "You help a traffic engineer at a traffic management center understand one thermal "
    "drone video of a freeway. Answer the question with your tools: query_traffic_state for "
    "density, flow and speed over a time or road range; get_traffic_state for the overview; "
    "detect_incident for traffic-flow evidence of an incident (obstruction, fixed bottleneck, delay); "
    "view_stopped_vehicles and view_video_frames to look at the video itself. Give numbers with "
    "units, say which tool they came from, and keep the answer short (3-6 sentences or a "
    "small table). Say plainly when the data cannot answer the question.\n\n" + H.SKILL_V2)


def _schemas():
    out = []
    for n, (_, spec) in TOOLS.items():
        props = spec["properties"]
        out.append({"name": n, "description": spec["description"], "strict": True,
                    "input_schema": {"type": "object", "properties": props,
                                     "required": list(props), "additionalProperties": False}})
    return out


def _run_tool(name, args):
    if name not in TOOLS:
        return f"Error: there is no tool named {name}."
    try:
        return TOOLS[name][0](**args)
    except Exception as e:
        return f"Error: {type(e).__name__}: {e}"


def _images(out):
    """Pull images out of a tool result so the page can show what the agent looked at."""
    if isinstance(out, str):
        return []
    return [b["source"]["data"] for b in out if b.get("type") == "image"][:4]


def _summary(out):
    if isinstance(out, str):
        return out
    return " ".join(b["text"] for b in out if b.get("type") == "text") or "[images]"


def _sse(ev, data):
    return f"event: {ev}\ndata: {json.dumps(data)}\n\n"


def _client():
    import anthropic
    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise RuntimeError("ANTHROPIC_API_KEY is not set on this machine.")
    return anthropic.Anthropic()


def chat_stream(chat_id, video_id, question):
    """Agent loop for a free-text question. Yields server-sent events as it works."""
    try:
        client = _client()
    except Exception as e:
        yield _sse("error", {"message": str(e)})
        return
    msgs = CHATS.setdefault(chat_id, [])
    msgs.append({"role": "user", "content": f"[Video {video_id}] {question}"})
    t0 = time.time()
    for turn in range(H.MAX_TURNS):
        try:
            resp = client.messages.create(
                model=H.MODEL, max_tokens=8000, system=SYSTEM_CHAT, tools=_schemas(),
                output_config={"effort": H.EFFORT}, messages=msgs)
        except Exception as e:
            yield _sse("error", {"message": f"{type(e).__name__}: {e}"})
            msgs.pop()
            return
        msgs.append({"role": "assistant", "content": resp.content})
        calls = [b for b in resp.content if b.type == "tool_use"]
        for b in resp.content:
            if b.type == "text" and b.text.strip() and calls:
                yield _sse("thought", {"text": b.text})
        if not calls:
            text = "\n".join(b.text for b in resp.content if b.type == "text")
            yield _sse("answer", {"text": text, "seconds": round(time.time() - t0, 1),
                                  "turns": turn + 1})
            return
        results = []
        for c in calls:
            yield _sse("tool", {"name": c.name, "input": c.input})
            out = _run_tool(c.name, c.input)
            yield _sse("tool_result", {"name": c.name, "text": _summary(out)[:1500],
                                       "images": _images(out)})
            results.append({"type": "tool_result", "tool_use_id": c.id, "content": out,
                            "is_error": isinstance(out, str) and out.startswith(("Error", "Rejected"))})
        msgs.append({"role": "user", "content": results})
    yield _sse("error", {"message": "The agent used its turn limit without answering."})


def review_stream(video_id):
    """Full agent review (same harness and codebook v2 as the evaluation, no trained model)."""
    yield _sse("tool", {"name": "agent review", "input": {"video_id": video_id, "codebook": "v2"}})
    try:
        r = H.run_episode(_client(), video_id, "agent_v2")
    except Exception as e:
        yield _sse("error", {"message": f"{type(e).__name__}: {e}"})
        return
    for c in r["tool_calls"]:
        yield _sse("tool", {"name": c.get("tool", "?"), "input": c.get("input", {})})
        yield _sse("tool_result", {"name": c.get("tool", "?"), "text": str(c.get("result", ""))[:1500],
                                   "images": []})
    d = r["decision"] or {}
    text = (f"**Decision: {str(d.get('label', 'none')).upper()}** (confidence {d.get('confidence')})\n\n"
            f"{d.get('rationale', '')}\n\n"
            f"Incident time: {d.get('incident_time_s')} s · location: {d.get('incident_location')} · "
            f"needs a person: {'yes' if d.get('needs_human_review') else 'no'}")
    yield _sse("answer", {"text": text, "seconds": r["seconds"], "turns": r["turns"]})


# ------------------------------------------------------------------ routes
@app.get("/")
def index():
    return send_file(Path(__file__).parent / "static" / "index.html")


@app.get("/api/videos")
def videos():
    out = []
    for vid, v in sorted(H.REG.items()):
        out.append({"id": vid, "name": v["stem"], "label": v["label"],
                    "ready": (H.TS_ROOT / v["stem"] / "summary.json").exists()})
    return jsonify(out)


@app.get("/api/video/<vid>")
def video_info(vid):
    if vid not in H.REG:
        abort(404)
    v = H.REG[vid]
    d = H.TS_ROOT / v["stem"]
    figs = [f"traffic_state_{t}.png" for t in ("neg", "pos") if (d / f"edie_grid_{t}.npz").exists()]
    return jsonify({"id": vid, "name": v["stem"], "label": v["label"], "traffic_state": H.get_traffic_state(vid),
                    "incident": H.detect_incident_tool(vid),
                    "figures": [f"/figure/{vid}/{n}" for n in figs],
                    "extent": extent(vid)})


@app.get("/figure/<vid>/<name>")
def figure(vid, name):
    """Time-space + flow-density only (the dashboard's two-panel figure)."""
    tag = {"traffic_state_pos.png": "+", "traffic_state_neg.png": "-"}.get(name)
    d = H.TS_ROOT / H.REG[vid]["stem"] if vid in H.REG else None
    if tag is None or d is None or not (d / f"edie_grid_{'pos' if tag == '+' else 'neg'}.npz").exists():
        abort(404)
    return send_file(two_panel(d, tag), max_age=0)


@app.get("/media/<vid>")
def media(vid):
    if vid not in H.REG:
        abort(404)
    return send_file(H.REG[vid]["path"], mimetype="video/mp4", conditional=True)


@app.post("/api/query")
def api_query():
    a = request.get_json(force=True)
    try:
        r = query(a["video_id"], a["direction"], float(a["t_from"]), float(a["t_to"]),
                  float(a["x_from"]), float(a["x_to"]))
    except (ValueError, KeyError) as e:
        return jsonify({"error": str(e)}), 400
    return jsonify(r)


@app.post("/api/ask")
def api_ask():
    a = request.get_json(force=True)
    chat_id = a.get("chat_id") or uuid.uuid4().hex
    gen = chat_stream(chat_id, a["video_id"], a["question"])
    return Response(gen, mimetype="text/event-stream", headers={"X-Chat-Id": chat_id,
                                                                "Cache-Control": "no-cache"})


@app.post("/api/review")
def api_review():
    a = request.get_json(force=True)
    return Response(review_stream(a["video_id"]), mimetype="text/event-stream",
                    headers={"Cache-Control": "no-cache"})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8050))
    print(f"Agentic dashboard: http://127.0.0.1:{port}   (API key "
          f"{'found' if os.environ.get('ANTHROPIC_API_KEY') else 'NOT found: agent disabled'})")
    app.run(host="127.0.0.1", port=port, threaded=True, debug=False)
