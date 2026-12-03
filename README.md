# Agentic incident detection from thermal drone video: local dashboard

A local web dashboard for the 35 DARTS thermal drone videos (CGN 6933 AI for Mobility final project).

For each video it shows:

- the time-space and flow-density diagrams;
- tool 1, the traffic state (Edie's density, flow and speed);
- tool 2, the incident check (obstruction, fixed bottleneck, time, place, delay);
- an instant k / q / v query over any time window and stretch of road;
- a Claude agent (Opus 5.5) that answers questions using the tools and the video frames.

## Run

```
pip install -r requirements.txt
set ANTHROPIC_API_KEY=...        (Windows; or export on Linux/macOS)
python -m dashboard.app          # http://127.0.0.1:8050  (PORT=... to change)
```

The API key is read from the environment only. It is never written to a file or sent to the browser. Do not commit it.

## Data

- `results/traffic_state/<video>/`: tool 1 output per video (tracks, trajectories, Edie grids, camera motion, figures). This is enough for the diagrams, the queries, tool 2 and the agent's traffic tools.
- The videos (2 GB) are not in the repo. To enable the video player and the agent's frame views, put them in `data/master/videos/darts_35/<label>/<file>.MP4`. `agent/registry.json` lists the anonymous IDs v01–v35.
- `best_detector.pt`: the fine-tuned YOLOv9t thermal detector (mAP@50 0.970), used by `traffic_state` to re-run tracking on new videos.

## Layout

- `traffic_state/`: tool 1 (`tool.py`, `edie.py`, `geometry.py`, `tracks.py`) and tool 2 (`incident.py`)
- `agent/`: harness (tools, agent loop) and the codebook skills v1 and v2
- `dashboard/`: Flask app, query and figure helpers, single-page UI
- `evaluate_all.py`, `results/comparison*`: the 35-video comparison, with and without TITAN (ablation)
