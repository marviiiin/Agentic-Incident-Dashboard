# Skill: classify a drone traffic video as NORMAL, CONGESTION or INCIDENT

Use this when deciding the label of one thermal drone video of a freeway.

## The three labels (DARTS codebook)
- **INCIDENT**: something abnormal occupies the road or shoulder: a crash, a disabled
  or stopped vehicle, a Road Ranger / police / tow truck attending, debris. Traffic may
  still flow freely past it, or be queued behind it. Most incident clips are filmed
  while the event is present, but the drone may be filming the queue upstream of it.
- **CONGESTION**: recurrent slow traffic (rush hour) with no visible cause: slow or
  stop-and-go on all lanes, vehicles start again after stopping.
- **NORMAL**: free flow, nothing abnormal.

## Traffic-flow reasoning (Laval, Traffic Flow Theory, Ex. 2.1 and Ch. 3)
1. A vehicle that never moves while it is in view, while other vehicles in the same
   direction keep passing it, is an **obstruction**. Queued cars move off again; an
   obstruction does not. This is the strongest incident evidence.
2. A blocked lane is a fixed bottleneck with capacity (n-1)Q. Upstream: queue (slow,
   dense). Downstream: free flow (fast, light). A queue/free-flow split that stays at
   one place is an **active bottleneck**. Ordinary congestion is slow on both sides, and
   its boundaries are waves that travel upstream at about 15-20 km/h.
3. A long, slow queue with nothing visible ahead can be EITHER recurrent congestion OR
   the queue behind an incident out of view. Do not call it an incident without
   evidence; say it needs a person if the evidence is split.
4. Rubbernecking: the opposite direction slowing near a stopped vehicle supports incident.

## How to use the tools
- Start with the trained model (TITAN) and the incident detector; they are cheap.
- Use the figure or the video frames only when the cues disagree or the evidence is
  weak. Video frames are the ground truth for "is that vehicle really stopped, and is it
  a crash / emergency vehicle / truck on the shoulder?".
- If the detector reports an obstruction, check it with view_stopped_vehicles (the
  vehicle boxed and zoomed) before agreeing or overruling. Do not overrule it from bare
  frames: a stopped car is small and easy to miss in a full frame.
- Report the label, a confidence, when and where the incident evidence was seen, and
  whether a person should check it.

## Known traps
- TITAN was trained on 35 videos (29 incident) and leans toward INCIDENT. Its
  probability is a held-out (leave-one-video-out) prediction, but it is not calibrated.
- Distances come from assuming the median car is 4.5 m; speeds can be ~10% off.
- The drone sees only ~30-60 m of road at a time and moves; "first seen" is when the
  evidence came into view, not when the incident began.
- A vehicle stopped on the shoulder is still an incident in this codebook.
