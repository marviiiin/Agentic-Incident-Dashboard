# Skill: classify a drone traffic video as NORMAL, CONGESTION or INCIDENT

Use this when deciding the label of one thermal drone video of a freeway.

## The three labels (DARTS codebook, v2: event-level labels)
- **INCIDENT**: the clip was filmed during an incident on this stretch of freeway. The
  label belongs to the EVENT, not to what is visible: DARTS incident clips include the
  queue upstream of the scene, the recovery downstream of it, and segments of the same
  recording where the scene itself is out of view. A visible obstruction (crash, stopped
  vehicle, Road Ranger / police / tow truck, debris) is the strongest evidence, but its
  absence does not make a clip normal or congestion.
- **CONGESTION**: recurrent slow traffic (rush hour) with no incident, typically slow or
  stop-and-go over the whole view, with waves that travel upstream at about 15-20 km/h.
- **NORMAL**: free flow with no incident nearby.

## Base rates (from the dataset documentation)
Most clips in this collection were flown because an incident was reported: about 5 in 6
are INCIDENT, 1 in 12 CONGESTION and 1 in 12 NORMAL. Call NORMAL or CONGESTION only on
positive evidence for them (e.g. a wave pattern typical of recurrent congestion, or
uniform free flow with TITAN agreeing), and say a person should check when unsure.

## Traffic-flow reasoning (Laval, Traffic Flow Theory, Ex. 2.1 and Ch. 3)
1. A vehicle that never moves while it is in view, while other vehicles in the same
   direction keep passing it, is an **obstruction**. Queued cars move off again; an
   obstruction does not. This is the strongest incident evidence.
2. A blocked lane is a fixed bottleneck with capacity (n-1)Q. Upstream: queue (slow,
   dense). Downstream: free flow (fast, light). A queue/free-flow split that stays at
   one place is an **active bottleneck**. Ordinary congestion is slow on both sides, and
   its boundaries are waves that travel upstream at about 15-20 km/h.
3. A long, slow queue with nothing visible ahead can be EITHER recurrent congestion OR
   the queue behind an incident out of view. With the base rates above, the incident
   queue is the more likely explanation unless the pattern is clearly recurrent.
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
