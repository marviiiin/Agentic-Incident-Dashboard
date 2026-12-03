"""Traffic state diagrams from thermal drone video.

Video -> detections + tracks (the trained detector, best_detector.pt)
      -> camera-motion-compensated road coordinates (meters, seconds)
      -> time-space diagram + Edie's generalized q, k, v on a time-space grid
      -> fundamental-diagram scatter

Entry point for people and for an agent: traffic_state.tool.build_traffic_state_diagram
"""
