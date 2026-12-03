| Method | n | Accuracy | Macro F1 | Incident F1 | Cost (35 videos) | Time / video |
|---|---|---|---|---|---|---|
| Majority class | 35 | 0.829 | 0.302 | 0.906 | $0 | - |
| Tools 1 + 2 only (no LLM) | 35 | 0.143 | 0.149 | 0.118 | $0 | - |
| Claude, prompt only (6 frames) | 35 | 0.114 | 0.087 | 0.171 | $0.84 | 7 s LLM |
| Agent: codebook v1 + tools 1, 2 + images | 35 | 0.229 | 0.238 | 0.188 | $2.02 | 11 s LLM |
| Agent: codebook v2 (post-hoc) | 35 | 0.457 | 0.241 | 0.612 | $2.98 | 12 s LLM |

Video processing (detector + tracking + camera + Edie) averages 327 s per video on an RTX 5060 laptop GPU; every method except prompt-only depends on it (TITAN uses the same detector + tracker).