| Method | n | Accuracy | Macro F1 | Incident F1 | Cost (35 videos) | Time / video |
|---|---|---|---|---|---|---|
| Majority class | 35 | 0.829 | 0.302 | 0.906 | $0 | - |
| TITAN (LOVO) | 35 | 0.686 | 0.502 | 0.824 | $0 | - |
| Traffic-flow tools (no LLM) | 35 | 0.143 | 0.149 | 0.118 | $0 | - |
| Claude, prompt only (6 frames) | 35 | 0.114 | 0.087 | 0.171 | $0.84 | 7 s LLM |
| Claude agent + skill + tools | 35 | 0.257 | 0.262 | 0.242 | $2.96 | 12 s LLM |
| TITAN first, agent reviews unsure | 35 | 0.286 | 0.245 | 0.378 | $2.11 | 9 s LLM |
| Agent, codebook v2 (post-hoc) | 35 | 0.857 | 0.717 | 0.912 | $3.23 | 14 s LLM |
| TITAN first + agent v2 (post-hoc) | 35 | 0.800 | 0.565 | 0.909 | $2.35 | 10 s LLM |

Video processing (detector + tracking + camera + Edie) averages 327 s per video on an RTX 5060 laptop GPU; every method except prompt-only depends on it (TITAN uses the same detector + tracker).