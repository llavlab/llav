# Legacy: llav v0.4 research snapshot (unmaintained)

This folder keeps the serving and evaluation utilities from the November 2026 v0.4 research preview. They are kept for
reference and for anyone who linked to them. They are **not** the supported way to run llav.

**Use these instead:**
- the open **llav 4B** decision model: <https://huggingface.co/llavapp/llav-4b>
- **llavRAG** (engine, CLI and MCP server built on llav 4B): <https://github.com/llavlab/llavrag>
- **llav Pro** (managed API for our larger decision model, waitlist): <https://llav.app>

## What is here

| path | what |
|---|---|
| `serve/mlx/llav_backend.py` | Apple-silicon (MLX) judge server: one or more cross-encoder members, optional prefilter cascade, optional Platt map (`--calib`) |
| `serve/nvidia/server.py` | NVIDIA (PyTorch / transformers) judge server; `Dockerfile` and `requirements.txt` next to it |
| `serve/nvidia/handler.py` | Hugging Face Inference Endpoints custom handler |
| `serve/*/calib-llav-0.4.json` | Platt parameters of the v0.4 research checkpoints (not for llav 4B, which ships its own `calib.json`) |
| `eval/calib-eval.py`, `eval/fit-calib.py`, `eval/selective-eval.py` | pure-Python utilities: Brier / log-loss / ECE, temperature and Platt fitting, selective-prediction tables over per-question score dumps |

All servers accept the same JSON request as the llav decision API (`POST /v1/decisions`):

```json
{"state": "{\"original_question\": \"Who directed Forrest Gump?\"}",
 "questions": {"c1": {"type": "noul",
                      "instructions": {"candidate_title": "Robert Zemeckis",
                                       "candidate_passage": "Robert Zemeckis directed Forrest Gump."}}}}
```

Each answer carries `prob` (after the Platt map, if one is configured), `prob_raw`, a request-relative `rank_score` and `platt_mapped` (whether a Platt file is loaded).

## Status and compatibility

- The v0.4 checkpoints these files were written for were never published on Hugging Face; llav 4B is the first llav
  model with released weights.
- The servers use the same prompt, yes/no readout and `calib.json` layout (`round0` / `rounds` / `general`) as llav 4B.
  To try one with llav 4B, run it in single-model mode with the `v1` evidence format and pass the model's own
  `calib.json`. For example: `LLAV_ROUND0=/path/to/llav-4b LLAV_CALIB=/path/to/llav-4b/calib.json LLAV_API_KEY=change-me python serve/nvidia/server.py`.
  This combination has not been re-validated. llavRAG is the tested path.
- The NVIDIA server requires `LLAV_ROUND0` and `LLAV_API_KEY`, and every request must send `Authorization: Bearer <LLAV_API_KEY>`
  (or `X-API-Key`). The MLX server checks the same headers when `LLAV_API_KEY` is set. Put either behind your own gateway.
- The training and benchmark scripts of the v0.4 preview are not part of this repository. The evaluation of the open
  model is described in the paper (<https://llav.app/llavrag#paper>).

Licence: Apache-2.0 (see `../LICENSE`).
