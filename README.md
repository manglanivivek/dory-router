# dory-router

An adaptive loop-count router for NVIDIA's looped LLM, Nemotron-Labs Dory 1.0 4B.

> **Status: work in progress.** No results yet. Every number in this README will come from a real run, along with the command that produced it.

> This is an independent personal project. It is **not affiliated with, endorsed by or sponsored by NVIDIA**.

## The idea

Dory is a *looped* model: one shared block of layers can run 1, 2, 3 or 4 times per token. You choose the loop count at inference time. More loops cost more compute and usually give better answers. Not every question needs 4 loops, though.

dory-router keeps Dory frozen and trains a tiny classifier that predicts, for each query, the **cheapest loop count that still answers correctly**. The goal is to measure whether this can match always-4-loops accuracy with less compute. Whether it can is an open question until we have the data.

## Project stages

| Stage | What | Status |
|---|---|---|
| 0 | Repo scaffold and config | done |
| 1 | llama.cpp + Dory setup, smoke test | todo |
| 2 | Client and loop control | todo |
| 3 | Datasets and graders | todo |
| 4 | Label generation and splits | todo |
| 5 | Baselines | todo |
| 6 | Router | todo |
| 7 | Evaluation | todo |
| 8 | Packaging | todo |

## Quick start (development)

Windows, Python 3.10+:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
pytest
```

Settings such as the model path, server port and loop counts live in [`config/default.toml`](config/default.toml).

## Model and licences

- **Code in this repo:** MIT. See [LICENSE](LICENSE).
- **Model weights are not included and never will be.** Get them from NVIDIA:
  - GGUF (used here, Q5_K_M): <https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-GGUF>
  - BF16: <https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16>
- The weights are released under the **OpenMDW License 1.1**. Read the model card for its terms.
