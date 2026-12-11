# dory-router

An adaptive loop-count router for NVIDIA's looped LLM, Nemotron-Labs Dory 1.0 4B.

> **Status: work in progress.** Labels and baselines are done; the router is next. Every number in this README will come from a real run, along with the command that produced it.

> This is an independent personal project. It is **not affiliated with, endorsed by or sponsored by NVIDIA**.

## The idea

Dory is a *looped* model: one shared block of layers can run 1, 2, 3 or 4 times per token. You choose the loop count at inference time. More loops cost more compute and usually give better answers. Not every question needs 4 loops, though.

dory-router keeps Dory frozen and trains a tiny classifier that predicts, for each query, the **cheapest loop count that still answers correctly**. The goal is to measure whether this can match always-4-loops accuracy with less compute. Whether it can is an open question until we have the data.

## Project stages

| Stage | What | Status |
|---|---|---|
| 0 | Repo scaffold and config | done |
| 1 | llama.cpp + Dory setup, smoke test | done |
| 2 | Client and loop control | done |
| 3 | Datasets and graders | done |
| 4 | Label generation and splits | done |
| 5 | Baselines | done |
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

## Building a Dory-capable llama.cpp on Windows (CUDA)

Stock llama.cpp cannot load Dory yet: a winget build (b12843) fails with `unknown model architecture: 'dory'`. Support is in the still-open PR [ggml-org/llama.cpp#30306](https://github.com/ggml-org/llama.cpp/pull/30306). This repo builds the exact fork commit pinned by NVIDIA's model card. NVIDIA documents only Linux and macOS builds; the steps below are what worked on Windows 11.

**Tested with:** VS 2022 Build Tools 17.14 (MSVC 19.44), CUDA Toolkit 13.5, CMake 4.4, RTX 4060 Laptop GPU (compute capability 8.9), driver 617.42.

1. Install the toolchain (VS Build Tools first, so CUDA can integrate with it):
   ```powershell
   winget install Microsoft.VisualStudio.2022.BuildTools --override "--wait --passive --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended"
   winget install Nvidia.CUDA
   winget install Kitware.CMake
   ```
2. Fetch the pinned commit into `third_party/llama.cpp` (git-ignored):
   ```powershell
   mkdir third_party\llama.cpp; cd third_party\llama.cpp
   git init
   git remote add origin https://github.com/brianchmielNV/llama.cpp.git
   git fetch --depth 1 origin 98a74c97ea09ac72f6ceda1559808fc0a2f447ce
   git checkout --detach FETCH_HEAD
   ```
3. Configure and build only `llama-server`. Set `CMAKE_CUDA_ARCHITECTURES` to your GPU's compute capability (89 = RTX 40 series):
   ```powershell
   cmake -S . -B build -G "Visual Studio 17 2022" -A x64 -DGGML_CUDA=ON -DGGML_CUDA_GRAPHS=ON -DGGML_NATIVE=OFF -DCMAKE_CUDA_ARCHITECTURES=89 -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_USE_PREBUILT_UI=OFF
   cmake --build build --config Release --target llama-server -j 8
   ```
4. Check it sees the GPU:
   ```powershell
   .\build\bin\Release\llama-server.exe --list-devices
   ```

**Windows Smart App Control** blocks unsigned executables, including a llama-server you compile yourself, and it has no per-app exception. If it is enforcing, launching the server fails with "An Application Control policy has blocked this file". Your options are to turn Smart App Control off or to build inside WSL2 instead.

## Running Dory

Once llama.cpp is built and `config/default.toml` points at your model:

```powershell
python scripts/ask.py "What is 17*23?" --loops 1 2 3 4   # one question at each loop count
python scripts/smoke_test.py                              # VRAM + speed per loop count and KV mode
```

`ask.py` restarts llama-server automatically for each loop count (the loop count is fixed when the model loads) and prints the answer, output/reasoning tokens, latency and mean token log-probability.

Run settings (in `config/default.toml`): reasoning on, temperature 1.0 / top_p 0.95 as on the model card, a fixed per-question seed for reproducibility, `max_tokens` 8192 with a 12288-token context, and `per_loop` KV cache. The server only listens on localhost (it has no authentication).

Verify the model download against the model card's hash:
```powershell
(Get-FileHash D:\Models\NVIDIA-Nemotron-Labs-Dory1.0-4B-Q5_K_M.gguf -Algorithm SHA256).Hash
# 96080BE49FFD67B916018B7BDEF8C484762576FB52780E10AB98AC4978A660E0
```

## Datasets and graders

| Dataset | Source (pinned commit, SHA-256 checked on download) | Size | How an answer is graded |
|---|---|---|---|
| GSM8K | [openai/grade-school-math](https://github.com/openai/grade-school-math) test set | 1319 | Last `\boxed{}` (or last number) equals the gold number exactly |
| MATH-500 | [HuggingFaceH4/MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500) | 500 | `\boxed{}` answer matches after LaTeX normalisation, with a guarded SymPy fallback for equivalent forms |
| HumanEval | [openai/human-eval](https://github.com/openai/human-eval) | 164 | The function passes the official tests |

Any answer cut off at `max_tokens` counts as wrong.

The datasets are downloaded into `data/raw/` (git-ignored) and never committed. Subsets are prefixes of one fixed shuffle (MATH-500 is balanced across difficulty levels), so a bigger subset always contains the smaller one.

**HumanEval runs model-written code.** Each program runs in a separate Python process with:
- isolated mode and a throwaway working directory;
- a minimal environment, so tokens and other secrets in your shell are not visible;
- network calls disabled;
- a 10 s timeout that kills the whole process tree.

A test only passes if the program reaches the end of the tests, so code that calls `sys.exit(0)` early fails. This limits damage but is **not a real sandbox**, so only run it on a machine you're fine taking that risk on.

Checks behind the graders:
- every gold answer grades as correct (GSM8K 1319/1319, MATH-500 500/500);
- all 164 canonical HumanEval solutions pass;
- a `return None` stub passes none.

### Pilot: 10 questions per dataset at every loop count

Command: `python scripts/pilot.py --n 10`. Results are in [`results/stage3-pilot.json`](results/stage3-pilot.json).

| Dataset | Loop 1 | Loop 2 | Loop 3 | Loop 4 | Mean time per answer (loop 1 → 4) |
|---|---|---|---|---|---|
| GSM8K | 10/10 | 9/10 | 9/10 | 9/10 | 138 s → 336 s |
| MATH-500 | 7/10 | 10/10 | 10/10 | 10/10 | 191 s → 420 s |
| HumanEval | 10/10 | 10/10 | 10/10 | 10/10 | 185 s → 438 s |

- **The one GSM8K miss** at loops 2–4 was an answer cut off at 8192 tokens.
- **Two of the three MATH-500 misses** at loop 1 were cut off. The first try with `max_tokens` 4096 cut off 13 of 27 loop-1 answers, which is why the limit is 8192.
- **These are 30 questions, so they show cost, not accuracy.** Running all four loop counts costs about 16–21 minutes per question on an RTX 4060 Laptop GPU.

## Labels and splits

Each question's **label** is the cheapest loop count that answered it correctly. A question that was wrong at every loop count is **unsolved**.

**Splits.** 650 questions, fixed once with a seed and saved in [`results/stage4-splits.json`](results/stage4-splits.json) before any training:
- 400 train, 100 val, 150 test;
- each split is 60% MATH-500 (balanced across its 5 levels), 20% GSM8K and 20% HumanEval.

**How the labels were made:**
- **Train/val** questions ran loop 1 → 4 and stopped at the first correct answer, which is enough to know the label.
- **Test** questions ran at all four loop counts, so baselines can be measured honestly.
- The 120 Stage 3 pilot answers were reused, since they used the same settings.

**Command:** `python scripts/run_labels.py --reuse runs/pilot/pilot.jsonl` (later restarts drop `--reuse`). Results are in [`results/stage4-labels.json`](results/stage4-labels.json).

| Split | Loop 1 | Loop 2 | Loop 3 | Loop 4 | Unsolved |
|---|---|---|---|---|---|
| Train (400) | 312 | 17 | 12 | 5 | 54 |
| Val (100) | 79 | 4 | 1 | 4 | 12 |
| Test (150) | 126 | 9 | 2 | 3 | 10 |

- **Cost:** 1,372 answers, 113.9 GPU hours on an RTX 4060 Laptop GPU.
- **Cut-offs:** 338 answers (25%) hit the 8,192-token limit and count as wrong. Every claim in this project holds only under that token budget.
- **Loop 1 is enough for most questions:** 78% of train and 84% of test. That makes "always loop 1" a strong baseline, and only 34 training questions need loops 2–4.

**Laptop-friendly runs.** The run works in 5-hour blocks with 1-hour rests, and pauses whenever the GPU reaches 83 °C until it cools to 70 °C. These settings live under `[pacing]` in `config/default.toml`. The GPU temperature is saved with every answer; it averaged 78 °C, and the highest reading taken before an answer was 82 °C. The run is resumable, so it survived a Windows Update restart without losing any finished answers.

## Baselines

These are the reference routers the real router has to beat. They are scored on the 150 test questions, using the saved answers at every loop count, so no model calls are needed.

**Compute** = loop count × output tokens: the shared block runs once per loop for every generated token. Cut-off answers count with all the tokens they used. It's shown as a share of always-4.

**Command:** `python scripts/baselines.py`. Results, including a per-dataset breakdown, are in [`results/stage5-baselines.json`](results/stage5-baselines.json).

| Router | Correct | Accuracy | Compute | GPU hours | Cut-offs |
|---|---|---|---|---|---|
| Always loop 1 | 126/150 | 84.0% | 26.5% | 7.5 | 21 |
| Always loop 2 | 131/150 | 87.3% | 51.0% | 10.5 | 16 |
| Always loop 3 | 134/150 | 89.3% | 76.8% | 13.4 | 14 |
| Always loop 4 | 137/150 | 91.3% | 100% | 16.5 | 12 |
| Random (expected) | 132/150 | 88.0% | 63.6% | 12.0 | 15.8 |
| Oracle (perfect router) | 140/150 | 93.3% | 31.4% | 8.0 | 9 |

- **More loops do help:** 11 more questions right at loop 4 than at loop 1.
- **A perfect router would beat always-4 with about a third of the compute.** That's an upper bound, not a result; the real router comes in Stage 6.
- **Higher loop counts get cut off less often** (21 → 12), so the 8,192-token cap does not unfairly penalise loop 4 here.
- **150 questions is a small test set:** one question is 0.7 percentage points.

## Model and licences

- **Code in this repo:** MIT. See [LICENSE](LICENSE).
- **Model weights are not included and never will be.** Get them from NVIDIA:
  - GGUF (used here, Q5_K_M): <https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-GGUF>
  - BF16: <https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16>
- The weights are released under the **OpenMDW License 1.1**. Read the model card for its terms.
