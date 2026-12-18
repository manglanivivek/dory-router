# dory-router

Run NVIDIA's looped LLM, Nemotron-Labs Dory 1.0 4B, with fewer loops when a question doesn't need more.

> This is an independent personal project. It is **not affiliated with, endorsed by or sponsored by NVIDIA**.

## Result

**Under an 8,192-token budget, a simple length cascade matches always-4-loops accuracy on 150 held-out test questions, using 49% of the compute.**

![Accuracy vs compute on 150 test questions](results/stage7-accuracy-vs-compute.png)

| Test (150 questions, 8K budget) | Correct | Compute | GPU hours |
|---|---|---|---|
| Always loop 1 | 126 (84.0%) | 26.5% | 7.5 |
| **Length cascade** | **137 (91.3%)** | **49.4%** | **11.3** |
| Always loop 4 | 137 (91.3%) | 100% | 16.5 |
| Oracle (perfect router, not real) | 140 (93.3%) | 31.4% | 8.0 |

- **How sure:** a paired bootstrap (10,000 resamples) puts the accuracy gap at 0.0 points, with a 95% range of −2.7 to +2.7, and compute at 41–58% of always-4.
- **The catch, at 16K tokens:** with a bigger budget, the same cascade is 1.3 points behind always-4 (range −3.3 to 0.0) at 52% compute, and plain loop 1 reaches 94%. See [the 16K re-check](#re-check-with-a-16384-token-budget).
- Every number comes from a real run on an RTX 4060 Laptop GPU, with the command that produced it.

## How it works

Dory is a *looped* model: one shared block of layers can run 1, 2, 3 or 4 times per token. You choose the loop count when the model loads. More loops cost more compute and usually give better answers, but most questions don't need them: loop 1 already solves 84% of the test set.

The router keeps Dory frozen. It starts every question at loop 1 and watches one signal: **did the answer run out of tokens?** A runaway answer is the clearest sign that loop 1 is struggling. Only then is the question redone at loop 4.

![The length cascade: run loop 1; if it hits the 8,192-token cap, abort and redo the question at loop 4](assets/cascade-flow.svg)

The same flow as a Mermaid diagram (drawn with [Archify](https://github.com/tt-a1i/archify) above; its source is [`assets/cascade-flow.archify.json`](assets/cascade-flow.archify.json)):

```mermaid
flowchart LR
    Q["Question"] --> L1["Dory, loop 1<br/>(up to 8,192 tokens)"]
    L1 -->|"finished"| A["Answer"]
    L1 -->|"hit the 8,192-token cap"| L4["Dory, loop 4<br/>(start again)"]
    L4 --> A
```

The aborted loop-1 tokens still count as compute. A text classifier that guessed difficulty from the question itself was also tried; it added nothing (see [Router](#router)).

## Reproduce

| Step | Command | Needs GPU? |
|---|---|---|
| Run Dory on all 650 questions to make the labels | `python scripts/run_labels.py` | yes, about 114 h |
| Baselines | `python scripts/baselines.py` | no |
| Tune and test the router | `python scripts/train_router.py` | no, about 10 s |
| Evaluation, ranges and chart | `python scripts/evaluate.py` | no, under a minute |
| 16K-budget re-check | `python scripts/recheck_budget.py` | yes, about 6.4 h |

Every number above is saved in `results/`. The model's answers (`runs/`) are too large to commit, so the no-GPU steps need a local labels run first. The sections below explain each step.

## Quick start (development)

Windows, Python 3.10+:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e ".[dev,eval]"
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

## Router

Every router runs loop 1 by default and decides when to **escalate**, meaning send a question to a higher loop count. Two signals are tried, alone and together:

- **Text:** a small classifier (TF-IDF word patterns + question length → logistic regression) reads the question and estimates the chance that loop 1 is not enough. Unsolved questions count as "not enough". Questions above a threshold go straight to the higher loop count.
- **Length cascade:** run loop 1. If its answer reaches N tokens, stop it and redo the question at the higher loop count. The aborted loop-1 tokens still count as compute.

**Tuning never touches test.** Each router's settings (escalation loop, threshold, N) are chosen by 5-fold cross-validation on the 500 train+val questions. The rule is to take the cheapest setting whose estimated accuracy stays within 1 percentage point of always-4. That 1-point target was set in `[router]` in `config/default.toml` before test was scored. Train/val answers above a question's label were never run (early-stop), so for tuning only they are assumed correct, with the same length as the label answer. Test is scored once, with real answers.

**Command:** `python scripts/train_router.py` (about 10 s, no GPU). Results are in [`results/stage6-router.json`](results/stage6-router.json).

| Router (test) | Correct | Accuracy | Compute | GPU hours | Escalated |
|---|---|---|---|---|---|
| **Length cascade** | **137/150** | **91.3%** | **49.4%** | **11.3** | 21 |
| Text + cascade | 137/150 | 91.3% | 50.5% | 11.4 | 23 |
| Text only | 135/150 | 90.0% | 82.6% | 14.4 | 100 |
| Always loop 4 | 137/150 | 91.3% | 100% | 16.5 | – |
| Always loop 1 | 126/150 | 84.0% | 26.5% | 7.5 | – |
| Oracle | 140/150 | 93.3% | 31.4% | 8.0 | – |

- **The length cascade matches always-4 on test (137/150) with 49.4% of its compute**, about 51% less, and about 32% fewer GPU hours. The rule it settled on is simple: run loop 1, and redo the question at loop 4 only when loop 1 hits the 8,192-token cap.
- **The text signal adds nothing.** On its own it is close to always-3 in both accuracy and cost (cross-validated AUC 0.71). Combined with the cascade, it only escalated 2 more questions, with no extra correct answers.
- **Why the cascade works:** most loop-1 failures are runaway answers. On train+val, 90 of the 109 loop-1 failures were cut off at the token cap, and running out of budget is a visible signal.

**Limits:**
- The result is tied to the **8,192-token budget**. The cap is what turns a runaway answer into a signal, so a different budget would change both the cap and the savings.
- An escalated question is answered twice (loop 1 until the cap, then loop 4), so its wait is longer than always-4's. That's 21 of 150 test questions; total GPU time still falls. GPU hours for aborted answers are estimated in proportion to tokens.
- "Same accuracy" means the same count on 150 questions. Stage 7 adds confidence ranges and a 16K-budget re-check.
- 7 test questions were right at some loop count but wrong at a higher one, so "more loops never hurts", which the tuning estimate assumes, is only roughly true.

## Evaluation

**Command:** `python scripts/evaluate.py` (under a minute, no GPU). Results are in [`results/stage7-eval.json`](results/stage7-eval.json).

The headline and chart are at the top of this README.

### How sure is that?

A **paired bootstrap** resamples the 150 test questions 10,000 times (seed 0). Both routers are scored on the same resampled questions each time, and the middle 95% of the results gives the range.

| Cascade vs always-4 (8K budget) | Observed | 95% range |
|---|---|---|
| Accuracy gap | 0.0 points | −2.7 to +2.7 |
| Compute | 49.4% | 41.0% to 58.0% |
| GPU time | 68.5% | 59.8% to 77.4% |

- **The saving is solid:** even at the pessimistic end, the cascade uses 58% of always-4's compute.
- **"Same accuracy" means no measurable loss, not proven equal.** Each router gets 2 questions right that the other misses. 150 questions rule out a gap larger than about ±3 points.

### Per dataset (8K budget)

Compute is relative to always-4 on that dataset.

| Dataset | Always-1 | Cascade | Always-4 |
|---|---|---|---|
| GSM8K (30) | 27, 24.5% | 29, 35.5% | 29 |
| MATH-500 (90) | 73, 26.5% | 79, 54.6% | 79 |
| HumanEval (30) | 26, 28.5% | 29, 46.6% | 29 |

### Where the cascade misses (13 of 150)

| Why | Count |
|---|---|
| Cut off at every loop count (7 MATH-500, HumanEval/32) | 8 |
| Wrong at every loop count | 2 |
| Loop 1 finished early but wrong, so no escalation (loop 4 would have been right) | 2 |
| Escalated, but loop 4 was cut off (loop 3 would have been right) | 1 |

The per-question list, with the correct answer for each, is in `cascade_failures_8k` in the results file. 10 of the 13 could not be fixed by any loop count under this budget.

### Re-check with a 16,384-token budget

The cascade relies on the token cap, so the cap matters. The 33 test answers that were cut off at 8K (21 at loop 1, 12 at loop 4) were re-run with a 16,384-token cap, using the same seed and sampling. **Command:** `python scripts/recheck_budget.py` (6.4 GPU hours), then `python scripts/evaluate.py`.

| Test, 16K budget | Correct | Compute | Gap vs always-4 (95% range) |
|---|---|---|---|
| Always-1 | 141 (94.0%) | 26.8% | – |
| Always-4 | 145 (96.7%) | 100% | – |
| **Cascade, Stage 6 setting** (loop 1 gives up at 8K, loop 4 gets 16K) | 143 (95.3%) | 52.2% | −1.3 points (−3.3 to 0.0) |
| Cascade, loop 1 also gets 16K | 142 (94.7%) | 33.0% | −2.0 points (−4.7 to 0.0) |

- **Most cut-offs were unfinished, not wrong:** 23 of the 33 re-runs are now correct, and 6 still hit 16K.
- **At 16K, the cascade is slightly behind always-4.** Always-4 is never wrong where the cascade is right. The ranges reach 0, so 150 questions cannot confirm a loss, but "same accuracy" holds only under the 8K budget.
- **With more room, loop 1 alone gets close:** 94% at about a quarter of the compute. Much of loop 4's edge at 8K came from loop 1 running out of tokens.
- **Not perfectly repeatable:** 30 of 33 re-runs began with the same 2,000 characters as the original run. The other 3 took a different path despite the same seed.

**Limits:**
- Only the test questions were re-run at 16K, so the router was not re-tuned for that budget.
- 150 test questions: one question is 0.7 points.

## Project stages

| Stage | What | Status |
|---|---|---|
| 0 | Repo scaffold and config | done |
| 1 | llama.cpp + Dory setup, smoke test | done |
| 2 | Client and loop control | done |
| 3 | Datasets and graders | done |
| 4 | Label generation and splits | done |
| 5 | Baselines | done |
| 6 | Router | done |
| 7 | Evaluation | done |
| 8 | Packaging | done |

## Model and licences

- **Code in this repo:** MIT. See [LICENSE](LICENSE).
- **Model weights are not included and never will be.** Get them from NVIDIA:
  - GGUF (used here, Q5_K_M): <https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-GGUF>
  - BF16: <https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16>
- The weights are released under the **OpenMDW License 1.1**. Read the model card for its terms.
