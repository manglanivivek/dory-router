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
| 1 | llama.cpp + Dory setup, smoke test | done |
| 2 | Client and loop control | done |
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

Run settings (in `config/default.toml`): reasoning on, temperature 1.0 / top_p 0.95 as on the model card, a fixed per-question seed for reproducibility, `max_tokens` 4096 with a 8192-token context, and `per_loop` KV cache. The server only listens on localhost (it has no authentication).

Verify the model download against the model card's hash:
```powershell
(Get-FileHash D:\Models\NVIDIA-Nemotron-Labs-Dory1.0-4B-Q5_K_M.gguf -Algorithm SHA256).Hash
# 96080BE49FFD67B916018B7BDEF8C484762576FB52780E10AB98AC4978A660E0
```

## Model and licences

- **Code in this repo:** MIT. See [LICENSE](LICENSE).
- **Model weights are not included and never will be.** Get them from NVIDIA:
  - GGUF (used here, Q5_K_M): <https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-GGUF>
  - BF16: <https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16>
- The weights are released under the **OpenMDW License 1.1**. Read the model card for its terms.
