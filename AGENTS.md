# AGENTS.md — rules for every AI agent in this repo (Claude, Codex/GPT, Gemini, ...)

Read this first, every session. Then read the plan and your line's status file:
- Plan: `~/Documents/AI infra/PLAN.md`
- Status: `~/Documents/AI infra/status/<line>.md` (kernels / deploy / research)
- Host access details: `~/Documents/AI infra/private/ACCESS.md`
These live outside the repo on purpose: this repo is PUBLIC. Never copy plan, research ideas, resume or personal info into the repo.

## What this repo is
Hand-written CUDA operators (`src/<op>/`, each with a bench) and edge deployment on a Jetson AGX Orin with TensorRT (`src/vla/` SmolVLA, `src/act/`). Machines: Mac (editing), Quest HPC (A100/H100, Slurm), Orin (JetPack 5.1.2, CUDA 11.4, TensorRT 8.5, sm_87).

## Hard rules
1. **No Slurm job without the user's explicit yes, every time.** Show the exact `srun`/`sbatch`/`salloc` command, wait for approval. Each re-run is asked again.
2. **Quest login nodes stay light.** No `find /`, no recursive `du`/`grep` over `/` or `/projects`, no model loading / torch inference / big installs there (even CPU-only). Compiling one file is OK. Clean up leftover processes after an interrupted command. Use `COPYFILE_DISABLE=1 tar` when sending files to remote.
3. **Never `pip install` into the shared Quest conda env** (`aiIfa`). Ask before downloading models/datasets.
4. **Commits: no AI attribution.** No `Co-Authored-By`, no "Generated with" lines. The user pushes, and runs anything needing sudo (`jetson_clocks`, `ncu` on Orin). One exception: the learning-site agent pushes its own `site/`-only commits to `main` itself, following `~/Documents/AI infra/private/site/SITE.md` (never `--force`; if the commits to be pushed touch anything outside `site/`, it stops and the user pushes).
5. **New scripts / tools / APIs: explain first and get an OK.** Prefer the user's own C++ TensorRT code over new frameworks.
6. **Never enter credentials** of any kind.
7. **Write only your own status file** (`status/<line>.md`) when you finish a step. `PLAN.md` is edited only by the user or the weekly planning session.

## Working style
- Reply in concise Chinese. Refer to the user as they/them.
- The user is learning: they write the main code, you explain and review. When explaining an algorithm: problem in one sentence → pseudocode → diagram → small worked example with numbers → real code (say where each new variable comes from). Mark every claim as **measured** (timing, ptxas, ncu) or **inferred**.
- "继续" while studying means "explain more", not "start new work".
- Benchmarks on Orin need locked clocks (user runs `sudo nvpmodel -m 0 && sudo jetson_clocks`). Report results as a table.
- Notes for the learning site: results table + ①②③ (what changed / why / number) + animation; no log-style content (dates, commit ids, "first draft").

## Sync workflow (Mac is the hub)
All agents run on the Mac; code is edited only in the Mac worktree, never directly on Orin/Quest.
1. **Test uncommitted work remotely** by copying the source tree to a per-line scratch dir, then build/run there:
   ```bash
   # <line> = kernels | deploy | research ; run from the worktree root
   rsync -a --delete --exclude .git --exclude '/build-*/' --exclude '/build/' ./ orin:scratch/<line>/
   ssh -o BatchMode=yes orin 'bash -lc "cd ~/scratch/<line> && export PATH=/usr/local/cuda/bin:\$PATH && cmake -S . -B build-orin -DCMAKE_CUDA_ARCHITECTURES=87 -DCMAKE_BUILD_TYPE=Release && cmake --build build-orin --target <target> -j6"'
   # Quest: same with host `quest` and ~/scratch/<line>; GPU runs need an approved srun
   ```
   Engines/ONNX (`build-onnx/`) and data (`data/`) stay in `~/edge_inference/ai_infra/` on Orin and are gitignored — don't copy them. Run test binaries from there, e.g. `cd ~/edge_inference/ai_infra && ~/scratch/deploy/build-orin/vla_infer build-onnx/vla/prefix_fp16nr.engine build-onnx/vla/denoise_fp16.engine data/vla`.
2. **When it passes:** commit in the worktree (no AI attribution) → merge into `main` on the Mac → the user pushes.
3. **Update remotes:** `ssh orin 'cd ~/edge_inference/ai_infra && git pull --ff-only'` and `ssh quest 'cd ~/tensorrt_infer && git pull --ff-only'`. Never commit on Orin/Quest; if `pull --ff-only` fails, stop and tell the user.
4. **Read-only checks** (nvidia-smi, logs, `ls`) can be run over ssh directly.
5. After finishing a step, update your own `~/Documents/AI infra/status/<line>.md`.

## Build
- Orin: `export PATH=/usr/local/cuda/bin:$PATH; nvcc -O3 -std=c++17 -arch=sm_87 -o build-orin/<x>_bench src/<x>/<x>_bench.cu` (or CMake in `build-orin/`, `-DCMAKE_CUDA_ARCHITECTURES=87`).
- Quest compile check: `source scripts/env_quest.sh` then `nvcc -arch=sm_80 ...`.
