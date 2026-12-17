# NME-small (Neural Mod Engine)

Had some ideas around verifier-gated, idle-sleep LoRA self-editing for Qwen2.5-Coder-14B on a single 16 GB GPU. Wanted to see if a local model could actually update its own weights without forgetting everything. Here's what worked, what didn't, and the code if anyone with bigger hardware wants to poke at it.

## Architecture

```mermaid
flowchart LR
    A["Wake: repo / API task<br/>visible tests + code"] --> B["Solve with frozen 4-bit<br/>Qwen2.5-Coder-14B + LoRA"]
    B --> C["Verify: real pytest"]
    C -->|fail, retry with feedback| B
    C -->|pass| D["Log episode: prompt + diff"]
    D --> E["Context-distilled sleep pair<br/>strip API source + visible tests"]
    E --> F["Idle-sleep tune<br/>task + replay + anchor"]
    F --> G{"Edit + promotion gate<br/>dev/probation + retention"}
    G -->|reject| R["Rollback / keep active"]
    G -->|accept| H["Promote + hot-swap adapter"]
    H --> A
    R --> A
```

The core is in `nme/hybrid_backbone.py` (4-bit frozen backbone, chunked loss, LoRA grow/prune/rollback), `nme/hybrid_nme.py` (edit and promotion gates), and `nme/idle_sleep.py` (episode log, adapter store, `IdleSleepRunner`).

What keeps it inside 16 GB VRAM:

- Qwen2.5-Coder-14B-Instruct loads in 4-bit NF4 at roughly 10 GB, and the trainable LoRA adapters on the attention/MLP projections are 17.2M params at rank 4. Growth (rank 2→4) is zero-init and function-preserving; pruning (rank 4→3) applies a scale correction.
- The causal-LM loss is computed and backpropagated in sequence chunks with gradient checkpointing, so the full `[batch, seq, vocab]` tensor for ~3k-token repo prompts never exists at once.
- Task and retention passes run one after another with separate backwards, so both activation graphs aren't held at the same time. Peak measured VRAM was 12.0–14.2 GB across the committed runs on a 16 GB card.

## Results & figures

Caveats first: small locked sets (32 synthetic / 8 repo-slice / 6 repo-API tasks), wide bootstrap intervals, and a single seed everywhere except the repo-API run, which has three. The 32-task leaderboard tests the mechanics, not real-world generalization: its verified stream targets are basically identical to the reference solutions, and the no-training retrieval/retry baseline scores higher (87.5% vs 78.1%). The real-world and repo-API runs are a better test of whether the loop actually holds up.

### 1. 32-task continual benchmark (184 hidden pytest checks)

| Policy | Locked pass | Score | Checks | Capability | QA style loss |
|---|---|---|---|---|---|
| Frozen zero-shot | 40.6% (13/32) | .8688 | .8750 | 46/48 | 2.609 |
| Retrieval + retry (frozen, no training) | 87.5% (28/32) | .9580 | .9620 | 46/48 | 2.609 |
| Static sequential LoRA | 34.4% (11/32) | .7205 | .8036 | 46/48 | 2.598 |
| Static joint LoRA | 59.4% (19/32) | .8866 | .8859 | 46/48 | 2.541 |
| Static joint + Replay/Anchor | 34.4% (11/32) | .7866 | .7989 | 46/48 | 1.318 |
| Stage-wise + Replay/Anchor, ungated | 75.0% (24/32) | .9223 | .9293 | 48/48 | 1.727 |
| **NME sleep distillation** | **78.1% (25/32)** | **.9411** | **.9457** | **48/48** | **1.579** |

- Replay/anchor on joint SFT hurts (59.4% → 34.4%). Keeping the same replay/anchor but switching to stage-wise verified-data scheduling jumps to 75.0% (+40.6pp [+18.8, +59.4]); most of the gain comes from the stage-wise schedule.
- Gates, rollback and grow/prune take it to 78.1% (+3.1pp [−9.4, +15.6], not significant). The gate rejected 3 edits and never had to roll back a promotion, so its safety value is untested here. The capability probe (48/48 vs 46/48 frozen) is at ceiling and too coarse to show a retention difference.
- "QA style loss" is the loss on 12 held-out open-ended Q&A items. It mostly tracks answer-style alignment with the replay bank, not retained capability: the lowest value belongs to Static joint + Replay/Anchor, which ties for the lowest locked pass rate.
- NME beats frozen, and the gain is statistically significant on pass, score, and checks; it does not beat retrieval/retry (−9.4pp [−21.9, +3.1] pass).

### 2. Real-world calibration (8 locked repo-slice tasks, 42 checks): nothing promoted

Real multi-function slices from `nme/` with injected faults and real pytest. Static joint hurts; the idle loop rejects every tune and keeps `v0`.

| Policy | Locked pass | Score | Checks |
|---|---|---|---|
| Frozen v0 | 25.0% (2/8) | .8146 | 34/42 |
| Static joint LoRA | 12.5% (1/8) | .7021 | 30/42 |
| **Idle sleep loop** (0/8 tunes promoted) | **25.0% (2/8)** | **.8146** | **34/42** |

Static joint loses 11.25pp of score vs frozen (−.1125 [−.200, −.008]); NME holds `v0`. No positive update was found on these slices, and no regression was accepted. This is not a stress test of the gate, though: the base model already reproduces the verified repairs (pre-tune loss .0007–.005), so the 8-step tunes barely move the adapter and none of the 8 candidates changed a new-stage dev check.

### 3. Repo-API promotion via context distillation (6 locked tasks, 24 hidden checks, 3 seeds)

The model has never seen the repo's own `nme.idle_sleep` API. Wake prompts include the API source + visible tests; sleep pairs strip both and stub the function body, so the adapter has to learn the API rather than copy it out of the prompt. There are two stages: A (episode log, 3 verified pairs) and B (adapter store, 3–4 verified pairs).

The locked prompts also omit the API source, so frozen `v0` is answering blind and its 3/24 is expected. The baseline that matters is the frozen model with the API source in its prompt: it passes all 24 checks, and no adapter here matches it.

Locked hidden checks, same recipe on seeds 0–2 (the seed only changes tune sampling and bootstrap resampling; the tasks, greedy solves and frozen evaluation are identical):

| Policy | Stage A | Stage B | Total | Tasks | Capability | Cap. NLL |
|---|---|---|---|---|---|---|
| Frozen v0, no API (blind) | 3/12 | 0/12 | 3/24 | 0/6 | 46/48 | .0640 |
| NME seed 0 (promoted on stage A) | 8/12 | 0/12 | 8/24 | 2/6 | 47/48 | .0248 |
| NME seed 1 (promoted on stage B) | 6/12 | 12/12 | 18/24 | 4/6 | 48/48 | .0086 |
| NME seed 2 (promoted on stage B) | 3/12 | 12/12 | 15/24 | 3/6 | 47/48 | .0984 |
| **NME, seeds 0–2 pooled** | **17/36** | **24/36** | **41/72** | **9/18** | | |
| Frozen v0 + API source in prompt (upper bound) | 12/12 | 12/12 | 24/24 | 6/6 | 46/48 | .0640 |

- **Stage B generalizes well.** Every first stage-B tune took new dev from 0/8 to 8/8 (3/3 seeds), and in both runs where a stage-B adapter was promoted it passes all 12 locked stage-B checks.
- **Stage A overfits its 3 examples.** Training loss on the three verified pairs falls below 1e-3 in every tune, but only 1 of 6 stage-A tunes improved dev (5/8 → 8/8, seed 0); the other five left it at 5/8 or below and were rejected. Stage A is promoted in 1 of 3 runs, so the result reported from seed 0 alone (2/6 tasks, 8/24 checks) was the low end of the range, not typical.
- **The two stages still interfere.** With a stage-A adapter active (seed 0), the stage-B tune that fixed new dev (0/8 → 8/8) broke old dev (8/8 → 5/8) and the old-stage guard rejected it; stage B was only promoted in the runs where stage A had not been. No run ends with both stages learned. On seed 2 the guard also rejected one stage-B tune from `v0` (old dev 5/8 → 4/8) before the retry was promoted.
- Per-seed locked deltas vs frozen (task-level bootstrap): checks +.208 [0.000, +.417], +.625 [+.458, +.833], +.500 [+.292, +.708]; pass +.333 [0.000, +.667], +.667 [+.333, +1.000], +.500 [+.167, +.833]. Totals over the three runs: 11 tunes, 3 promotions, 8 edit rejections, 0 rollbacks.
- Three seeds on 6 tasks is still descriptive, not a significance claim.

The per-seed summaries are in `results/repo_api_seeds/seed{0,1,2}/` (seed 0 is the same run as `results/repo_api/qwen25_coder_14b/`), the in-context baseline in `results/repo_api_seeds/frozen_api_context/`, and `scripts/repo_api_seed_report.py` prints the per-attempt table from them.

### 4. Context-budget baseline (same 6 locked tasks, 24 hidden checks)

Does the adapter beat simply putting the API source in the prompt? This section uses the seed-0 adapter (`v1`, promoted on stage A). `scripts/repo_api_context_budget.py` re-evaluates frozen `v0` and the promoted `v1` with a fraction of the stage's API excerpt (about 1,200 tokens) in the prompt, head-truncated by token count. Greedy decoding, no retries, single run.

| API source in prompt | Frozen v0 | NME v1 adapter |
|---|---|---|
| 0% (the section 3 protocol) | 0/6 tasks, 3/24 checks | 2/6, 8/24 |
| 25% (~300 tokens) | 2/6, 10/24 | 0/6, 6/24 |
| 50% (~600 tokens) | 5/6, 21/24 | 3/6, 14/24 |
| 75% (~900 tokens) | 6/6, 24/24 | 3/6, 17/24 |
| 100% (~1,200 tokens) | 6/6, 24/24 | 4/6, 17/24 |

- The frozen model with the full API in context solves everything. The adapter without the API (2/6) is no better than frozen with a quarter of the API (2/6) and clearly worse than frozen with half of it (−.500 pass [−.833, −.167], task-level bootstrap).
- The adapter makes in-context use worse: with the API in the prompt it trails frozen at every budget, including on stage A, the stage it was trained on (2/3 tasks vs 3/3). The promotion gate cannot see this, because it only evaluates prompts without the API.
- So on this suite the weight edit only wins when almost none of the API fits in the prompt, and the suite is too small (6 tasks) to say more than that. The budget sweep was only run for the seed-0 adapter; the stronger seed-1 and seed-2 adapters (18/24 and 15/24 without the API) still trail frozen with the full API (24/24), but were not evaluated with the API in their prompts.

| | |
|---|---|
| ![Locked performance on the 32-task benchmark](figures/fig1_suite_leaderboard.png) | ![Ablation decomposition and probes](figures/fig2_ablation_decomposition.png) |
| ![Backward transfer and final locked pass by family](figures/fig3_gate_bwt.png) | ![Real-world calibration and repo-API adaptation over three seeds](figures/fig4_realworld.png) |

Charts are generated from the committed `results/**/summary.json` files by `scripts/make_figures.py`; plotted values are in `figures/manifest.json`.

## Quickstart

```bash
# install (Python 3.11+; uv)
uv sync --dev --extra figures --extra hybrid
# torch wheel: use your platform's build; ROCm example below, matching CUDA/CPU wheel otherwise
uv pip install --python .venv/bin/python \
  --index-url https://repo.amd.com/rocm/whl/gfx120X-all/ "torch==2.9.1+rocm7.13.0"
.venv/bin/hf download Qwen/Qwen2.5-Coder-14B-Instruct   # ~30 GB, only needed for 14B runs

# tests + figures (figures read committed summaries; no GPU needed)
.venv/bin/python -m pytest -q
.venv/bin/python scripts/make_figures.py

# idle-sleep runner
.venv/bin/python scripts/idle_sleep_runner.py status
.venv/bin/python scripts/idle_sleep_runner.py log-episode \
  --realworld-task-id <task_id> --solution-file fixed.py
.venv/bin/python scripts/idle_sleep_runner.py run-once --dry-run
.venv/bin/python scripts/idle_sleep_runner.py run-once      # only runs when the GPU is idle

# local OpenAI-compatible server (hot-swaps the adapter named in active.json)
.venv/bin/python scripts/idle_sleep_server.py \
  --state-dir results/idle_sleep/state --episodes results/idle_sleep/episodes.jsonl --port 8765
curl -s http://127.0.0.1:8765/health
```

The benchmark drivers are `scripts/hybrid_continual_experiment.py`, `hybrid_realworld_experiment.py`, `hybrid_ablation_replay_anchor.py`, `hybrid_ablation_stagewise.py` and `repo_api_experiment.py`; each writes a `summary.json` in the shape `make_figures.py` reads.

## What's next & contributing

This is a proof of concept, not something you'd run every day. Getting it there would take serious engineering effort. A few concrete gaps:

- Episode extraction is tied to the fixed repo slices and synthetic families. Real use needs a generic git-diff + test-runner extractor that works on any repository.
- `/v1/repair` is just a local HTTP endpoint. Editor and agent hooks that feed real failures in and surface verified diffs are still missing.
- Stage A of the repo-API run memorises its three verified pairs without generalising, and no run keeps both stages. More varied training pairs per API fact (for example self-generated practice tasks that pass real pytest) are the obvious thing to try.
- Everything here is single-session. Longer runs with repeated promotions, rollbacks, retention drift and a growing replay log haven't been tested.
- Everything ran on one 14B model and one card. 32B+ backbones, longer streams on 24–80 GB GPUs, and multi-seed runs beyond the three repo-API seeds are untested.

If you want to poke at it, issues and PRs are welcome. Small reproducible changes with a `summary.json` artifact are easiest to review. MIT licensed.
