# NME-small (Neural Mod Engine)

Had some ideas around verifier-gated, idle-sleep LoRA self-editing for Qwen2.5-Coder-14B on a single 16 GB GPU. Wanted to see if a local model could actually update its own weights without forgetting everything. Here's what worked, what didn't, and the code if anyone with bigger hardware wants to poke at it.

| | |
|---|---|
| ![Locked performance on the 32-task benchmark](figures/fig1_suite_leaderboard.png) | ![Ablation decomposition and probes](figures/fig2_ablation_decomposition.png) |
| ![Backward transfer and final locked pass by family](figures/fig3_gate_bwt.png) | ![Real-world calibration and repo-API adaptation over three seeds](figures/fig4_realworld.png) |

Charts are generated from the committed `results/**/summary.json` files by `scripts/make_figures.py`; plotted values are in `figures/manifest.json`.

## How it works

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

The core is in `nme/hybrid_backbone.py` (4-bit frozen backbone, chunked loss, LoRA grow/prune/rollback), `nme/hybrid_nme.py` (edit and promotion gates), and `nme/idle_sleep.py` (episode log, adapter store, `IdleSleepRunner`). Since v0.3, `--stage-isolation route` trains each stage's LoRA rank block on the frozen base and `nme/adapter_routing.py` picks one stage's blocks per prompt (frozen base for general prompts).

What keeps it inside 16 GB VRAM:

- Qwen2.5-Coder-14B-Instruct loads in 4-bit NF4 at roughly 10 GB, and the trainable LoRA adapters on the attention/MLP projections are 17.2M params at rank 4. Growth (rank 2→4) is zero-init and function-preserving; pruning (rank 4→3) applies a scale correction.
- The causal-LM loss is computed and backpropagated in sequence chunks with gradient checkpointing, so the full `[batch, seq, vocab]` tensor for ~3k-token repo prompts never exists at once.
- Task and retention passes run one after another with separate backwards, so both activation graphs aren't held at the same time. Peak measured VRAM stayed at or below 14.2 GB across the committed runs on a 16 GB card.

## Status

Small locked sets and few seeds throughout: these numbers describe what happened, they are not significance claims. Repo-API rows lead with per-attempt rates (how often a tune improved the stage's dev checks), because promoted and locked scores depend on how many attempts the gate got. Full write-ups: [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md).

| Experiment | Headline | Write-up |
|---|---|---|
| 32-task continual benchmark (184 hidden checks) | NME 25/32 locked vs 13/32 frozen, but retrieval + retry without training gets 28/32 | [§1](docs/EXPERIMENTS.md#1-32-task-continual-benchmark-184-hidden-pytest-checks) |
| Real repo slices (8 tasks) | 0/8 tunes promoted, `v0` kept (2/8); static joint LoRA falls to 1/8 | [§2](docs/EXPERIMENTS.md#2-real-world-calibration-8-locked-repo-slice-tasks-42-checks-nothing-promoted) |
| Repo-API, 2 stages, 3 seeds | Stage B improved dev on 3/3 first tunes, stage A on 1/6; 41/72 locked over 3 seeds; frozen scores 3/24 per seed blind and 24/24 with the API source in its prompt | [§3–4](docs/EXPERIMENTS.md#3-repo-api-promotion-via-context-distillation-6-locked-tasks-24-hidden-checks-3-seeds) |
| Guarded baseline: pinned verifier, HumanEval guard | Stage A improved dev on 1/11 tunes, stage B on 5/5; 50/72 locked; HumanEval 104/120 (frozen 102) | [§6](docs/EXPERIMENTS.md#6-pinned-verifier-and-a-three-seed-guarded-baseline) |
| Stage-A variation practice | Stage A improved core dev on 5/8 tunes vs 1/14 without; stage B stacked on it 19/36, total 42/72 | [§7](docs/EXPERIMENTS.md#7-diversifying-the-stage-a-pairs-and-the-cost-of-stacking-stage-b) |
| **v0.3** stacking-tax ablation (A/B/C) | Stage B tuned from the frozen base passes 60/64 new-dev checks over 8 tunes, against 42/64 stacked on stage A with its pairs replayed (53/64 without); stacked candidates keep at most 7.4/12 stage-A locked on average (`v1` alone: 9/12) | [§8](docs/EXPERIMENTS.md#8-where-the-stacking-cost-comes-from-abc-ablation) |
| **v0.3** per-stage blocks + router (`--stage-isolation route`) | Stage A is §7's tune unchanged; every stage-B tune promoted on the first try (3/3), with new dev 17/24 checks against 23/32 for §7's stacked tunes, so dev shows no stage-B gain. Locked: stage A keeps its adapter's 9/12 in every seed, stage B 31/36 against 19/36 stacked on the same pairs (one candidate per seed; §8's 8-candidate means are 11.5 vs 9.0/12), **58/72** in all (§6 50/72, §7 42/72). HumanEval prompts were all routed to the frozen base; with the blocks forced on, the audit is 103–104/120 (frozen 105) | [§9](docs/EXPERIMENTS.md#9-summed-blocks-interfere-routing-each-prompt-to-its-stages-block-keeps-both) |
| **v0.4, in progress** Qwen2.5-Coder-7B frozen baseline, 100%-context doc guard | Blind, frozen 7B passes 7/24 locked checks (14B 3/24); with the API source in its prompt 21/24 (14B 24/24) and 37/40 on the new doc-guard tasks, the guard's reference; HumanEval 69/80 (14B 69/80). Repetition penalty pinned to 1.0: the checkpoint's default 1.1 makes it rewrite the starter code's import line, and the blind doc-guard tasks fall from 19/40 to 0/40 | [§10–11](docs/EXPERIMENTS.md#10-a-100-context-doc-following-guard) |
| **v0.4, in progress** routed LoRA on 7B (`--stage-isolation route`, 3 seeds) | Stage A improved dev on 2 of 11 tunes (the frozen 7B already passes 18/24) and promoted 1; stage B improved on 2 of 6, both promoted on the first try. Locked 39/72 against 21/72 frozen (14B routed: 58/72 from 9/72); seed 1 reaches 21/24 without the API, the frozen score with it. The doc guard would have blocked 5 of 17 candidates, all already rejected by the dev gates, and missed one stage-B block that cut API-in-prompt locked from 12/12 to 8/12. HumanEval unchanged (all probes routed to the frozen base) | [§12](docs/EXPERIMENTS.md#12-routed-lora-on-7b-three-seeds) |
| **v0.4, in progress** KV-cache cartridges behind the router (`--mechanism kv_cartridge`, no weight updates, 3 seeds) | One Attention-Matching cartridge per stage (352 keys per layer and KV head, the size of the rank-4 LoRA) improved dev on all 6 attempts (5 distinct cartridges). Locked without the API: 61/72 (routed LoRA 39/72, frozen 21/72); with both stages kept this equals the frozen model with the API in its prompt. With the API also in the prompt it breaks one stage-B task in every seed (17/24 against 21/24), so it fails the pre-registered doc-reading criterion; no doc-guard task covers that task, and the guard blocked one stage-A cartridge. HumanEval unchanged; 28–34 min per seed. KL training at lr 2e-2 made the cartridges worse | [§13](docs/EXPERIMENTS.md#13-kv-cache-cartridges-behind-the-stage-router-no-weight-updates) |
| **v0.4, in progress** stacking tax of summed LoRA blocks on 7B (step 3, Phase 0: `--stage-isolation grow_mask`, 4 × 4 crossed attempts, 3 seeds) | Per attempt, stage A improved dev on 2 of 12 tunes (the frozen 7B already passes 18/24) and stage B on 5 of 12 summed with stage A. The pre-registered test, which reads the tax in NLL, finds none in either direction. On held-out tasks the stage-A blocks do not beat the frozen model (24.9 against 26 of 40 checks), though summing still costs them 2.3 checks [0.4, 4.6]; summing costs stage B nothing measurable (NLL tax 0.0002 [−0.024, 0.018]; 11.4 → 10.8 of 24 checks). Of the rule's two options (stop, or repeat on 14B) we stopped, so the disjoint sparse arms (`--mechanism sparse`, built and tested on the CPU only) were not run. In the runs' own gates none of the five stage-B candidates that improved dev survived the sum (four failed the stage-A dev gate). The summed blocks scored 31.5/40 on the doc guard (stage-A blocks alone 33.8, frozen 37) | [§14](docs/EXPERIMENTS.md#14-summed-lora-blocks-on-7b-no-stacking-tax-by-the-pre-registered-test-sparse-runs-not-started) |
| **v0.4, in progress** a renamed stage-A API as stage C (step 4: `--stage-c`, `--supersede`, routed LoRA and cartridges) | Whether new names override old ones is **inconclusive**: with the new document in its prompt the frozen 7B, and LoRA seed 1, verified only 2 of 4 training solutions, and the registered plan needs 3; 3 of the 6 runs were made. Per attempt, descriptively, on stage-C dev without the document (frozen 6/24): LoRA 8–11 over 6 attempts, one cartridge 24. All drop the old `.verified`, but 35 of the 36 LoRA answers read a raw field instead or as well; seed 1 also writes the new `.is_replayable` in 13 of 24 answers, seed 0 never. The new doc guard blocked 4 of the 6 LoRA candidates (the cartridge passed). Both stage-A carriers measured (LoRA seed 1, cartridge seed 0) leave a residue for `.verified` by the plan's log-probability margin, and no way of evicting it was free. Serving old prompts from the frozen model costs 4 (LoRA) and 8 (cartridge) of 40 stage-A checks without the document, and 0 and 3 with it. Serving them from the stage-C carrier costs 16 (LoRA, refused by the doc guard) and 26 (cartridge) without it, and 19 and 0 with it | [§15](docs/EXPERIMENTS.md#15-a-renamed-api-as-stage-c-override-inconclusive-eviction-only-at-a-cost) |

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

# harder retention probe (HumanEval, MIT) + gate stress test; both opt-in, GPU needed
.venv/bin/python scripts/fetch_humaneval.py                 # -> data/humaneval/ (git-ignored, sha256-pinned)
.venv/bin/python scripts/repo_api_experiment.py --coding-probe 40 --out results/repo_api_probe/summary.json
.venv/bin/python scripts/gate_stress.py \
  --adapter results/repo_api_probe/idle_sleep_state/adapters/v1.pt \
  --episodes results/repo_api_probe/sleep_episodes.jsonl

# local OpenAI-compatible server (hot-swaps the adapter named in active.json)
.venv/bin/python scripts/idle_sleep_server.py \
  --state-dir results/idle_sleep/state --episodes results/idle_sleep/episodes.jsonl --port 8765
curl -s http://127.0.0.1:8765/health
```

The benchmark drivers are `scripts/hybrid_continual_experiment.py`, `hybrid_realworld_experiment.py`, `hybrid_ablation_replay_anchor.py`, `hybrid_ablation_stagewise.py` and `repo_api_experiment.py`; each writes a `summary.json` in the shape `make_figures.py` reads. The repo-API flags are described in the [driver flags reference](docs/EXPERIMENTS.md#driver-flags-reference) (retention guard, pinned verifier, practice) and in [flags added in v0.3](docs/EXPERIMENTS.md#flags-added-in-v03) (stage isolation and routing, candidate diagnostics), and every committed run stores its settings in its `summary.json` under `config`.

## Docs

- [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md): the full experiment log. The 14B hybrid-backbone milestones carried over from the parent research repository, NME-small sections 1–7, and v0.3. New experiments go here.
- [docs/ARCHIVE.md](docs/ARCHIVE.md): the parent repository's history before the 14B backbone (prototype network and editor, game ladder, infrastructure, full file listing), kept unchanged.

## What's next & contributing

Next milestone: fast-iteration head-to-head tests on Qwen2.5-Coder-7B-Instruct, against the same deterministic verifier and HumanEval guard, of continual-learning mechanisms that are less explored than LoRA stacking: KV-cache cartridges, disjoint sparse updates, and targeted unlearning for refactored APIs.

This is a proof of concept, not something you'd run every day. Open gaps: episode extraction only works on the fixed repo slices and synthetic families (real use needs a generic git-diff + test-runner extractor), `/v1/repair` has no editor or agent hooks yet, stage-A practice exercises sit close to the held-out tasks, routing has only been tested on two stages with disjoint APIs (and it hides the blocks from the HumanEval guard by design), everything is single-session, and everything ran on one 14B model on one card. The longer list is at the end of [Part 2 of the experiment log](docs/EXPERIMENTS.md#open-gaps-before-v03).

If you want to poke at it, issues and PRs are welcome. Small reproducible changes with a `summary.json` artifact are easiest to review. MIT licensed.
