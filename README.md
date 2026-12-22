# NME-small (Neural Mod Engine)

A research log, now complete: verifier-gated, idle-sleep self-editing for Qwen2.5-Coder (14B first, then 7B) on a single 16 GB GPU. The question was whether a local model could learn a repo's API from its own verified work without forgetting everything else. We first tried updating its weights with LoRA, then keeping the API in small KV-cache cartridges and leaving the weights alone. This page says what worked and what didn't. The [experiment log](docs/EXPERIMENTS.md) has every run, including the failed gates and stopped launches.

## The short version

**1. Weight edits helped, up to a point.** While idle, the runner trained a LoRA update on solutions that had passed real pytest, and kept it only if it passed a set of gates.
- On a 32-task synthetic benchmark the 14B went from 13/32 to 25/32 held-out tasks, but retrieval with retries and no training got 28/32 ([§1](docs/EXPERIMENTS.md#1-32-task-continual-benchmark-184-hidden-pytest-checks)). On real repo slices, none of 8 updates passed the gates ([§2](docs/EXPERIMENTS.md#2-real-world-calibration-8-locked-repo-slice-tasks-42-checks-nothing-promoted)).
- Learning this repo's own API in two stages, the second update damaged the first when both shared the model. Training each apart and routing each prompt to one of them raised 42/72 held-out checks to 58/72 ([§7–9](docs/EXPERIMENTS.md#9-summed-blocks-interfere-routing-each-prompt-to-its-stages-block-keeps-both)).
- The same routed recipe did less for the 7B: 4 of 17 updates improved the dev checks the gates read, and it reached 39/72 held-out checks against 21/72 untouched ([§12](docs/EXPERIMENTS.md#12-routed-lora-on-7b-three-seeds)).

**2. Cartridges recalled more, for less work.** The 7B already did well with the API source in its prompt (63/72). So we stored that reading instead of training: run the frozen model over the source, compact its key/value cache to 352 entries per layer and head, and put that in front of the prompt. No weights change. All 6 attempts improved the dev checks, held-out checks reached 61/72, and a seed took 28–34 minutes instead of 74–87 ([§13](docs/EXPERIMENTS.md#13-kv-cache-cartridges-behind-the-stage-router-no-weight-updates)).

![7B held-out checks for the frozen model, routed LoRA and KV cartridges, with and without the API source in the prompt](figures/fig5_7b_mechanisms.png)

| 7B, the same 24 held-out checks, 3 seeds | Updates that improved the dev checks | Held-out checks, no source in the prompt | Held-out checks, source also in the prompt |
|---|---|---|---|
| KV cartridges | 6 of 6 (5 distinct) | **61/72** | 51/72; gated 42/48 (2 seeds) |
| Routed LoRA | 4 of 17 | 39/72 | 59/72 |
| Frozen model | – | 21/72 | 63/72 |

The catch is the last column. With the source also in the prompt, the stage-B cartridge breaks one task in every seed. Switching a cartridge off when its document is already in the prompt brings back the frozen model's score, but by construction: that avoids the conflict and doesn't fix it ([§16](docs/EXPERIMENTS.md#16-a-duplicate-document-gate-and-two-cartridges-in-one-prompt)).

**3. Separately built cartridges can work together, but not in every order.** Sections 17–22 used tasks that need both APIs in one function. Alone, neither document gets more than one of them (4 of 80 checks).
- Two cartridges joined as they were solved 24 of 40 checks, against 40 with both documents in the prompt ([§17](docs/EXPERIMENTS.md#17-can-two-cartridges-in-one-prompt-solve-a-task-that-neither-can-solve-alone)). On those tasks the whole loss came from encoding the two documents apart, not from compaction or from the KV form ([§18](docs/EXPERIMENTS.md#18-is-the-loss-due-to-joining-two-separately-encoded-documents)).
- The second cartridge doesn't need to have seen the first. Encoding it behind a long unrelated text, which is then cut off, is enough: on 20 new tasks, whole documents went from 28 to 64 of 80 checks ([§21](docs/EXPERIMENTS.md#21-can-cartridges-be-built-behind-a-fixed-stand-in-six-stand-ins-on-fresh-tasks)).
- With both cartridges compacted and built that way, the store's cartridge works alone, and the pair works with the store first: 56 and 64 of 80, close to the 66 the 7B gets from both documents. With the log first it doesn't: 36 and 40, and only 44 with whole documents, so compaction alone is not to blame ([§22](docs/EXPERIMENTS.md#22-compacted-cartridges-built-behind-the-fixed-prose-in-both-orders-and-one-alone)).

![Checks passed by two cartridges in one prompt, by order and by how each was built, with the builds that miss the bar marked](figures/fig6_composition.png)

So there is no single build that works in any order. What works is to put the store first and the log nearest the prompt, or to build the first cartridge as the start of the sequence and the second behind the unrelated text (one compacted seed). The unrelated text may not be what helps in the store-first order: the one old pair we tried that way, built without it, also scored 56.

## How it works

```mermaid
flowchart LR
    A["Wake: repo / API task<br/>visible tests + code"] --> S["Router: one stage's<br/>update, or none"]
    S --> B["Solve with frozen 4-bit<br/>Qwen2.5-Coder 7B or 14B"]
    B --> C["Verify: real pytest"]
    C -->|fail, retry with feedback| B
    C -->|pass| D["Log episode: prompt + diff"]
    D --> E["Context-distilled sleep pair<br/>strip API source + visible tests"]
    E --> L["LoRA: idle-sleep tune<br/>task + replay + anchor"]
    E --> K["KV cartridge: compact the<br/>cached API source,<br/>no weight updates"]
    L --> G{"Gates: dev/probation,<br/>retention, API reading,<br/>HumanEval"}
    K --> G
    G -->|reject| R["Rollback / keep active"]
    G -->|accept| H["Promote + hot-swap"]
    H --> A
    R --> A
```

The core is in `nme/hybrid_backbone.py` (4-bit frozen backbone, chunked loss, LoRA grow/prune/rollback), `nme/hybrid_nme.py` (edit and promotion gates), and `nme/idle_sleep.py` (episode log, adapter store, `IdleSleepRunner`). Since v0.3, `--stage-isolation route` trains each stage's LoRA rank block on the frozen base and `nme/adapter_routing.py` picks one stage's blocks per prompt (frozen base for general prompts).

v0.4 adds a second mechanism and a second guard:

- `--mechanism kv_cartridge` (`nme/kv_cartridge.py`) gives each stage a key/value prefix instead of a LoRA block. The frozen model reads the stage's API source, and Attention Matching compacts that cache to 352 keys per layer and KV head, using the sleep pairs to decide what to keep.
- `--doc-guard` blocks a candidate that reads the API worse when the source is in the prompt. Like the HumanEval guard (`--coding-probe`), it is off by default and runs after the dev gates.

Only `scripts/repo_api_experiment.py` promotes updates with routing, cartridges or these guards. The idle-sleep runner and server scripts in the quickstart still use one plain LoRA adapter.

What keeps it inside 16 GB VRAM:

- In 4-bit NF4 the 14B model takes roughly 10 GB and the 7B 5.6 GB. The trainable LoRA adapters on the attention/MLP projections are 17.2M params at rank 4 on 14B and 10.1M on 7B; a compacted cartridge is also 10.1M numbers. Growth (rank 2→4) is zero-init and function-preserving; pruning (rank 4→3) applies a scale correction.
- The causal-LM loss is computed and backpropagated in sequence chunks with gradient checkpointing, so the full `[batch, seq, vocab]` tensor for ~3k-token repo prompts never exists at once.
- Task and retention passes run one after another with separate backwards, so both activation graphs aren't held at the same time. Peak measured VRAM across the committed runs stayed at or below 14.2 GB on 14B and 7.4 GB on 7B.

## All experiments

Small locked sets and few seeds throughout: these numbers describe what happened, they are not significance claims. The repo-API runs teach the model this repo's own API in two stages: A (episode log), then B (adapter store). Their rows lead with how many attempts (tunes) improved the stage's dev checks, which the gates read. Locked checks are held out, and those scores depend on how many attempts the gate got. Full write-ups: [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md).

| Experiment | Headline | Write-up |
|---|---|---|
| 32-task continual benchmark (184 hidden checks) | NME 25/32 locked vs 13/32 frozen, but retrieval + retry without training gets 28/32 | [§1](docs/EXPERIMENTS.md#1-32-task-continual-benchmark-184-hidden-pytest-checks) |
| Real repo slices (8 tasks) | 0/8 tunes promoted, `v0` kept (2/8); static joint LoRA falls to 1/8 | [§2](docs/EXPERIMENTS.md#2-real-world-calibration-8-locked-repo-slice-tasks-42-checks-nothing-promoted) |
| Repo-API, 2 stages, 3 seeds | Stage B improved dev on 3/3 first tunes, stage A on 1/6; 41/72 locked over 3 seeds; frozen scores 3/24 per seed blind and 24/24 with the API source in its prompt | [§3–4](docs/EXPERIMENTS.md#3-repo-api-promotion-via-context-distillation-6-locked-tasks-24-hidden-checks-3-seeds) |
| Guarded baseline: pinned verifier, HumanEval guard | Stage A improved dev on 1/11 tunes, stage B on 5/5; 50/72 locked; HumanEval 104/120 (frozen 102) | [§6](docs/EXPERIMENTS.md#6-pinned-verifier-and-a-three-seed-guarded-baseline) |
| Stage-A variation practice | Stage A improved core dev on 5/8 tunes vs 1/14 without; stage B stacked on it 19/36, total 42/72 | [§7](docs/EXPERIMENTS.md#7-diversifying-the-stage-a-pairs-and-the-cost-of-stacking-stage-b) |
| **v0.3** stacking-tax ablation (A/B/C) | Stage B tuned from the frozen base passes 60/64 new-dev checks over 8 tunes, against 42/64 stacked on stage A with its pairs replayed (53/64 without); stacked candidates keep at most 7.4/12 stage-A locked on average (`v1` alone: 9/12) | [§8](docs/EXPERIMENTS.md#8-where-the-stacking-cost-comes-from-abc-ablation) |
| **v0.3** per-stage blocks + router (`--stage-isolation route`) | All 3 stage-B tunes were promoted on the first try, with dev no better than §7's stacked tunes (17/24 checks against 23/32). Locked: stage A 27/36 against 23/36 stacked, stage B 31/36 against 19/36, **58/72** in all (§7 42/72). HumanEval prompts all went to the frozen base; with the blocks forced on, the audit is 103–104/120 (frozen 105) | [§9](docs/EXPERIMENTS.md#9-summed-blocks-interfere-routing-each-prompt-to-its-stages-block-keeps-both) |
| **v0.4** frozen 7B baseline, doc guard | Locked 7/24 without the API (14B 3/24) and 21/24 with it in the prompt (14B 24/24). HumanEval 69/80, same as 14B. The doc guard's reference is 37/40. All 7B runs use repetition penalty 1.0, not the checkpoint's 1.1 | [§10–11](docs/EXPERIMENTS.md#10-a-100-context-doc-following-guard) |
| **v0.4** routed LoRA on 7B, 3 seeds | Stage A improved dev on 2/11 tunes, stage B on 2/6. Locked 39/72 against 21/72 frozen (14B routed 58/72). The doc guard changed no decision and missed one stage-B block that reads the API worse | [§12](docs/EXPERIMENTS.md#12-routed-lora-on-7b-three-seeds) |
| **v0.4** KV-cache cartridges, 3 seeds | All 6 attempts improved dev (5 distinct cartridges); the doc guard blocked 1. Locked **61/72** without the API. With it also in the prompt, one stage-B task breaks in every seed (17/24, frozen 21/24), so the pre-registered reading criterion fails. 28–34 min per seed (routed LoRA 74–87) | [§13](docs/EXPERIMENTS.md#13-kv-cache-cartridges-behind-the-stage-router-no-weight-updates) |
| **v0.4** summed LoRA blocks on 7B, 3 seeds | Stage A repeats the routed tunes plus one (2/12 improved dev); stage B improved on 5/12 summed with it. Summing costs stage A 2.3 of 40 held-out checks (95% interval 0.4–4.6), but the pre-registered test reads loss, not checks, and finds no stacking tax. We stopped there, so the sparse updates meant as the fix never ran on the GPU | [§14](docs/EXPERIMENTS.md#14-summed-lora-blocks-on-7b-no-stacking-tax-by-the-pre-registered-test-sparse-runs-not-started) |
| **v0.4** renamed API as stage C, 3 of 6 planned runs | **Inconclusive** on whether new names override old ones: only 2 of 4 training tasks were solved, and the plan needs 3. Without the new API in the prompt, dev is 8–11/24 over 6 LoRA attempts and 24/24 for the one cartridge (frozen 6/24). Dropping the stage-A update loses 4 (LoRA) and 8 (cartridge) of 40 stage-A checks without its API source | [§15](docs/EXPERIMENTS.md#15-a-renamed-api-as-stage-c-override-inconclusive-eviction-only-at-a-cost) |
| **v0.5** document gate, two cartridges in one prompt (2 saved 7B pairs, no training) | Switching a cartridge off when its document is in the prompt restores the frozen model's 21/24 (from 17/24), by construction. Both cartridges on every prompt, no router: **misses the pre-registered criterion by one check** (33/40 dev and probation against 36 routed, one task); locked 24/24 against 21/24, HumanEval 34/40 (frozen 33) | [§16](docs/EXPERIMENTS.md#16-a-duplicate-document-gate-and-two-cartridges-in-one-prompt) |
| **v0.6** tasks that need both APIs in one function (saved 7B cartridges, no training) | **Partial.** Both cartridges in one prompt solve 24/40 checks in both pairs; nothing, or either cartridge alone, solves 0/40. That composes, but misses the bar of 30 (75% of the 40/40 with both documents in the prompt). Uncompressed documents as KV also get 24, so compaction is not the loss. An earlier, harder task set stopped at its gate: the 7B solved only 8/40 of it with both documents | [§17](docs/EXPERIMENTS.md#17-can-two-cartridges-in-one-prompt-solve-a-task-that-neither-can-solve-alone) |
| **v0.6** why the pair loses checks (7B, uncompressed documents, same 10 tasks) | **Joining separately encoded documents.** The same tokens at the same positions, encoded in one pass, solve 40/40 against 24/40 joined. As plain text in the same place: also 40/40, with identical answers, so a KV prefix as such costs nothing here | [§18](docs/EXPERIMENTS.md#18-is-the-loss-due-to-joining-two-separately-encoded-documents) |
| **v0.6** can the two stay independent? (7B, uncompressed documents, same 10 tasks) | **Open.** The second document was encoded behind something else, which was then cut off. Behind 11 neutral tokens: 20/40. Behind an unrelated API of the first document's length: 28/40, which fails the bar of 36. Behind a physics module of the same length: 40/40, as good as behind the first document itself, but that arm was registered as descriptive, so it is a lead and not a pass | [§19](docs/EXPERIMENTS.md#19-does-joining-fail-because-b-was-encoded-as-the-start-of-a-sequence-or-because-it-never-saw-a), [§20](docs/EXPERIMENTS.md#20-does-b-need-a-itself-or-any-realistic-document-of-as-length) |
| **v0.6** six stand-ins on 20 fresh tasks (7B, uncompressed documents) | **The second cartridge need not know the first.** Encoded behind an unrelated text of the first document's length, which is then cut off, the second document joins without the loss: 60–68/80 for all six texts, 64 for both non-code ones, against 28 encoded alone and 62 encoded behind the first document. The first gate failed on a badly set bar; the bars were amended before any stand-in was scored | [§21](docs/EXPERIMENTS.md#21-can-cartridges-be-built-behind-a-fixed-stand-in-six-stand-ins-on-fresh-tasks) |
| **v0.6** the same with compacted cartridges, both orders and one alone (7B, 2 seeds, same 20 tasks) | **A boundary, not a recipe.** With every cartridge built behind the same neutral text, the store's works alone (57 and 59 of 64 checks, within 2 of the old build) and the pair works with the store first (56 and 64 of 80, bar 54). With the episode log first it does not: 36 and 40, and only 44 with whole documents, so compaction alone is not to blame. The order has to be chosen, or the first cartridge built as the start of the sequence | [§22](docs/EXPERIMENTS.md#22-compacted-cartridges-built-behind-the-fixed-prose-in-both-orders-and-one-alone) |

## What these results don't show

This is a proof of concept, not something you'd run every day.

- **Small samples.** The held-out sets are 6 to 32 tasks with one to three seeds, and answers are greedy. The composition seeds differ by up to 16 of 80 checks in the same setup. Everything ran on two sizes of one model on one card.
- **The cartridge gain is mostly stage B:** 36/36 held-out checks against LoRA's 16/36. On stage A it is 25/36 against 23/36.
- **The conflict with a document in the prompt is avoided, not fixed.** The gate only works when the whole document is there unchanged, and no doc-guard task covers the one that breaks.
- **Sharing one model without a router is unsettled.** Summed LoRA blocks interfere on 14B (§9). Two cartridges on every prompt missed the bar by one check when each task needs one API (§16). The sparse updates meant to keep stages apart have only been tested on the CPU.
- **The good order may be specific to these two documents.** We don't know whether it comes from them or from position in general. Three or more cartridges, other documents and other prefix lengths are untested.
- **Whether new names override old ones after a rename is open.** The one cartridge attempt wrote only new names, but the run had too few solved training tasks for a verdict (§15).
- **Routing had an easy job:** two stages with disjoint APIs, plus one renamed one. It also hides the updates from the HumanEval guard by design. Stage-A practice exercises sit close to the held-out tasks.
- **It isn't wired up for real use.** Routing and cartridges aren't in the runner and server scripts, episode extraction only works on the fixed repo slices and synthetic families, `/v1/repair` has no editor or agent hooks, and everything is single-session.

The longer list from before v0.3 is at the end of [Part 2 of the experiment log](docs/EXPERIMENTS.md#open-gaps-before-v03).

## Archive: the 14B charts (§1–3)

These cover the early 14B runs only, before routing and cartridges.

| | |
|---|---|
| ![Locked performance on the 32-task benchmark](figures/fig1_suite_leaderboard.png) | ![Ablation decomposition and probes](figures/fig2_ablation_decomposition.png) |
| ![Backward transfer and final locked pass by family](figures/fig3_gate_bwt.png) | ![Real-world calibration and repo-API adaptation over three seeds](figures/fig4_realworld.png) |

All six figures are generated by `scripts/make_figures.py` from committed results: the `summary.json` files under `results/`, plus section 21's `phase0.json` and `phase1.json`. Plotted values are in `figures/manifest.json`.

## Quickstart

```bash
# install (Python 3.11+; uv)
uv sync --dev --extra figures --extra hybrid
# torch wheel: use your platform's build; ROCm example below, matching CUDA/CPU wheel otherwise
uv pip install --python .venv/bin/python \
  --index-url https://repo.amd.com/rocm/whl/gfx120X-all/ "torch==2.9.1+rocm7.13.0"
.venv/bin/hf download Qwen/Qwen2.5-Coder-14B-Instruct   # ~30 GB, the default model
.venv/bin/hf download Qwen/Qwen2.5-Coder-7B-Instruct    # ~15 GB; v0.4 runs add --model-id and --repetition-penalty 1.0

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

The benchmark drivers are `scripts/hybrid_continual_experiment.py`, `hybrid_realworld_experiment.py`, `hybrid_ablation_replay_anchor.py`, `hybrid_ablation_stagewise.py` and `repo_api_experiment.py`; each writes a `summary.json` in the shape `make_figures.py` reads. The repo-API flags are described in the [driver flags reference](docs/EXPERIMENTS.md#driver-flags-reference) (retention guard, pinned verifier, practice), in [flags added in v0.3](docs/EXPERIMENTS.md#flags-added-in-v03) (stage isolation and routing, candidate diagnostics) and in [flags added in v0.4](docs/EXPERIMENTS.md#flags-added-in-v04) (doc guard, cartridges, stage C), and every committed run stores its settings in its `summary.json` under `config`.

## Docs

- [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md): the full experiment log. The 14B hybrid-backbone milestones carried over from the parent research repository, then NME-small sections 1–22.
- [docs/ARCHIVE.md](docs/ARCHIVE.md): the parent repository's history before the 14B backbone (prototype network and editor, game ladder, infrastructure, full file listing), kept unchanged.

## Where this stops

Development is paused here. This is about as far as we can take it on a single 16 GB card. The next steps need stronger base models and bigger GPUs:

- **Harder refactors and renamed APIs.** The 7B solved only 8 of 40 checks on our harder two-API tasks with both documents in its prompt (§17), and too few of the rename's training tasks (§15). A cartridge built from the model's own reading can't be tested on tasks the model can't solve by reading.
- **Composition that works in any order,** and with more than two cartridges.
- **Larger task suites,** enough to turn these counts into real comparisons.
- **Combining weight edits with cartridges.** We only compared them.

If you have more compute, you're welcome to build on it. Issues and PRs are open, and small reproducible changes with a `summary.json` are easiest to review. MIT licensed.
