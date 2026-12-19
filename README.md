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

### 5. Why no run kept both stages, and what the old retention probe missed (seed 0, exploratory)

Follow-up to section 3, all on one seed and one starting adapter, so the numbers are descriptive. Rates are per tune attempt; "best of N" results are labelled as such.

**The committed seed-0 run does not reproduce today.** A seed-0 rerun in the current one (torch 2.9.1+rocm7.13) promotes nothing in 2 attempts per stage (3/24 locked). With 6 attempts per stage the same recipe promotes stage A on its 4th attempt (dev 5/8 → 5, 5, 2, 8) and stage B on its 2nd, for 17/24 locked (9/12 + 8/12): the first run that keeps both stages, but a best-of-6. Stage-A candidates do learn the API (`ep.verified` appears in their dev code); they fail by copying idioms from the three training pairs.

**Stage isolation fixes the interference.** Starting every arm from that stage-A adapter and gating six stage-B tunes each without promoting (`--evaluate-only`):

| Stage-B recipe | Old-stage dev kept at 8/8 | Old-stage dev after each tune | New-stage dev (from 0/8) | Would promote |
|---|---|---|---|---|
| Shared subspace (section 3 recipe) | 0/6 | 4, 5, 5, 5, 5, 5 | 8, 8, 8, 8, 3, 7 | 0/6 |
| + KL distillation on the 3 promoted stage-A pairs | 0/6 | 5, 5, 5, 7, 5, 5 | 8, 7, 8, 4, 4, 4 | 0/6 |
| Grow-and-freeze (`--stage-isolation grow_freeze`) | 5/6 | 8, 8, 6, 8, 8, 8 | 4, 6, 7, 4, 4, 4 | 4/6 |
| Grow-and-freeze + KL distillation | 4/6 | 5, 8, 8, 8, 5, 8 | 8, 4, 8, 7, 5, 8 | 4/6 |

- Freezing the stage-A rank and training stage B in a fresh rank keeps old-stage dev in 9 of 12 tunes; the shared adapter loses it in 12 of 12.
- KL distillation alone drives the KL on the stage-A training prompts from about .3 to .006 and still loses old-stage dev every time. In both KL arms the 48-item probe stays at 46–47/48, where grow-and-freeze alone fell to 43 and 42 on its two rejected tunes.
- **The arms did not all train on the same pairs.** The greedy stage-B stream verified 4 pairs in the shared, KL and grow-and-freeze + KL runs but 3 in the grow-and-freeze run (and again 3 in an exact rerun of it, `stageB_growfreeze_rerun/`, which reproduced every attempt). So the higher new-stage dev of promotable grow-and-freeze + KL candidates (4, 8, 7, 8 against 4, 4, 4, 4) is confounded with one extra training pair and is not evidence that KL helps plasticity. The isolation effect holds across both pair counts. Section 6 has the cause (hash-order-dependent code in one stream retry) and the opt-in fix.
- With promotion enabled, grow-and-freeze + KL promotes its 2nd attempt (3 stream pairs in that run; new dev 0/8 → 3/8): locked 9/12 stage A (unchanged) + 7/12 stage B. Replaying the attempt that scored 8/8 on stage-B dev (`--attempt-offset 2`, selected on dev, 4 stream pairs) gives 9/12 + 8/12; one of its three stage-B tasks is a syntax error, counted as 0/4 (the stored summary predates the denominator fix and prints 17/20). Two dev tasks per stage predict locked scores poorly.

**The 48-item probe is blind to real coding damage.** `scripts/gate_stress.py` on the stage-A adapter the old gate promoted, with HumanEval (40-problem gate subset + 40 disjoint audit problems, greedy):

| Candidate | Stage-A dev | 48-item probe | HumanEval (80) | Lost / gained vs frozen |
|---|---|---|---|---|
| Frozen v0 | 5/8 | 46/48 | 69 | |
| Promoted stage-A adapter | 8/8 | 47/48 | 59 | 13 / 3 (sign test p = .02) |
| + noise, 1x weight norm | 8/8 | 48/48 | 60 | 12 / 3 |
| + noise, 2x weight norm | 8/8 | 48/48 | 66 | 8 / 5 |
| Overcooked, 300 more steps | 2/8 | 46/48 | 61 | 12 / 4 |
| `lora_B` x2 | 1/8 | 42/48 | 27 | 43 / 1 |
| `lora_B` x4 | 0/8 | 12/48 | 0 | |
| Mis-trained on stubs, 48 steps | 0/8 | 12/48 | 0 | |

- The adapter the gate really promoted loses 10 of 80 HumanEval problems net while the 48-item probe goes up by one. Regenerating the 16 changed problems reproduces 15 of them (12 lost / 3 gained), and all but one failure is wrong logic in well-formed code (`random.shuffle` where `sorted` was needed, "unique" read as "appears once"), not a formatting artefact; the exception is a runaway list of imports. Its NLL on the reference solutions improves at the same time (.59 → .45 on the audit subset).
- The old probe only flags gross damage (x2, x4, mis-trained). It passes the overcooked candidate (46/48); only the dev gate stops that one.
- A 40-problem subset is noisy: 2x noise on the same adapter moves the score by 7 problems. The noised candidates keep 8/8 dev and are not useful stress cases.

**Distilling toward the frozen model on general coding prompts removes that cost.** `--general-distill 24` adds 24 HumanEval prompts (disjoint from the gate and audit subsets) to the KL pool, with the adapter active at tune entry as teacher, i.e. the frozen model for stage A. Both stages from scratch, HumanEval guard enforcing (`--coding-probe 40`, tolerance .05), grow-and-freeze + KL, up to 4 attempts per stage:

| Adapter | Stage A locked | Stage B locked | HumanEval gate + audit (80) | 48-item probe |
|---|---|---|---|---|
| Frozen v0 | 3/12 | 0/12 | 69 | 46/48 |
| Stage-A adapter without general KL | 9/12 | | 59 | 47/48 |
| Grow-and-freeze + KL stage-B adapter built on it | 9/12 | 7/12 | 67 | 47/48 |
| **General KL + guard, final** | **9/12** | **7/12** | **71** | **46/48** |

- Stage A improved dev on 1 of 3 attempts (5/8 → 5, 5, 8), about the rate without general KL, so the extra term did not stop it learning (task loss ~2e-4 on every attempt); the promoted candidate scored 33/40 on the gate subset against 34 frozen. Stage B was promoted on its first attempt (new dev 0/8 → 3/8, old dev 8/8 → 8/8).
- The general prompts share one KL weight and one sampling pool with the promoted pairs, so at stage B the 3 promoted stage-A pairs were drawn on roughly 1 step in 9; old-stage dev still held in this run.
- Same 16/24 locked as the unguarded pipeline, without the HumanEval loss. One seed, four tunes: this shows the guarded recipe can produce a clean two-stage adapter, not how often it does.
- Self-generated practice tasks (`--practice-tasks`) did not help stage A in the one run that had them (0/4 attempts improved dev, 5 accepted tasks; `practice_run2/`).

Summaries are in `results/repo_api_isolation/` and `results/gate_stress/` (`changed_generations.json` holds the regenerated HumanEval solutions).

### 6. Pinned verifier and a three-seed guarded baseline

**Why identical runs trained on 3 or 4 stage-B pairs.** Started from the saved stage-A adapter, the model's first attempt at the stream task `apply_processed_batch` returns `list(new)` where `new` is a set of strings. Python randomizes string hashing per process, so the second visible test passes or fails by chance in each pytest subprocess, the retry prompt shows one or two failing tests, and the greedy retry follows the feedback: one text leads to a failing retry (3 pairs), the other to a passing one (4 pairs). Re-verifying that first attempt eight times gave both feedback texts, and the retry followed the text every time; nine different pytest durations in an otherwise fixed text did not change it. The section 5 runs stored neither the first attempt nor the feedback, so the link to them is inferred from this reproduction.

Three opt-in flags (defaults behave as before):

- `--verifier-hash-seeds 0,1,2` runs every pytest verification once per `PYTHONHASHSEED` and passes only if all runs pass, so order-dependent code gets the same verdict every time. The HumanEval guard runs under the first seed.
- `--normalize-feedback` strips the pytest duration, temp paths and object addresses from the retry prompt.
- `--stream-from SUMMARY` reuses a finished run's stream records, so arms train on exactly the same pairs.

Re-verifying the 201 distinct solutions stored in the committed summaries under six hash seeds changed no verdict.

**Shorter stage-A tunes do not help.** Stage-A task loss is below 1e-3 by step 11–16 of 48, which suggested the later steps bake in the copied idioms. Six evaluate-only stage-A tunes per step count (seed 0, guarded recipe, pinned verifier, same three stream pairs):

| Tune steps | Stage-A dev after each tune (from 5/8) | Improved dev | Candidates with `str(int(ep.task_id))` |
|---|---|---|---|
| 16 | 4, 8, 5, 5, 5, 5 | 1/6 | 5/6 |
| 20 | 5, 1, 5, 5, 5, 5 | 0/6 | 5/6 |
| 48 | 2, 5, 5, 5, 5, 5 | 0/6 | 6/6 |

- The idiom is already copied by step 16, in 16 of 18 candidates. One of the three training pairs keys a dict with `str(int(ep.stage))`, and the one dev task with headroom groups by `task_id`: the frozen model already passes the other dev task 4/4, so stage-A dev is a single pass/fail signal.
- Every candidate uses the correct `ep.verified`; the API fact is learned every time.
- Training is not always bit-reproducible across processes. The 16-step, 20-step and section 5 guarded runs have identical loss curves over their shared steps; the 48-step control diverges from the first update with the same seed, pairs and settings. Section 7 shows two numerical paths, each reproduced bit for bit by other runs. Which path a run takes is not controlled and its cause is unknown, and the pinned verifier does not address it.

**Guarded pipeline over three seeds** (grow-and-freeze + KL with `--general-distill 24`, HumanEval guard enforcing, 48 steps, up to 4 tunes per stage, pinned verifier). `--seed` changes only tune and bootstrap sampling; all three seeds trained on the same three stage-A pairs, and four stage-B pairs verified in each.

| Seed | Stage-A dev after each tune (from 5/8) | Stage-B new dev after each tune (from 0/8) | Stage-B old dev after each tune | Promoted |
|---|---|---|---|---|
| 0 | 5, 5, **8** | **3** | 8 (from 8) | A on tune 3, B on tune 1 |
| 1 | 5, 5, 4, 5 | **8** | 5 (from 5) | B on tune 1 |
| 2 | 4, 5, 5, 5 | 8, 8, **8** | 5, 2, 5 (from 5) | B on tune 3 |

| Adapter | Stage A locked | Stage B locked | Total | HumanEval gate | HumanEval audit |
|---|---|---|---|---|---|
| Frozen v0 | 3/12 | 0/12 | 3/24 | 34/40 | 35/40 |
| Seed 0 | 9/12 | 7/12 | 16/24 | 35/40 | 36/40 |
| Seed 1 | 4/12 | 12/12 | 16/24 | 36/40 | 35/40 |
| Seed 2 | 6/12 | 12/12 | 18/24 | 33/40 | 37/40 |

- Stage A improved dev on 1 of 11 tunes; stage B improved new-stage dev on 5 of 5 and regressed old-stage dev on one (seed 2, tune 2). Seed 2's first stage-B tune kept old-stage dev at 5/8 in total and was still rejected by the old-stage bootstrap bound.
- 50/72 locked checks over the three seeds, against 41/72 for the section 3 recipe, and no seed loses general coding ability (70–71 of 80 HumanEval against 69 frozen). Seed 0 repeats the section 5 guarded run exactly.
- Only seed 0 has both stages. Stage B reaches 12/12 locked when tuned from the frozen adapter (seeds 1 and 2) and 7/12 when stacked on a stage-A adapter (seed 0); three seeds cannot tell a stacking cost from chance (section 7 has more stacked runs). The stage-A locked gains in seeds 1 and 2 come from the stage-B adapter alone.

Summaries are in `results/repo_api_v03/`.

### 7. Diversifying the stage-A pairs, and the cost of stacking stage B

**Where the copied idiom comes from.** The stage-A stream tasks are bug fixes, and their buggy code already contains `key = str(int(ep.stage))` and `done = {str(x) for x in processed_ids}`. The model's verified repairs keep those lines, so two of the three training pairs teach them. In an uncommitted check, sampling six repairs per task at temperature 0.8 gave one or two distinct solutions per task, every one with the same lines, so more samples of the same tasks add no variety.

Four opt-in flags (defaults behave as before):

- `--extended-dev` adds four stage-A dev tasks to the edit and promotion gates (6 tasks, 24 checks instead of 2 and 8) and logs per-task dev counts. Locked tasks and prompts are unchanged. The two original dev tasks are still reported as **core dev**, which is the number comparable with earlier runs. The extra tasks were written after the diagnosis above, to catch an adapter that learned `ep.verified` but copies the idiom, so they are a gate signal, not an independent measure. They do not reliably catch it either: without practice, 4 of 6 candidates pass the extended gate while still copying the idiom (core dev 5/8), so the extended gate alone promotes stage A more often than section 6's gate.
- `--practice-mode variation` asks the model, with the API source in its prompt, for practice exercises that vary one of the stage's solved stream exercises: its own verified solution plus that task's visible tests. The prompt asks it to keep the exercise's structure and its rule for which records count, and to change what is grouped, counted, filtered or returned around one API member; nothing checks this. Only exercises whose tests fail on a stub and pass on the model's solution are kept, and the leak guard rejects exercises that nearly copy a held-out task's source or pass every one of its hidden tests.
- `--practice-stages 0` limits practice generation to stage A. Stage B makes no practice pairs of its own, but promoted stage-A practice pairs are replayed and distilled during stage B like the stream pairs (9 stage-A pairs instead of 3) unless `--practice-exclude-from-replay` is set.
- `--practice-no-train` generates and verifies the practice set and then leaves it out of training: a control with the same process history as a practice run.

The practice flags need `--practice-tasks N`; every practice run here used `--practice-tasks 6 --practice-max-new-tokens 1000 --practice-max-seconds 1500`.

**Stage-A arms** (seed 0, six evaluate-only tunes each, guarded recipe, 48 steps, pinned verifier, same three stream pairs, extended gate):

| Arm | Core dev after each tune (from 5/8) | Improved core dev | Extended dev after each tune (from 12/24) | Pass every gate | `str(int(ep.task_id))` in `episode_ids_by_task` |
|---|---|---|---|---|---|
| No practice | 2, 5, 5, 5, 5, 5 | 0/6 | 12, 15, 18, 18, 16, 15 | 4/6 | 6/6 |
| Practice generated, not trained on | 5, 5, 8, 5, 5, 5 | 1/6 | 12, 18, 21, 10, 16, 15 | 3/6 | 4/6 |
| Variation practice (6 pairs) | **8, 8, 8**, 5, 5, **8** | **4/6** | 24, 24, 24, 21, 18, 24 | 6/6 | 2/6 |

- The arms ran on two numerical paths. Each path is deterministic: the no-practice arm repeats section 6's 48-step control bit for bit. The other two arms are on the path of section 6's 16-step and guarded seed-0 runs: the control repeats guarded seed 0's three stage-A tunes bit for bit, and the variation arm's losses equal them until its first draw of a practice pair (the first three steps of tune 3; the other tunes draw one within a step or two). On that second path, guarded seed 0 already reached 8/8 core dev on tune 3 with no practice. The not-trained-on control removes this confound: same path, same practice generation, same tune seeds, and it improves core dev on 1 of 6 tunes (that same tune 3) against 4 of 6 with the pairs.
- Pooled: 5 of 8 tunes with variation practice (the six above, plus the first stage-A tune of seeds 1 and 2) against 1 of 14 without (the control above, plus seeds 1 and 2 of section 6); one-sided Fisher p ≈ 0.01 if tunes are treated as independent. Six of the eight share one practice set, so this is weaker evidence about practice sets in general (the two six-tune arms alone give p ≈ 0.12). The two variation tunes that still copy the idiom fit the practice pairs worst (practice loss .036 and .045, against .006–.014 for the arm's other tunes and .009 and .017 for seeds 1 and 2).
- The practice exercises sit close to the held-out tasks. Every run generated 11 candidates and kept 6 (15–17 minutes). The leak guard rejected 1–2 per run that fully solved a held-out task (for example `count_verified_tests_passed` = locked `total_verified_tests`, and a per-source count = extended dev `verified_count_by_source`), but it lets near-neighbours through. One kept exercise becomes a 4/4 solution of `verified_count_by_source` by renaming one field, another differs from locked `total_verified_tests` in one field, and some group verified episodes by a raw field as the core dev task `episode_ids_by_task` does (one groups by `task_id`). No held-out text reaches the generator or the training pairs, but extended-dev counts are inflated, and core-dev and locked gains carry the same caveat.

**Guarded pipeline over three seeds with the stage-A recipe** (`--extended-dev --practice-tasks 6 --practice-mode variation --practice-stages 0 --practice-max-new-tokens 1000 --practice-max-seconds 1500`, otherwise as in section 6):

| Seed | Stage-A tunes: extended / core dev | Stage-B new dev after each tune (from 0/8) | Stage A locked | Stage B locked | Total | HumanEval gate | HumanEval audit |
|---|---|---|---|---|---|---|---|
| 0 | **24/24 / 8/8** | **8** | 9/12 | 4/12 | 13/24 | 33/40 | 35/40 |
| 1 | **24/24 / 8/8** | 0, **8** | 8/12 | 8/12 | 16/24 | 32/40 | 35/40 |
| 2 | **21/24** / 5/8 | **7** | 6/12 | 7/12 | 13/24 | 32/40 | 36/40 |
| Section 6 (3 seeds) | 1 of 11 tunes improved | 5 of 5 improved | 19/36 | 31/36 | 50/72 | 104/120 | 108/120 |
| This recipe (3 seeds) | 3 of 3 promoted (2 improved core dev) | 3 of 4 improved | 23/36 | **19/36** | **42/72** | 97/120 | 106/120 |

- Stage A now promotes on the first tune in every seed (seed 2 only through the extra dev tasks), and final stage-A locked rises from 19 to 23 of 36. The stage-A adapters alone scored 9/12 in every seed (27/36); stage B then cost 4 of those checks without lowering old-stage dev. Every seed generated a different practice set (practice seeds 1000–1002). The seed-0 pipeline's first tune repeats the seed-0 arm's first tune exactly.
- Stage B loses more than stage A gains. Every seed now stacks stage B on a promoted stage-A adapter, and that goes with the low stage-B scores. This recipe also replays and distills nine stage-A pairs (six of them practice) during stage B instead of three, and seed 2's stage B trained on three stream pairs. The HumanEval guard held in every seed; the final gate scores are 1–2 below frozen (34), and audit scores are 35–36 (frozen 35).

**Low stage-B scores after stacking predate this recipe.** Every run here that promoted stage B on top of a promoted stage-A adapter scores 4–8 of 12 on stage-B locked. That is seven distinct runs: `baseline_6attempts` 8 (shared subspace, no KL), `locked_honest` 7, `locked_devselected` 8, section 6 seed 0 7 (= `guarded_general_kl`), and this section's seeds 4, 8 and 7. Every run that promoted stage B from the frozen model scores 12/12 (`repo_api_seeds/seed1`, `seed2`, section 6 seeds 1 and 2).

- Most of the loss is one task. `processed_snapshot`, the only held-out stage-B task that needs `AdapterStore.load_processed`, is 0/4 in 6 of the 7 stacked runs and 4/4 in all unstacked ones. No dev or probation task uses `load_processed`, so the gate cannot see it. One stage-A training pair (`pending_verified_episodes`) handles processed ids, and the section 5 stage-A adapter alone (`stageB_*` runs) already answers this task with `done = {str(x) for x in store.get_done()}`; the section 7 stage-A adapters were never scored on stage-B tasks alone. In three stacked runs (`baseline_6attempts`, `locked_honest`, seed 2 here) the stacked adapter failed the stream task `apply_processed_batch`, so stage B never trained on the one pair that uses `load_processed`; among the four stacked runs that had it, `processed_snapshot` is still 0/4 in three.
- Stacked failures call members that do not exist (e.g. `load_episodes`, `is_processed`, `processed_ids`, `load_prompts`), return an unsorted set, or get the fresh-store case of `next_generation` wrong. Training loss ends between 1e-4 and 1e-3 in both cases (variation seed 1: 2e-2), so stacked stage B fits its pairs and then fails to carry them over to new prompts. The one shared-subspace stacked run (`baseline_6attempts`) scores 8/12 too, so this is not specific to grow-and-freeze.
- The evidence is thinner than 7 against 4. Five of the stacked runs are seed 0 and three share one stage-A adapter, while all four unstacked runs trained on the same four frozen-written pairs. Stacking also changes several things at once: the frozen stage-A components stay active, stage-A pairs are replayed and distilled during stage B, the general-KL teacher is the stage-A adapter, the stage-B stream is solved by the stacked adapter, and the parametrisation differs. The existing runs cannot separate these.

Summaries are in `results/repo_api_v03/` (`stageA_extdev_*`, `variation_seed*`).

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

The benchmark drivers are `scripts/hybrid_continual_experiment.py`, `hybrid_realworld_experiment.py`, `hybrid_ablation_replay_anchor.py`, `hybrid_ablation_stagewise.py` and `repo_api_experiment.py`; each writes a `summary.json` in the shape `make_figures.py` reads.

`repo_api_experiment.py --coding-probe N` adds a generative retention guard (`nme/coding_probe.py`): a candidate that already passed the edit and promotion gates must also keep its pass rate on N HumanEval problems within `--coding-probe-tolerance` (default .05) of the active adapter, or it is rolled back. A disjoint audit subset is reported for frozen and final adapters and never gates. `scripts/gate_stress.py` damages a promoted adapter on purpose (scaled, noised, overcooked, mis-trained) and reports which of those the old multiple-choice guard and the new guard catch, both for candidates that only improve the stage's dev checks and for candidates that pass every verifier gate the runner applies (old-stage dev non-inferiority and the promotion gate over dev + probation). Harm is labelled two ways and tabulated separately: a pass-rate drop on the HumanEval audit subset (by default all 124 problems outside the 40-problem gate subset), which is the same distribution as the new guard and so favours it by construction, and a rise in held-out QA loss, which neither guard is built from. Audit drops between the guard tolerance and the harm threshold are reported as borderline, not as false positives. With at most 13 damaged candidates the rates are descriptive. One adapter costs 164 generated HumanEval solutions plus a few repo-API tasks, so plan for several hours on the default 15 adapters (`--audit-size 40` roughly halves it at the price of a noisier label). Section 5 has the numbers from one run of each on the 14B model (reduced candidate set, `--audit-size 40`). `--general-distill N` adds N probe-disjoint HumanEval prompts to the KL distillation pool (needs `--distill-weight` > 0). `--verifier-hash-seeds`, `--normalize-feedback` and `--stream-from` make the stream solve reproducible (section 6); `--stop-after-stage` ends a diagnostic run early. `--extended-dev` plus `--practice-tasks N --practice-mode variation --practice-stages 0` is the stage-A recipe and `--practice-no-train` its control (section 7); the practice flags need `--practice-tasks` > 0. `scripts/repo_api_seed_report.py label=glob ...` prints per-attempt dev outcomes and locked checks per seed from the summaries.

## What's next & contributing

This is a proof of concept, not something you'd run every day. Getting it there would take serious engineering effort. A few concrete gaps:

- Episode extraction is tied to the fixed repo slices and synthetic families. Real use needs a generic git-diff + test-runner extractor that works on any repository.
- `/v1/repair` is just a local HTTP endpoint. Editor and agent hooks that feed real failures in and surface verified diffs are still missing.
- Stage A of the repo-API run improved dev on about one tune in ten under the guarded recipe (section 6), because it copies idioms from its three verified pairs. Self-generated variation exercises raise that to 5 of 8 tunes (section 7), but these exercises sit close to the held-out tasks, and the leak guard only rejects exercises that nearly copy a held-out task's source or fully solve it.
- Every run that stacked stage B on a promoted stage-A adapter scores 4–8 of 12 on stage-B locked, against 12/12 for the four runs that tuned stage B from the frozen model (section 7), and the two-task stage-B dev gate does not see the difference. Whether stacking itself causes this, and which part of it, is open.
- Everything here is single-session. Longer runs with repeated promotions, rollbacks, retention drift and a growing replay log haven't been tested.
- Everything ran on one 14B model and one card. 32B+ backbones, longer streams on 24–80 GB GPUs, and multi-seed runs beyond the three repo-API seeds are untested.

If you want to poke at it, issues and PRs are welcome. Small reproducible changes with a `summary.json` artifact are easiest to review. MIT licensed.
