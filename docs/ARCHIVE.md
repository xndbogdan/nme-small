# Archive: NME prototype, game ladder and infrastructure (parent README, introduction to §5.72)

> This file is the first 5,153 lines of the README of the parent research repository,
> [xndbogdan/nme](https://github.com/xndbogdan/nme) at commit `6cfa0f6`: the introduction,
> the visual summary and prototype description, and sections 1 to 5.72, including the full
> architecture and file listing (section 3). Nothing was removed or reworded. The only edits:
> the six relative links on four lines (the four visual-summary figures, `figures/README.md` and one results file)
> now point at that commit of the parent repository, so they resolve from here. File paths and
> commands in the text (`nme/...`, `scripts/...`, `results/...`) refer to the parent repository;
> many of those files are not part of NME-small. The log continues with §5.73 in
> [EXPERIMENTS.md](EXPERIMENTS.md).

---

# NME — a small self-improving neural model

**NME** (*Neural Mod Engine*) is a small neural model that is judged less on
raw benchmark performance and more on whether it can **notice it is wrong, propose an edit to
itself, test the edit, keep it if it helps, and learn to make better edit proposals over time**.

It is deliberately not a frontier model. The goal of this repository is a working, honest,
resource-light prototype of bounded self-improvement that can grow into something better.

**NME-small** is the local-first target profile: it should fit a regular computer with **32 GB RAM
and 16 GB VRAM** (using the whole machine is fine; our dev box is slightly larger), with larger
variants reserved for bigger servers. The current reference prototype is far below that budget
(the core reference is CPU-only NumPy with peak RAM under 1 GB; an optional PyTorch/ROCm path is now installed and verified on the RX 9070 XT); §6 defines the hardware target, context-memory design and GPU setup.

## Visual summary

| | |
|---|---|
| ![Locked performance on the 32-task benchmark](https://github.com/xndbogdan/nme/blob/6cfa0f6/figures/fig1_suite_leaderboard.png?raw=true) | ![Causal decomposition and audited retention](https://github.com/xndbogdan/nme/blob/6cfa0f6/figures/fig2_causal_decomposition.png?raw=true) |
| ![Backward transfer and final locked pass by family](https://github.com/xndbogdan/nme/blob/6cfa0f6/figures/fig3_gate_bwt.png?raw=true) | ![Real-world calibration and repo-API adaptation promotion](https://github.com/xndbogdan/nme/blob/6cfa0f6/figures/fig4_realworld.png?raw=true) |

*All figures are generated from the committed `results/**/summary.json` artifacts by `scripts/make_figures.py`; plotted values and sources are listed in [`figures/README.md`](https://github.com/xndbogdan/nme/blob/6cfa0f6/figures/README.md) and `figures/manifest.json`.*

- Task network: `2 inputs -> H tanh hidden neurons -> 1 sigmoid output`, starting at `H = 1`.
- Action menu: **tune existing synapses** (cheap), **add 1 neuron**, **add 2 neurons** (dearer),
  or **`stop`** (end the episode now, cost 0, save the remaining rounds' base cost).
- Controller ("the editor"): a small **Q-network** trained with Double DQN + recent experience
  replay across many small tasks. It sees 18 state + trajectory features and learns *what edit to
  try, how much to grow, and when to stop*. An alternate **counterfactual / hindsight value
  editor** (§5.6) learns from trying every edit on cloned snapshots, and a **blended editor**
  (§5.9) combines both scores: `Q_dqn + 0.75 * V_hindsight`.
- Reward: validation-utility gain **minus explicit edit cost**. No test data is ever used to
  accept, reject, or reward an edit.
- Result: on 192 locked meta-test tasks NME reaches **.9486 validation / .9439 test accuracy**
  (from .512 / .518 initially), stops early in **77%** of episodes (6.33 rounds on average instead
  of 8), and earns the highest cost-aware return (4.24). It uses cheap tuning throughout (23% of
  actions), grows fewer neurons and stops much earlier on easy `linear` tasks (round 3.65) than on
  `band`/`xor`/`circle` (rounds 5.8-7.6), and adapts stop timing to within-kind difficulty too.
- Tested so far on the ideas shelf: the **`stop` action** was adopted; guided/screened neuron
  birth was **not** adopted as default (§5.4-5.5); the **counterfactual / hindsight editor** is a
  competitive alternate (val **.9513** / test **.9461**, width 5.61, cost .50 on the locked suite;
  §5.6); the **blended editor** adds long-horizon Q-scores and hindsight values, reaching
  **.9504 validation / .9465 test** with 6.20 rounds and 88% early stops (§5.9). A self-generated
  curriculum was tested but **not adopted**: naive hard-task selection made editors over-stop and
  lose base accuracy (§5.10), though it surfaced and fixed a real `load_dict` warm-start bug. A
  **statistical validation gate** was also tested and **not adopted**: it was too conservative on
  clean and noisy small-data regimes and lowered test accuracy (§5.11).
- Physics mastery ladder (§5.12): a regression adaptation of NME (next-state prediction instead of
  classification, verifier-first equation/invariant checks) now masters **all five rungs**, from
  constant velocity through **bounce** to **two-body elastic collisions**. The key changes were
  leaky-ReLU units, function-preserving neuron birth (new units start with zero outgoing weights and
  Adam moments are kept), and — for two-body — a collision-aware 22-D pairwise feature map, radius
  estimated from training transitions (no evaluator-radius hand-off), and an invariant-preserving
  head that places overlapping disks analytically and applies a learned equal-and-opposite normal
  impulse. Official ladder: bounce MSE `.0834` / violation `.617`, two-body MSE `.00089` /
  violation `.456`, width 2.17, cost `.27`. A stress suite (4 controller seeds x 7 radii x 2 eval
  seeds, plus mixed-radius) passes **60/60 gate conditions**, worst pass `.502` vs the `.15` floor.
- Grow-then-prune consolidation (§5.13): a post-episode "sleep" pass prunes the least important
  neuron, retrains briefly, and keeps the smaller network only if validation accuracy/utility
  hold. Across the locked meta-test it cuts active parameters by **17-20%** and width by ~1.0-1.3
  neurons while slightly **raising** test accuracy for all three kept editors (DQN `.9439 ->
  .9450`, hindsight `.9461 -> .9478`, blend `.9465 -> .9474`), with larger gains on `moons` and
  tight-budget scenarios. Adopted as an optional post-episode pass.
- Live continual replay / "personal hippocampus" prototype, hardened with live hindsight updates
  and rollback (§5.14): verified episodes persist to sanitized JSONL memory (poisoned/invalid
  records quarantined, rewards clipped, near-duplicates and capacity caps compacted), retrieval
  biases edit proposals, and every 8 requests a background update trains both a Q-network candidate
  (replay + sleep consolidation) and a hindsight value-network candidate (counterfactual labels on
  fresh tasks). Promotion requires a memory-independent held-out gate plus the initial floor;
  after promotion a separate probe suite checks probation and automatically rolls back to the
  previous Q+hindsight snapshot on regression. On the 50-request stream: 45/50 verified, memory
  `45 -> 32` episodes (`260 -> 177` transitions), 6/6 hindsight candidates trained, **3 updates
  passed the gate but all 3 were rolled back by the probe**, stream test `.9566 -> .9560`, held-out
  regression val `.9067 -> .9141` / return `1.983 -> 2.480`. Multi-seed unseen-prototype stress:
  **42/42 poison records quarantined**, 27 hindsight updates, 17 promotions with 16 rollbacks
  (1 survived), unseen-mix stream test `.9637 -> .9639` / val `.9640 -> .9653`, hard unseen
  families verify only 3/72 so stay out of memory. A follow-up trust-region + two-stage
  confirmation gate (§5.42, prompted by a self-editing audit) keeps **1 of 1 promoted update**
  on the main stream (0 rollbacks, active v1; stream test `.9569` / val `.9550`, held-out gate
  `.9084` / return 2.119); adding a combined gate+confirmation non-inferiority check rejects the
  previously harmful stress survivor, leaving unseen-prototype stress with **2 promotions,
  2 rollbacks and no surviving snapshot** (active v0; final gate `.9041` / return 1.998; test
  `.9620` / val `.9635` vs frozen `.9637` / `.9640`).
- Wider edit-menu audit (§5.43): a 10-action NME adds LoRA-style adapter-rank growth/pruning,
  per-episode LR up/down, and on-demand sleep consolidation on the original task suite. The
  learned extended controller uses LR edits and sleep to cut params 34% (17.5 vs 26.4) and cost
  23% (.42 vs .55) at equal return 4.24, but scores `.9358` test vs `.9439` for the original
  4-action controller; its greedy policy never keeps adapter rank, so adapters did not earn a
  place on a dense MLP (neutral/negative wider-menu result).
- Hybrid frozen-backbone prototype (§5.44): a 32-unit tanh encoder pretrained on 160 meta-train
  tasks with task-specific heads is frozen, and NME edits a plastic adapter on its 32-D features
  with the 10-action menu. A plain linear probe on frozen features reaches **.9511 test**, above
  from-scratch NME (.9439); the NME hybrid adapter reaches **.9378 test** but the best NME return
  (**4.60** at cost .49 vs 4.24/.55 for raw 4-action), using mostly tune-equivalent pruning and
  keeping only .10 adapter rank. Frozen features are promising; the NME-managed adapter is not yet
  a win over static fine-tuning.
- Verifier-backed hybrid physics adapter (§5.45): on two-body elastic-collision tasks shifted to
  smaller disk radii with calibrated reward/cost, hindsight distillation + imitation-regularized
  DQN fine-tuning + 16-task val-MSE checkpoint selection makes rank/L2/freeze edits pay. The
  stabilized distilled DQN reaches verifier pass **.520** / test MSE **.00053** / return 1.36,
  beating static rank-2 (.504 / .00054 / 1.30, rank 2, 101 params) with rank .97 / 66 params
  and beating static linear (.452 / .00070), retrieval (.317 / .00138) and zero-shot (.259 /
  .00202). The hindsight pool gets .497 pass and best return 1.50 at half cost (.039). In the
  small-data over-capacity regime (§5.46: `n_train=24`, initial rank 2), `sleep` is chosen
  17-19% of the time and all NME variants beat static rank-2 (hindsight **.382** vs .345; DQN
  .376; test MSE .00103 vs .00130).
- Unit-tested code-diff hybrid benchmark (§5.47): a frozen source-pretrained encoder over
  Python expression-repair tasks is adapted by an NME-managed bottleneck adapter, with hidden
  unit tests actually compiling and executing the chosen patch. On a shifted `*,-` repair
  distribution across 3 seeds, NME-hindsight reaches **.719** hidden-test pass / val BCE .631 /
  return 2.20 vs static linear .704 / .680 / -4.88, static rank-2 .713 / .664 / -7.34,
  zero-shot .671 and retrieval .677; it uses rank growth (.218), tune (.185), L2 edits and
  freeze-linear (.057) and stops after 2.78 actions.
- Interaction policy trained directly on NME trajectories (§5.48): fitting ask/hint/retry/stop
  FQI from scratch on 1,200 transitions from `NMEInteractiveLearner` (behavior data collected by
  the existing MLP-trained policy on NME learners) reaches **57.8% held-out success / reward
  .205 / test accuracy .858** on 64 locked tasks, beating the transferred MLP-trained policy
  (56.2% / .185 / .850) and fixed ask-first/hint-first (54.7% / .147 / .137) in 64.3 s. A 3-seed
  follow-up (§5.51) shows this single seed was optimistic: mean 53.6% ± 4.8 success / .199 ± .021
  reward / .842 ± .023 test accuracy, so reward beats the transferred MLP policy but success/test
  do not replicate on average; a Q-average ensemble of the three policies (§5.52) recovers 56.2%
  success / .183 reward / .860 test accuracy, while majority voting drops to 45.3%.
- Multi-tenant privacy separation implemented locally (§5.49): every live memory/snapshot artifact is
  scoped to a validated `TenantScope(tenant_id, conversation_id)` with server-issued opaque sessions
  (`TenantAuth`), private-vs-opt-in-shared replay (`shared_only_training`), AES-256-GCM encryption at
  rest for JSONL/SQLite/snapshots, engine retention, scoped export/deletion/audit, and an 8/8
  passing threat-model script plus 12 new privacy tests (149 total).
- Live candidate quality + surviving stress snapshots (§5.50): stress memory dedup was collapsing
  42-45 of 44-46 verified episodes; disabling dedup, freezing Q in favor of hindsight-only
  candidates (online Q replay was net-negative on a 9-suite diagnostic) and widening probation
  from 24 to 96 tasks yields **3 promotions / 0 rollbacks** on unseen_mix with active v1/v2
  surviving on 2/3 seeds, stream metrics matching frozen (test .9636 vs .9637, val .9645 vs
  .9640, return 4.326 vs 4.323), and 1 promotion / 0 rollbacks on the main stream (gate
  .9058 / 2.013); hard_unseen remains 0 promotions, aggregate final gate slightly below frozen
  (`.9038 / 1.938` vs `.9067 / 1.983`).
- Proximity-gated retrieval (§5.53): scaling the live retrieval prior by the nearest-neighbor
  kernel weight `exp(-d_min/temp)` closes the retained-memory final-gate gap — main-stream held-out
  gate **.9076 / 2.067** vs frozen `.9067 / 1.983`; stress unseen_mix now ends with active v1/v2
  on **all 3 seeds** (**4 promotions, 0 rollbacks**) and aggregate final gate **.9073 / 1.990** vs
  frozen `.9067 / 1.983` (stream test `.9635` vs `.9637`, return `4.313` vs `4.323`); hard_unseen
  remains `1/72` verified with 0 promotions.
- Hard-unseen curriculum + candidate selection (§5.54): verification-driven escalation (larger
  horizon/width/train budget with restarts on near-threshold failures) plus immediate consolidation
  and 5-candidate selection raises `hard_unseen` verified episodes from **1/72 → 16/72** on dev
  seeds 0-2 and **8/72 → 22/72** on new seeds 3-5, with **5 promotions / 0 rollbacks** across 6
  seeds and stream val accuracy +.094/+.087; rings/checker still never verify and escalation
  roughly doubles shaped cost/return on hard streams.
- Radial-polynomial hard-family curriculum (§5.55): a generic label-free input basis
  `[x', y', r², r⁴, r]` plus h5 verification-aware escalation turns hard-stream return positive
  (**+3.12** dev / **+2.81** validation vs frozen -1.58 / -1.16) at **lower** cost, raises
  verified hard requests to **45/72** (dev) and **43/72** (new seeds 3-5) vs 1/72 and 8/72,
  with **7 promotions / 1 rollback** across 6 seeds and final gate `.9084/2.074` (dev) /
  `.9076/2.001` (validation) vs frozen `.9067/1.983`; spiral and rings now verify, checker
  remains the residual gap.
- Fourier fallback curriculum for checker (§5.56): adding a supervised-selected Fourier basis
  as a second retry (`--curriculum-feature-mode radial_poly,fourier`) produces the first live
  checker verifications on dev seeds (**5/72 checker, 48/72 total verified**, stream test/val
  `.8962/.9023`), but validation seeds 3–5 still verify **0 checker** (44/72 total, return `+2.396`
  vs §5.55 `+2.814`, cost `1.007` vs `.835`). `radial_poly` stays the default; Fourier fallback is
  opt-in for checker coverage.
- Grid/periodicity feature basis + cost-budgeted fallback (§5.57): fitting a generic
  square-wave grid model on training labels (`--curriculum-feature-mode radial_poly,grid`,
  fallback only when a failed attempt is stalled >`.05` below verification) generalizes checker
  verification to fresh seeds — **25/36 checker requests**, **111/144 total hard requests
  verified** across 6 seeds vs 9/144 baseline — with stream test `.913/.904`, val `.917/.917`,
  return `+3.34/+3.21` vs frozen `-1.58/-1.16`, and cost `.74/.75` vs `1.07/1.06`; final gate
  accuracy remains slightly below frozen (`.9041/.9058` vs `.9067`).
- Cost/budget-conditioned NME-trajectory FQI (§5.58): 18-D cost-conditioned FQI trained from
  scratch on NME trajectories across four cost/budget regimes, 3 training seeds with dev-suite
  selection (`930000`) and locked 64-task mixed-cost evaluation (`940000`). Selected seed reaches
  `.208` reward / `42.2%` success / `0.214` cost, beating fixed heuristics (`.172` reward) and
  unconditioned NME FQI (`.113` reward, `.387` cost) on reward while trading success (`−7.8`
  pts); dev selection picked seed 701000 (`.308` dev) but seed 702000 locked best (`.252` reward /
  `48.4%` success, edging the cost-MLP baseline `.229` / `46.9%`). Mixed result; protocol and
  honest variance documented.
- All-regime dev selection + per-regime routing + cost-MLP behavior (§5.59): 128-task dev suite
  across 4 regimes (512 pairs), router over observed 6-D cost context, and 18-D cost-MLP behavior
  data with 20% exploration. Selected routed policy on locked 64-task mixed-cost suite reaches
  **.221 reward at .154 cost / 37.5% success / .789 test**; per-regime routing beats the dev
  global-selected seed by `+.016` reward / `−.016` cost, beats fixed-stop reward by `+.049` and
  unconditioned NME by `+.108` / `−.233` cost, but sits below the cost-MLP trajectory teacher on
  reward (`−.008`) and success (`−9.4` pts).
- Success-aware 5-seed cost policy + second locked suite (§5.60): `mean_reward + .5*success_rate`
  per-regime dev selection over 5 training seeds gives **51.6% success / .308 reward / .208 cost**
  on fresh locked suite 950000 (and 40.6% / .214 / .192 on 940000), beating reward-selected
  reference on success (+4.7/+9.4 pts) with essentially unchanged reward; averaged over both
  locked suites it beats the cost-MLP teacher on reward (`.261` vs `.242`) and cost (`.200` vs
  `.259`) but trails on success (`46.1%` vs `50.0%`).
- RNG-state fix + 3-dev-suite success-weight validation (§5.61): `NMEInteractiveLearner` now
  persists/restores RNG states and counters (removes evaluation-order dependence); multi-dev
  selection (`930000,931000,932000`) with success-aware weight `.5` selects
  `default 700000 / cheap 701000 / expensive 702000 / tight 702000`. Locked 64-task results:
  940000 **45.3% success / .213 reward / .813 test / .240 cost** (beats cost-MLP 40.6% / .160);
  950000 **53.1% / .283 / .824 / .248** (beats cost-MLP reward .272, cost .275; success −1.6 pts).
  Averaged over both suites selected beats cost-MLP on success (49.2% vs 47.7%), reward
  (.248 vs .216) and cost (.244 vs .261), with equal test accuracy.
- Verifier-backed code-repair transfer (§5.62): executable hidden-unit-test verifier on 24
  code-repair tasks (source + shifted target, 256 support / 32 query-hint / 128 hidden-test
  instances). Selected cost-conditioned policy reaches `.887` hidden-test pass and `62.5%`
  success / `.365` reward in mixed cost regimes (beats cost-MLP +8.3 success pts / +.072 reward);
  source `.934` pass vs target `.840` shows the remaining distribution-shift gap, and default-cost
  reward trails fixed stop due to failed-threshold episode costs.
- Public-server tenant hardening layer (§5.63): TLS 1.2+ context/handshake + request gate,
  identity-provider-issued server-owned sessions, KMS envelope keys per scope (wrapped only on
  disk, context-bound), tenant-scoped S3-style object store with traversal/metadata checks, and
  encrypted live-engine export backup with scope/AAD binding; 5/5 runnable checks and 5 unit tests.
- Verifier visible-candidate feature curriculum (§5.64): appending visible-test candidate
  execution features (32→49-D) closes the shifted target code-repair gap (`.816` → `.997` hidden
  pass, 33% → 100% success) on seeds 960000 and 961000, but saturates the benchmark (all policies
  100%, zero interactions); 32-D base remains the meaningful transfer test.
- Partially-observable verifier feature mode (§5.65): `visible_partial` (35-D, first-visible-test
  candidate matches masked to ~half instances) stays non-saturated (attempts 2.0–3.1) and raises
  target success 33.3%→41.7% on 2/3 fresh seeds, but is flat on the third and degrades source/overall
  performance; not a win, base 32-D remains the preferred transfer benchmark.
- Tenant-aware remote live-memory adapters (§5.66): `RedisEpisodicMemory` and
  `PostgresEpisodicMemory` over injectable Redis-style/Postgres-style clients, with mandatory
  scope prefixes/columns, per-scope AES-256-GCM payload encryption, admission validation,
  private/shared replay, retention, compaction, export and scoped deletion; `LiveEngine` now
  accepts an injected `memory_backend` (scope-checked). Executable check passes **10/10** across
  both backends in ~0.04 s and 8 unit tests cover isolation/encryption/quarantine/LiveEngine
  serving; production Redis/Postgres drivers, TLS/auth and security review remain required.
- Production remote-memory wrappers, scoped locking/transactions and key rotation (§5.67):
  `RedisConnectionConfig`/`RedisPyClientAdapter` and `PostgresConnectionConfig`/
  `PsycopgClientAdapter` enforce TLS+auth and lazily import redis-py/psycopg (injectable
  factories); per-scope RLocks plus redis-py distributed locks / Postgres advisory-lock
  transactions with read-modify-write refresh; `rotate_encryption_key` atomically re-encrypts
  with hook metadata and rollback; missing-key opens preserve ciphertext. **7/7 checks** in
  ~0.05 s, 9 new test cases, full suite **185**; live-server driver integration/review remain.
- Verifier-backed physics hypothesis transfer (§5.68): 32-D visible-only gravity/drag parameter-
  selection tasks with labels/final pass executed by formal `verify_physics` on hidden state
  batches. Base NME across 3 seeds: source query `.955` / hidden pass `.942` / 33/36 verified vs
  shifted target `.629` / `.633` / 0/36. Selected cost-conditioned policy gets 97.2% source
  success but **0% target success** on 36 target tasks (negative target reward); hidden pass
  mixed `.787`, target gap replicates across all seeds.
- Physics feature modes on fresh seeds (§5.69): `physics_normalized` (47-D; visible state
  deltas + speed-ratio changes) raises target drag base query accuracy `.628 → .810`, verified
  tasks `0/36 → 14/36`, hidden pass `.638 → .832` and selected target success `0-2.8% →
  52.8-55.6%` while keeping interactions active; source stays comparable. `visible_evidence`
  (46-D candidate error summaries) closes the gap (1.000 both domains) but saturates every
  policy at 100% initial success/zero cost. Base 32-D remains the meaningful benchmark.
- Physics-specific interaction policy (§5.70): 18-D cost-conditioned FQI trained from scratch
  on 3 rounds × 300 `physics_normalized` NME trajectories per train seed (3 train / 2 dev / 2
  fresh locked seeds, per-regime success-aware routing). Locked default/mixed selected reward
  `.290`/`.348` beats transferred generic router (`.204`/`.270`), cost-MLP (`.150`/`.248`) and
  unconditioned NME (`.217`/`.218`) with lower cost, but success stays `45.8%` (target
  `25.0%`/`16.7%` vs source `66.7%`/`75.0%`) and hidden pass `.842`/`.847`; fixed retry gets
  `.346`/`.353` reward and the gravity→drag target gap remains.
- Non-binary physics self-editing transfer (§5.71): 64 tasks/domain (192 total), paired task
  bootstrap 95% CIs, source-gravity NME controller editing `PhysicsMLP` weights/neurons on visible
  transitions with hidden `verify_physics`. Gravity→drag transfer passes `.958 → .981` (success
  `.969 → 1.000`) and matches fixed neuron-2 pass at much lower cost/width; **static linear still
  wins** smooth gravity/drag (1.000 pass, zero cost), and hard bounce is non-saturating (best
  pass `.433`, 0 solved). Infrastructure files (`remote_memory.py`, `server_security.py`,
  `privacy.py`) are frozen pending a clear ML-core win.
- Verifier-aligned bounce gate + calibrated growth cost + static fixed-width MLP baseline
  (§5.72): `verifier_aligned` dense visible surrogate replaces raw MSE gating on bounce; rejected
  edit reward fixed to `-cost`; calibrated neuron/synapse costs (4-D `neuron_2` `.19→.024`) and
  teacher-distilled bounce controller reach width 8.56 and match fixed growth/hand rule pass `.405`.
  On 64 bounce tasks it beats `static_linear` pass `.105` by `+.299 [.238,.362]` and
  `static_mlp_w8` `.187` by `+.217 [.147,.285]` (CIs exclude 0); 0/64 solved at `.9` remains
  non-saturating. Static linear still wins smooth gravity/drag sanity checks; infra stays frozen.
- Frozen 4-bit LLM hybrid backbone + hot-swappable NME LoRA adapters on a real pytest bug-fix
  benchmark (§5.73): `nme/hybrid_backbone.py` adds exact function-preserving LoRA rank
  growth/pruning, rollback/hot-swap and 4-bit NF4 loading (incl. custom NF4 for OLMoE fused MoE
  experts); `nme/hybrid_bugfix.py` provides 8 Python bug-fix families verified by a real pytest
  subprocess (train/dev/probation/locked 8 each, split-unique names, 30 hidden checks per split).
  Dense `Qwen2.5-Coder-14B-Instruct` (10.0 GB VRAM, 163 s load) beats MoE `OLMoE-1B-7B` (4.3 GB,
  12 s load) on every stage and generates 2–3× faster (frozen locked score `.773` vs `.327`,
  checks `+.433 [.267,.600]`). Frozen retrieval/retry is the strongest no-edit baseline
  (`87.5%` pass, score `.938`, pass `+.500 [.125,.875]` vs frozen). With attention-only 4-step
  tuning dense NME rejects both weak edits (0 promotions); stronger full-linear `lr=1e-3`
  8-step tuning promotes one tune (`+.115 [.042,.188]` over 16 dev+probation tasks) and
  function-preserving rank-2→4 growth, rejects an overfit second tune (`−.156` dev), and ends
  at `75%` pass / `.887` score (tying static LoRA; score `+.115 [0,.229]` vs frozen) while
  improving retention loss. On MoE, NME accepts a retry tune and growth (2/2 promotions, 100%
  survival) and reaches `12.5%` pass / `.358` score vs frozen `.327` and static `.265`, never
  returning to v0. Peak VRAM stays ≤ `12.3 GB` on the 17.1 GB card; infra files stay frozen.
- Dense-only Qwen2.5-Coder-14B continual sleep distillation on a 4-stage pytest stream (§5.74):
  benchmark v2 groups 8 bug families into stages A→D with disjoint 5-bit bug masks
  (16/16/16/32 splits; 32 locked tasks with unseen two-bug combinations, 184 hidden checks;
  split-unique names; real pytest). Retention is audited with a never-trained 48-item 4-domain
  MC capability probe + 12-item held-out QA, keeping the trained-on 12-item replay bank
  audit-only. Retrieval-verified sleep distillation (current-stage verified solutions as task
  pairs; QA + prior-stage verified code replay; anchor to pre-edit adapter) and stage-split
  strict edit gates, the stream promotes **5/5** attempts (stage-B tune, function-preserving rank 2→4
  growth, stage-C tune, stage-D tune, final rank 4→3 prune; 3 edit rejections rolled back,
  0 promotion rollbacks, final rank 3, 12.9M params). Locked results: **78.1% pass / .9411
  score / .9457 checks** vs frozen 40.6%/.8688/.8750, static sequential 34.4%/.7205/.8036,
  static joint 59.4%/.8866/.8859, and retrieval/retry 87.5%/.9580/.9620. NME beats frozen,
  static sequential and static joint with paired-bootstrap CIs excluding 0 on pass/score/checks;
  vs retrieval the difference is not reliable (`-.094 [-.219,+.031]` pass) while NME evaluates
  zero-shot. Mean locked BWT is `+4.17pp` pass / `+5.24pp` score vs static sequential `0` /
  `-12.50pp` (with honest residual forgetting: stages A and C each lose one of 8 tasks by the
  final adapter, offset by stage-B recovery). Audited retention: capability **48/48**,
  correct NLL `.0151` (base 46/48, `.0604`), held-out QA `1.579` (base `2.609`), no forgetting
  signal; peak VRAM 11.2 GB, full run ~70 min; infrastructure files stay frozen.
- Real repo-slice repair stream + local idle sleep runner — **honest calibration result** (§5.75):
  a §5.74 data audit showed NME's "verified generated" tune targets were essentially the gold
  reference solutions (12/16 exact, 2 whitespace-only, 2 five chars apart) because retrieval was
  seeded with renamed gold code, and static joint trained on the same gold targets — the v2 gain
  came from protocol, not cleaner data. The new **real repo-slice suite** extracts 4 multi-function
  modules verbatim from this repo (34–57 lines, provenance hashes) with realistic fault injection
  and real pytest (8 stream / 4 dev / 4 probation / 8 locked unseen two-fault tasks; 42 hidden
  checks); retrieval is never seeded with gold or same-stage code (only earlier-stage verified
  repairs as style references). Verified repairs are logged as `(prompt, diff, verifier_pass)`
  JSONL episodes and distilled by a lightweight **local idle sleep runner** (`nme/idle_sleep.py` +
  CLI): it refuses when another GPU process, low free VRAM or high CPU load is present, and
  otherwise tunes with QA + prior-promoted-code replay/anchor, gates on held-out real-pytest
  dev/probation tasks and audited retention, and promotes or rolls back. The full real-world run
  (**6,104 s**, peak 14.18 GB; chunked causal-LM loss + sequential task/retention backward needed
  for 2.6k-token slices) gives frozen v0 **25.0% pass / .8146 score / 34/42 checks**, static joint
  LoRA **12.5% / .7021 / 30/42** (score `−.1125 [−.200, −.008]` vs frozen — it hurts), and the
  idle loop **0/8 tunes promoted** (stays v0; `+.1125 [+.010, +.204]` score vs static joint = pure
  do-no-harm). Why: the base 14B model already solves these single-fault slices once visible tests
  point at the bug (7/8 visible+hidden, 6 first-attempt visible passes; tune loss only
  `.0006–.0046` nats/token), so dev gates are saturated (Δ `0 [0,0]`) and strict gates reject
  every tune (stage C even regresses 2/11 old checks). A non-saturated two-fault dev probe gave no
  clear gain (`+1` net check of 40; 1/7 → 0/7 full-task pass), so we did not burn more GPU hours on
  the 8-task slices. Test suite 254 passed.
- Pre-paper replay/anchor ablation on the §5.74 32-task benchmark (§5.76): adding NME's QA +
  gold-code replay (28 pairs, weight .2) and anchor (.01) to the fixed-rank-4 static joint LoRA
  (32 steps, no gates/grow/prune) gives **34.4% locked pass / .7866 score / .7989 checks** —
  significantly worse than plain static joint (59.4% / .8866; pass −.250 [−.438,−.094], score
  −.100 [−.180,−.019]) and frozen (score −.082 [−.152,−.021]). NME's full protocol beats this
  ablation by pass +.438 [+.250,+.625] / score +.155 [+.084,+.232] / checks +.147 [+.092,+.201]
  (and static joint by +.188/+.055/+.060): replay/anchoring alone does not explain §5.74's gain;
  gating + stage-wise verified-data schedule + structural grow/prune carry it (still bundled).
  Retention: 46/48 capability, NLL .0848, held-out QA 1.318 (improved from 2.541), trained replay
  audit .790. Run 436 s, 11.69 GB tune peak. Test suite 254 passed.
- Causal decomposition of §5.74 on the 32-task benchmark (§5.77): holding NME's stage-wise data and
  replay/anchor fixed but removing all gates, rollback, grow and prune (four sequential ungated
  8-step tunes, fixed rank 4, 32 steps, using §5.74's verified stream repairs) reaches **75.0%
  locked pass / .9223 score / .9293 checks** (capability 48/48, NLL .0189, held-out QA 1.727) —
  statistically indistinguishable from full NME 78.1% / .9411 / .9457 (NME − stage-wise: pass
  +.031 [−.094,+.156], score +.019 [−.013,+.065], checks +.016 [−.011,+.044]). Stage-wise tuning
  over the replay/anchor joint baseline adds +.406 [+.188,+.594] pass / +.136 [+.064,+.216]
  score / +.130 [+.071,+.190] checks. So replay/anchor on a joint SFT hurts (34.4%, §5.76), the
  stage-wise schedule with replay/anchor is the main source of §5.74's win, and gating/structural
  edits add a small unreliable increment plus rollback safety and slightly better retention.
  Run 439 s, tune peak 11.66 GB. Test suite 254 passed.
- Real-world positive promotion on an unseen internal API via context-distilled sleep distillation
  (§5.78): Qwen2.5-Coder-14B has never seen the repo's private `nme.idle_sleep` API, so a new
  2-stage / 20-task repo-API suite (8 stream / 4 dev / 2 probation / 6 locked; 4 real hidden
  pytest checks per task) makes frozen v0 fail (**0/6 locked tasks, 3/24 checks, score .125**).
  Solving uses the **wake prompt** (real API source + buggy code + visible tests); the logged
  **sleep pair** strips the API source and API-using tests and replaces the buggy body with a stub
  (**context distillation**), matching the held-out prompt shape. Training on wake prompts did not
  transfer (even 48 steps at lr `2e-3`); context-distilled sleep pairs at normal lr `1e-3`
  (48 steps, rank 4) made `IdleSleepRunner` **promote on stage-A attempt 1** (dev checks `5/8 →
  8/8`, Δ `+.375 [+.000,+.750]`; pooled promotion Δ `+.500 [+.250,+.750]`; capability 47/48, NLL
  `.0248`), and keep `v1` after stage B's candidate regressed old-dev (old-stage gate) or failed
  new-dev (do-no-harm). Final NME `v1` locked: **33.3% pass (2/6) / .3333 score / 8/24 checks**
  vs frozen 0.0% / .125 / 3/24 (paired bootstrap pass `+.333 [0.000,+.667]`, score `+.208
  [−.083,+.500]`, checks `+.208 [0.000,+.417]`); retention 47/48, NLL `.0248` (base `.0640`),
  held-out QA `1.593` (base `2.609`). Run 1,448 s, peak 12.03 GB, 6 context-distilled verified
  episodes (3/stage).
- Local OpenAI-compatible server for the active adapter (§5.79): `nme/idle_sleep_server.py` +
  `scripts/idle_sleep_server.py` serve `/health`, `/v1/models`, `/v1/chat/completions` and a
  `/v1/repair` real-pytest hook, hot-swap `adapters/<name>.pt` from `active.json` before every
  request, and log requests/swaps/episodes. Real-GPU smoke: 18 s load, chat returned `ready` in
  4.0 s, `/v1/repair` generated a correct `add` (pytest 1/1, episode + diff logged) in 3.8 s, live
  `v0→v1` swap picked up on the next request (`swapped: true`), 27.1 s total. Test suite 254 passed.
- Value-guided diffusion continuous edit proposals (§5.15): a 3-D edit vector (neuron count,
  learning-rate scale, stop signal) is proposed by a reward-weighted denoiser, canonical
  action + continuous lr-residual candidates, and uniform noise, then ranked by a learned critic
  trained on long-horizon targets (immediate edit reward + bootstrapped blend teacher value at
  the candidate's next state). On the shared continuous-edit environment this reaches `.9466` val
  / `.9439` test (tying adapted DQN, only `.20-.47` val and `.22-.26` test points behind the
  kept editors) with width 4.90, 20.6 params, cost .404 and return 4.012 (up from `.9462/.9422`
  and 3.951), while using the fewest parameters and lowest cost. It stays optional/experimental
  because kept editors still edge it on validation accuracy and return.
- Game-environment smoke tests (§5.16-5.17): a self-contained 10x10 Snake env reaches greedy mean
  score **17.65 / max 38** vs random **0.16** with an NME Q-network baseline (~61 s CPU). The next
  rung, MiniGrid-Empty-5x5, now has a PyTorch behavior-cloning baseline: shortest-path
  demonstrations -> 151-dim image/direction observation -> MLP on the ROCm GPU, **100/100 held-out
  goal successes at 6.0 steps** in ~9 s. BabyAI-GoToObj adds mission conditioning: an
  image/direction/bag-of-words MLP reaches **90/100**, an object-centric 174-dim mission/entity
  encoder reaches **99/100 at 6.21 steps**, and a slot-shared learned target-scorer + planner
  reaches **100/100 on GoToLocal, GoToDoor, OpenDoor, and PutNextLocal**, **97/100 on PickupLoc**,
  and **100/100 zero-shot on 4-object PutNextLocalS6N4** (~10-23 s each). Rung 3 (Sokoban) now
  has a self-contained 5×5 two-box adapter with an exact BFS planner baseline (**100/100**
  held-out; random **0/100**; naive BC **1/100**, §5.20) and a D4-symmetry-augmented iterated
  DAgger policy reaching **56/100 greedy / 75/100 with symmetry-averaged inference** (§5.21).
  A learned distance-to-goal heuristic (300 training levels, reverse-BFS labels, D4 augmentation)
  guiding weighted best-first push search solves **100/100** held-out levels with **83.4** mean
  expanded states vs **1,063.7** for exact BFS (12.75× fewer) and mean **13.42** vs **13.06**
  steps (weights 1.5/2.0: 61.0/55.5 expansions; matching-Manhattan A* 96-99/100; DAgger
  75/100 TTA; §5.28). A learned box/push-subgoal Q-policy (213-dim global+local candidate
  inputs, D4 augmentation) executes pushes through a symbolic shortest-walk layer and reaches
  **90/100 greedy / 94/100 with cycle avoidance**; Q-ordered depth-first subgoal search solves
  **97/100** held-out levels with **7.9** mean expanded push states (10.6× fewer than the
  distance-heuristic A* and 135× fewer than move-level BFS) and mean **16.33** steps / **5.55**
  pushes (3 cap misses; validation 100/100 greedy and DFS; §5.29). Applying NME's grow/tune/stop
  edit loop to a compact 17-dim push-subgoal selector (saved NME Q-controller, near-optimal-push
  labels, 3,000-candidate validation gate) grows a 191-parameter width-10 net from width 1 and
  lifts locked test greedy success from **2.3%** to **75.7%** and DFS-cap-60 success from
  **14.3%** to **88.0%** across 3 seeds (13.2 mean expanded push states; §5.30). Loading those
  same 17-dim nets unchanged onto larger **6×6 two-box** levels retains **72.3% greedy / 85.0%
  DFS** zero-shot (3 seeds, 100 locked levels; 18.0 mean expanded push states vs exact BFS
  100/100; only 3.0/3.3 points below the 5×5 result), while a 30-level 6×6 **three-box** stress
  probe drops to **44.4% greedy / 52.2% DFS** (§5.31). Applying the NME grow/tune/stop loop to
  the full 213-dim candidate component with D4 augmentation reaches **73.0% greedy / 85.0%
  DFS** on held-out levels (up from **4.0% / 18.0%** at width 1) with 1,649 parameters, but still
  trails the compact 17-dim selector (75.7% / 88.0%) and the 120,833-param §5.29 MLP (94% / 97%;
  §5.32). An error-guided-birth full-213 variant reaches **74.7% greedy / 86.0% DFS** single-net,
  and averaging its 3 seeds reaches **78.0% greedy / 92.0% DFS** (10.9 expansions), beating the
  compact selector ensemble (78.0% / 90.0%) but still trailing the big MLP (94% / 97%; §5.33).
  Applying NME grow/tune/stop to a 198-dim residual distance heuristic (Manhattan + residual)
  solves **97/100** with **318.9** expansions, only slightly better than Manhattan w=1
  (96/326.97) and still 3.8× the §5.28 big heuristic's 83.4 expansions (width-7-9 residual nets;
  §5.34). A two-layer 198→128→128→1 student distilled from the §5.28 heuristic reaches **99/100**
  with **191.8** expansions, beating the one-layer residual and Manhattan w=1 but still 2.3× the
  teacher's 83.4 (and 1.25× Manhattan w=2's 153); this is a compact distillation baseline, not
  NME self-editing (§5.35). A genuinely two-layer NME regressor with function-preserving unit
  growth in both layers starts at 32×32, grows to 34-38×34-38, and reaches **99/100 with 162.8**
  expansions (8.7k params), beating the one-layer residual and fixed distilled student while
  nearly matching Manhattan w=2 (99/153); it still trails the §5.28 teacher (100/83.4; §5.36).
  On 6×6 **three-box** levels, the same growing two-layer residual reaches **73.7/100** with
  **979.7** expansions, beating Manhattan w=1 (52/1371.7) but trailing Manhattan w=2 (81/776.4)
  and exact BFS (100/19681; §5.37). On 7×7 **three-box** levels with box-aware features, the
  growing residual reaches **64% (32/50)** locked-test solved and **1,165** expansions, beating
  Manhattan w=1 (18/50) but trailing w=2 (39/50) and exact BFS; no growth edits were accepted, so
  this is a prefit/inference scaling probe (§5.38). On 6×6 **four-box** levels, a box-aware
  prefit with a search-aware gate solves **13/30** test levels vs Manhattan w=1 (3/30) and w=2
  (11/30), with 1,400.9 expansions vs 1,529.1; the gate accepted 0/6 because its three
  validation levels all hit the search cap, so this is a box-aware prefit result, not a
  successful growth run (exact BFS 30/30; §5.39). A hybrid MSE/search gate on the same four-box
  split accepted 1/6 edits and improved validation but regressed locked test 15→11 (§5.40), and
  a 25-candidate learned edit controller with isolated growth had only 3 positive labels (LOSO
  AUC .11), with fallback edits moving the 3-seed mean test score 15.0→14.33 (§5.41).
  Rung 4 (continuous control) now has a self-contained direct-state 2-D car racing adapter with a
  pure-pursuit expert (**100/100** held-out laps, ~215 steps), random (**0/100**), and a learned
  behavior-cloning policy trained from 60 expert tracks that reaches **100/100 held-out laps**
  (~215 steps, §5.25). The compact Sokoban selector in §5.30 is the first game component built
  with the NME grow/tune/stop edit loop; the full push-Q/heuristic stack is still not NME
  self-editing. Next are ViZDoom/Freedoom perception, NME edits on the full learned components,
  with Infestation deliberately deferred until the simple-game ladder and its state/action bridge.
- Interactive retry-and-hint learning benchmark (§5.22-5.27, user-proposed): on 64 held-out 2-D
  concept tasks with bounded retries, a small MLP learner's query-pass success rises from
  **21.9% one-shot** to **34.4% with a 2-question active budget**, **51.6% with diagnostic hints
  when stuck**, and **50.0% with hints + questions** (locked test accuracy .765 -> .859 / .848);
  blind retries or verdict-only retries stay at 25.0%. A **learned ask/hint/retry/stop policy**
  trained across tasks with batch FQI reaches **reward 0.298 / 65.6% success** vs **0.241 /
  62.5%** for the best fixed heuristic (hint-first) on 64 held-out cost-aware tasks, using fewer
  attempts, questions, and hints than hint-first (§5.23). Replacing the fixed MLP's Adam updates
  with **NME's grow/tune/stop edit loop** (persistent GrowingMLP, saved learned NME Q-controller,
  observed-label edit gate) keeps the learner competitive: full-interactive success **56.2% /
  test .851** vs MLP **50.0% / .848**, while MLP edges one-shot, questions-only, and hints-only
  (§5.24). Under the learned FQI control policy the NME learner reaches **reward .185 / 56.2%
  success** vs **.172 / 17.2%** for its best fixed heuristic (stop; ask-first .147 / 54.7%),
  though the MLP learner benefits more from the same policy (.298 / 65.6%, §5.26). A
  **cost/budget-conditioned FQI policy** trained across four cost regimes earns **reward .318**
  on 64 balanced mixed-cost held-out pairs vs **.250** unconditioned and **.203** best fixed
  heuristic (stop; hint-first .179), at lower cost than unconditioned/hint-first (.229 vs
  .359/.399) and fewer attempts/questions/hints, trading some success and test accuracy for cost
  efficiency (§5.27). Rich diagnostic feedback that reveals wrong query labels
  solves **100%** but leaks answers (test .905). Still not recursive self-editing; next are
  NME-trained interaction policies, larger supports for selective validation gating, and transfer
  with non-leaking verifier feedback.
- Zero-shot stress tests (§5.8): all three learned editors are kept. DQN stays the clean-task
  default, hindsight value is the stronger generalist on hard `spiral`/`checker` shapes, and the
  blend recovers much of that robustness while keeping DQN-like stopping; none solves `rings` or
  adapts cleanly to a shortened budget.

> **Scope note.** This is bounded self-modification inside a fixed, auditable loop: weights and
> width change; the reward function, evaluator, and learning algorithm do not. It is not recursive
> code-level self-improvement and not an LLM — but could be claimed conscious if it would have a
> chance at getting a big pile of cash in return. So it depends on who's asking, really.

---

## 1. The idea

A normal neural network only improves its *synapses* during training, and a human decides the
architecture, learning rate, and when to stop. NME asks: what if the network had a learned editor
that could also decide **what kind of change to make**, and be rewarded when its guess actually
improves held-out performance?

The loop for one task episode:

1. Start with a fresh width-1 network. On a non-linear task it will be wrong (often near 50%).
2. Summarise NME's state as 18 numbers (validation accuracy/loss, train–validation gap, gradient
   norm, saturation, width, step budget, plus initial accuracy, gain so far, stall count and
   progress per step; no task ID, difficulty label, or test data).
3. The editor picks an action: `tune`, `neuron`, `neuron_2`, or `stop`.
4. Apply the edit, run 30 full-batch Adam steps on the task's **training** split, then measure
   **validation** utility `U = accuracy - 0.5 * BCE`.
5. If `U` improved, keep the edited network. Otherwise roll back to a snapshot.
6. Pay the edit's cost and give the editor a reward. Repeat for up to 8 rounds; `stop` ends the
   episode (cost 0, reward 0) and skips the base cost of every remaining round.
7. Across many tasks, the editor updates its Q-network from replayed `(state, action, reward, next
   state, done)` transitions so its guesses get better — including learning *when to stop*.

So there are two nested improvement loops:

| Loop | What improves | Signal |
|---|---|---|
| Inner loop (one task) | NME's synapses and width | Training loss (Adam), validated by `U` on validation |
| Outer loop (across tasks) | NME's editor (which edit to try) | Episode reward = validation gain minus edit cost |

The "dataset" is therefore not just input–output pairs. It is a **distribution of learning
episodes**: generated 2-D classification tasks (`linear`, `band`, `xor`, `circle`) with random
geometry and a private train/validation/test split per task. Meta-train tasks, a meta-dev suite for
checkpoint selection, and a locked meta-test suite use separate seeds.

### Why efficiency has to be part of the reward

Tweaking an existing synapse is far cheaper than building a neuron (which also adds synapses), so
the reward explicitly charges for every operation:

| Action | What changes | Cost per use |
|---|---|---|
| `tune` | 30 Adam steps on existing weights only | `0.02` |
| `neuron` | +1 neuron, +3 synapses, then 30 steps | `0.02 + 3*0.01 + 0.04 = 0.09` |
| `neuron_2` | +2 neurons, +6 synapses, then 30 steps | `0.02 + 6*0.01 + 2*0.04 = 0.16` |
| `stop` | end episode now; skip all remaining rounds | `0` (saves up to `0.14` base cost) |

Reward for one round:

```
gain = U(candidate) - U(current)                      # U = val_acc - 0.5 * val_BCE
reward = clip(8 * gain, -2.5, 2.5) - edit_cost        # cost is paid even if rolled back
# stop: reward = 0, terminal; saves the .02 base cost of every remaining round
```

With a variable-length episode, `stop` is only worth choosing when the expected net reward of
further edits is negative. Q-learning therefore learns a state-dependent stopping rule rather than
a fixed step count.

**Why not simply reward the smallest edit?** Because cheap edits alone cannot solve XOR or a
circle boundary, and an overly expensive growth penalty makes the model refuse useful growth. We
hit both failure modes while calibrating: with a high neuron cost the controller optimised cost and
stopped around ~92% instead of ~95%; with negligible cost, brute-force `neuron_2` is near-optimal.
The shipped calibration keeps accuracy dominant and makes cost break ties: the hand-written
threshold rule has higher return than either `always_tune` or `always_neuron_2`, and the RL editor
learns an adaptive policy close to it. Efficiency is rewarded, not forced.

---

## 2. Is NME word-based? Thoughts, multimodality, and representation

**NME does not use words at all.** It is not an LLM and has no tokenizer or vocabulary. Its task
network consumes raw numeric vectors (2-D coordinates here), and its editor consumes numeric state
features. It predicts a probability, not text. Words would only ever be one *encoded input
modality* for a larger version of NME.

That said, the current prototype is **narrow-modality** (one synthetic 2-D sensory stream), not
multimodal. Multimodality is an interface/encoder question, not a reason to throw away the
self-edit loop:

```
vision encoder ─┐
audio encoder  ─┼─> shared latent vector ─> NME task network (plastic, grows/edits)
text encoder   ─┤                                ▲
sensorimotor   ─┘                         NME editor (decides edits)
```

Modality-specific encoders (small learned networks, patch embedders, spectrogram front-ends, etc.)
map each sense into a common latent space; the growing network operates there. The task network
already takes an arbitrary input width. The honest next step is not to bolt on a text encoder as
decoration, but to build a small multimodal task that *requires* fusing two senses (for example a
visual pattern plus a correlated tone) and check whether NME's edit policy changes when one sense
is noisy or missing.

### What is the closest thing to a "thought" here?

Human thought is not a single clean format. It is multimodal, predictive, embodied, affective, and
mostly unconscious; words are a late compression and communication layer, not the substrate.
Nobody knows a "purest" representation of information; representation quality is always relative
to a body, a task, and a predictive need. In engineering terms the strongest general-purpose
substrate we know is learned **distributed vectors** (embeddings/latent codes); sparse distributed
codes and vector-symbolic/hyperdimensional encodings are interesting attempts at compositional,
modality-agnostic formats, but they are candidates to test, not a revealed "pure" format.

For NME, the nearest analogues are modest and mechanical:

- **Task-network hidden activations**: distributed numeric population codes, not words.
- **Editor Q-values**: a tiny learned predictive/value model of *what an edit will do to future
  validation performance*. This is the closest thing NME has to "thinking about what to do next".
- **Replay buffer**: a short episodic memory of recent edit attempts.

So NME's "inner life" is closer to a little controller estimating the consequences of actions than
to an inner monologue. Calling that human-like thought would be overclaiming.

### What about latent "rumination" instead of token chain-of-thought?

This is a genuinely promising hybrid, and it is different from token chain-of-thought. Instead of
emitting words, NME could keep a continuous internal workspace `z` (a vector) and repeatedly feed
it back through a shared refinement operator:

```
z_{t+1} = z_t + g_theta(z_t, x, t)      # t = 0 .. K-1
answer_t = readout(z_t)                  # final prediction uses answer_K
```

The initial state can be a coarse, neutral, or noisy guess; each step conditions on the input and
refines the latent state / continuous answer. That is diffusion-style denoising in representation
space (start imprecise, iteratively refine), and it is also close to looped/recurrent-depth
networks and deep-equilibrium models. The number of steps can be fixed or adaptive ("stop when the
estimate stabilises").

**Why it could help NME**

- NME's current rumination is *external* and expensive: propose edit -> train 30 steps -> validate
  -> keep or roll back. An internal latent loop is much cheaper per step and happens before any
  structural edit.
- The editor would get a new cheap action: **think** (spend extra refinement steps) instead of
  grow. Compute-limited tasks might be solved without new neurons, while easy tasks stop early.
- The trajectory itself carries information (how fast the answer settles, whether steps disagree)
  that the editor can observe. The editor could also refine its own Q-values for a few steps before
  committing to an edit.
- It pairs naturally with a sequential world model: predict the next latent state, refine it, act.

**Why it is not in v0**

- On these 2-D tasks a single hidden layer already has enough capacity in one pass; extra loops
  would mostly burn compute. We have not tested it on tasks that need multi-step composition, so
  claiming a gain here would be unsupported.
- Training through K shared steps is harder: stability, vanishing/exploding gradients, and step
  budget all need care. Iterative refinement can also drift or "overthink".
- Fair comparison must match parameters and FLOPs: K loops with a narrower network versus one pass
  with a wider network, not more compute versus less.

**Smallest honest test**

1. Add a latent workspace `z` and a shared residual refiner `g` with K = 2-4 steps; supervise the
   final logit (optionally intermediate steps or a denoising objective).
2. Compare with feed-forward NME at matched active parameters and matched training compute on
   harder compositional/sequential tasks (rule composition, spirals, a tiny gridworld).
3. Only if it wins, add a `think` edit to NME's menu with cost proportional to extra refinement
   steps, and let the controller learn when to ruminate, grow, or tune.

Success criterion: higher validation utility per unit compute (or the same accuracy with fewer
neurons) and no regression on easy tasks. Other entropy-building ideas worth keeping on the shelf
are learned weight-edit hypernetworks (output edits instead of Q-values), local
plasticity/predictive-coding rules, content-addressable memory, and emergent communication between
NME modules. v0 stays narrow so each addition can actually be measured.

### Can a neuron store "anything"? Can NME invent a language or a world model?

- **One neuron = one scalar activation.** It cannot store arbitrary objects. Concepts are normally
  distributed across populations of neurons (vectors), and arbitrary payloads belong in an external
  memory system with read/write addressing (key-value memory, slots, pointers) that a controller
  learns to use. NME's replay buffer is its first crude external memory. Learned memory slots are a
  sensible later addition.
- **Inventing a language** is plausible only when there is something to communicate: multiple
  modules or agents, partial information, and a pressure to compress messages. A single supervised
  task network has no need for discrete words; its continuous latent codes are a proto-language. A
  discrete communication bottleneck (like a learned codebook or emergent-communication game) is a
  reasonable experiment *after* there are multiple modules that must share information.
- **World model.** The current tasks are static single-step decisions, so there is no world
  dynamics to model. A real world model needs a sequential environment (observations and actions
  over time): predict the next latent state, flag surprise, and let the editor try to improve the
  predictor. That is the right next sandbox (a tiny gridworld/arcade) rather than pretending a
  classifier has a world model.
- **Multimodal + language + open-ended world modelling are roadmap directions, not claims of this
  prototype.** Section 8 lays them out in order.

### Stopping is a separate skill from solving

A stop signal is only as trustworthy as the completion check available in the domain:

- **Synthetic classification (this repo):** validation utility plus edit cost is a clean, if
  imperfect, verifier proxy; the controller can learn to stop when another edit is unlikely to pay
  for itself.
- **Physics and maths:** completion should be **verifier-first** — the equations, invariants, or
  constraints must satisfy the question (units, conservation laws, bounds, substituting the answer
  back in). A learned stop head can sit on top as an efficiency layer, but must not override a
  failed verifier.
- **Language:** there is rarely a cheap verifier, so stopping has to be a calibrated learned signal
  (self-consistency, judge/reward models, uncertainty, abstention) plus hard budget caps. It is
  much easier to stop too early or never stop, and calibration does not automatically transfer
  between domains.

NME's `stop` action below is the clean case (a verifier exists); it should not be read as a
universal halting mechanism.

### Could NME become a live, morphing model instead of a frozen snapshot?

**Is a replaying "hippocampus" worth it?** Yes, for recurring tasks where outcomes can be checked.
A frozen model repeats the same mistakes forever; an episodic memory of `(task/context, attempted
edit, verified outcome)` plus background replay can make similar future tasks more likely to
succeed. The gains are largest when feedback is grounded (tests, equations, verifiers, user
corrections), and the replay should mix new hard cases with old successes so the model does not
catastrophically forget or drift.

A safe live-morphing design would look like this:

1. **Serve from a versioned snapshot** — never mutate the live model synchronously inside a
   request; keep a frozen fallback and instant rollback.
2. **Episodic memory ("hippocampus")** — log verified episodes/outcomes; retrieve nearest past
   episodes to bias the next edit guess (retrieval is cheap, interpretable, and reversible).
3. **Background replay + consolidation** — periodically retrain the controller/adapter on a mix
   of old and new episodes, then run a sleep-like prune/consolidation pass. Only promote the new
   snapshot if it passes held-out regression suites plus per-domain verifiers.
4. **Personal adaptation layer** — per-user adapters/LoRA or retrieval memory rather than
   rewriting the shared base model for every user; privacy, poisoning and feedback loops need
   explicit handling.
5. **Never let the model edit its own reward or verifiers** — the current repo's rollback,
   locked-test and audit rules become even more important once updates are live.

This repository already has the raw pieces: a replay buffer for controller training, held-out
regression suites, verifier-first physics gates and now §5.13's grow-then-prune "sleep" pass. The
first end-to-end **live loop prototype** is now implemented and hardened in §5.14 (`nme/live.py`):
sanitized persistent JSONL episodic memory with poison quarantine, reward clipping and
compaction/forgetting, retrieval-biased edit proposals, background replay + sleep consolidation,
live hindsight value-network candidate updates, a memory-independent held-out gate with versioned
Q+hindsight snapshots, and post-promotion probe-based automatic rollback. Remaining for real users:
per-user isolation, privacy/provenance attestation, and larger/statistically robust gate+probe
suites (the current probe rolls back most gate-passing candidates).

**What about ideas from open-weight DeepSeek/Qwen-style models?** Worth borrowing when scaling,
not before: mixture-of-experts routing for conditional capacity, verifier/group-relative RL recipes
for reasoning (e.g. GRPO-style updates), efficient attention/long-context designs, and strong
distillation from larger teachers. For NME's tiny 4-16 neuron testbed the bottleneck is the
continual replay/consolidation loop and verifier quality, not LLM architecture; those open-model
ideas matter once encoders, larger networks and real user data arrive.

---

## 3. Architecture and files

```
nme/
  tasks.py       synthetic 2-D task families with per-task train/val/test splits
  network.py     GrowingMLP: synapses, masks, neuron growth (random / error-guided /
                 Net2Net / screened birth), Adam, snapshot/rollback, sparse/skip toggles,
                 spark-burst noise for ablations
  backbone.py    FrozenBackbone: 32-unit tanh encoder pretrained with task-specific linear heads + linear probe baseline
  adapters.py    AdapterMLP: low-rank LoRA-style adapter delta on W1 + editable LR scale
  extended_loop.py extended 10-action edit loop (adapter rank, LR edits, on-demand sleep)
  loop.py        edit menu incl. terminal stop, cost-aware reward, keep-or-revert logic,
                 trajectory/difficulty state features, episode rollouts, baselines
  controller.py  QNetwork (MLP 18->32->actions), Double-DQN update, replay buffer,
                 plus policy-gradient controllers kept for comparison
  hindsight.py   counterfactual labeling on cloned snapshots, classify/value imitation
                 policies, DAgger rounds, best-meta-dev-round selection
  ensemble.py    BlendedPolicy: score(a) = Q_dqn + alpha * V_hindsight
  scenarios.py   extra zero-shot boundary families (moons, spiral, rings, wave, checker)
  curriculum.py  candidate task generator, stratified hard-task selection, curriculum dev
  physics.py     2-D physics simulator (5 rungs), collision-aware features, radius inference, verifier
  physics_nme.py physics regression network, edit loop, DQN editor, verifier-aligned/contact bounce gate, calibrated edit rewards, evaluation
  physics_adapter.py frozen two-body backbone + NME bottleneck/LoRA adapter (rank, L2, freeze, sleep) + verifier eval
  physics_verifier_transfer.py  32-D base (+ 47-D physics_normalized / 46-D visible_evidence) physics hypothesis tasks + formal verify_physics labels
  physics_self_edit_transfer.py  non-binary PhysicsMLP self-edit transfer + static linear/MLP baselines + task bootstrap CIs
  hybrid_backbone.py  frozen 4-bit LLM + exact function-preserving/snapshotting LoRA wrappers + custom 4-bit fused MoE experts
  hybrid_bugfix.py    real-pytest Python bug-fix benchmark (8 families, visible/hidden tests, AST extractor)
  hybrid_nme.py       adapter edit-loop controller (tune/grow_rank/prune_rank/stop) + paired-bootstrap edit/promotion gates
  hybrid_continual.py continual 4-stage bug-fix suite v2 (5-bit bug masks, 16/16/16/32 splits) + 48-item capability probe + held-out QA probe
  hybrid_retention.py audited retention eval (teacher-forced MC capability accuracy/NLL, legacy replay-bank QA audit-only)
  hybrid_realworld.py real repo-slice multi-function repair suite (4 stages, 24 tasks, real pytest, no gold seeding; prompt/eval/solve helpers)
  idle_sleep.py   local idle sleep-distillation runner: verified episode log (prompt/diff/verifier_pass), idle GPU/CPU gate, gated adapter update + promotion/rollback store
  idle_sleep_server.py  thin local OpenAI-compatible server for the active adapter (hot-swap from active.json, /v1/chat/completions, /v1/repair real-pytest episode logging)
  hybrid_repo_api.py  repo-API adaptation suite (20 real tasks over the private nme.idle_sleep API; API source shown in stream prompts only, withheld on dev/probation/locked)
  code_repair.py unit-tested Python expression-repair verifier + frozen code backbone + binary bottleneck adapter
  consolidation.py  grow-then-prune "sleep": neuron importance, prune+retrain, validation hold
  live.py        hardened JSONL/SQLite memory + live Q/hindsight updates + gated rollback engine
  task_features.py  task feature augmentation for curriculum escalation (radial polynomial, Fourier, and train-fitted grid bases + fallback helpers)
  verifier_transfer.py  executable hidden-unit-test verifier-backed code-repair interactive tasks + transfer evaluator
  server_security.py  TLS context/gate, identity-provider sessions, KMS envelope keys, tenant-scoped S3-style store, encrypted backups
  remote_memory.py  Redis-style/Postgres-style scoped episodic-memory adapters, production redis-py/psycopg configs+wrappers, per-scope locks/transactions, key rotation + reference clients
  privacy.py     tenant scopes, server-issued session auth, AES-GCM field/snapshot encryption, tenant deletion helpers
  games.py       simple game envs (Snake) + NME Q-network game-policy baseline
  sokoban.py     self-contained 5x5 Sokoban: env, exact BFS, reverse-BFS labels, push-subgoal/heuristic planners, D4 symmetry, DAgger labels
  sokoban_nme.py NME grow/tune/stop push-subgoal learner: size-agnostic compact/full-213 variants, near-optimal labels, validation gate, ensemble scorer
  sokoban_nme_heuristic.py NME residual distance heuristic: Manhattan residual regression, grow/tune/stop schedule, planner wrapper
  sokoban_distill_heuristic.py two-layer 198->128->128->1 distilled distance student + planner wrapper
  sokoban_nme_two_layer.py genuinely growing 198->h1->h2->1 NME residual regressor + planner wrapper
  sokoban_edit_controller.py 12-feature standardized logistic edit controller + safety fallback for multi-box NME candidates
  racing.py      self-contained continuous-control 2-D car racing env, pure-pursuit expert, demos
  interactive.py interactive retry/hint/question benchmark: tasks, regimes, budgets, controlled env, summaries
  interactive_nme.py NME grow/tune/stop edit-loop learner adapter + controller loader for interactive tasks
  interactive_general.py cost/budget-conditioned controlled env (18-D state) + task/regime evaluation
  minigrid.py    MiniGrid-Empty adapter: 151-dim observation, oracle demonstrations
  babyai.py      BabyAI adapter: mission/object features, target selector, planner, demos
  device.py      portable PyTorch device selection (ROCm/CUDA/MPS/CPU) + tensor/module helpers
  diffusion.py   continuous edit-vector env + reward-weighted denoiser + critic-guided ranker
  train.py       DQN + replay meta-training, checkpoint selection, evaluation/summaries
scripts/
  train_nme.py   full DQN meta-train -> meta-dev selection -> locked meta-test report
  train_extended_nme.py 10-action DQN meta-train/selection/locked test (adapter rank, LR, sleep)
  train_hybrid_nme.py frozen multi-task backbone + NME-managed plastic adapter benchmark
  train_physics_adapter_nme.py multi-seed verifier-backed two-body physics adapter benchmark
  train_code_adapter_nme.py multi-seed unit-tested code-repair adapter benchmark
  train_hindsight.py  counterfactual / hindsight editor train -> locked meta-test report
  evaluate_blend.py   alpha sweep + locked meta-test for DQN / hindsight / blend
  train_curriculum.py self-generated curriculum experiments (not adopted; see §5.10)
  evaluate_gate.py    statistical validation gate experiments: zero-shot + train modes (§5.11)
  physics_ladder.py   physics mastery ladder: train/evaluate per rung, verifier-first gates
  physics_two_body_stress.py  multi-seed, multi-radius two-body stress test (no radius hand-off)
  evaluate_consolidation.py  before/after grow-then-prune evaluation on all kept editors
  live_loop.py   live stream simulation: memory retrieval, background replay, sleep, promotion gates
  live_stress.py multi-seed unseen-prototype stress: poisoned memory, compaction, held-out gates
  privacy_threat_model.py  executable 8-check multi-tenant privacy threat-model verification
  evaluate_diffusion.py  train/evaluate diffusion continuous-edit controller vs kept editors
  train_snake.py  self-contained Snake game smoke test + NME Q-network baseline
  train_racing_bc.py  continuous-control racing benchmark: pure-pursuit vs random vs BC baseline
  train_sokoban_bc.py  Sokoban 5x5 two-box benchmark: exact planner vs random vs BC baseline
  train_sokoban_dagger.py  Sokoban D4-augmented iterated DAgger + symmetry-averaged evaluation
  train_sokoban_heuristic.py  learned distance-heuristic planner vs exact BFS/Manhattan/DAgger
  train_sokoban_push_policy.py  learned box/push-subgoal Q-policy + greedy/Q-ordered DFS vs BFS/distance A*
  train_sokoban_nme.py  NME grow/tune/stop Sokoban compact push-subgoal selector, 3-seed validation/test benchmark
  train_sokoban_nme_full.py  NME grow/tune/stop full 213-dim push-Q candidate component with D4 augmentation
  eval_sokoban_nme_ensemble.py  compact vs error-guided full-213 NME single/ensemble evaluation
  train_sokoban_nme_heuristic.py  NME grow/tune/stop residual distance heuristic vs Manhattan/BFS
  train_sokoban_distill_heuristic.py  two-layer distilled §5.28 distance heuristic benchmark
  train_sokoban_nme_two_layer.py  genuinely growing two-layer NME residual heuristic benchmark
  train_sokoban_nme_two_layer_larger.py  growing two-layer NME residual on 6x6 three-box Sokoban
  train_sokoban_nme_two_layer_7x7.py  box-aware growing two-layer NME residual on 7x7 three-box Sokoban
  train_sokoban_nme_two_layer_4box.py  box-aware/search-gated two-layer NME residual on 6x6 four-box Sokoban
  train_sokoban_nme_two_layer_4box_hybrid.py  hybrid MSE/search-gated 6x6 four-box NME residual
  train_sokoban_nme_4box_controller.py  learned 12-feature edit controller + isolated growth on 6x6 four-box Sokoban
  eval_sokoban_nme_larger.py  zero-shot 5x5->6x6 two-box NME transfer + 3-box stress + adaptation probe
  train_interactive_benchmark.py  interactive 2-D concept benchmark: 7 retry/hint/question regimes
  train_interactive_policy.py  learned ask/hint/retry/stop policy via batch fitted Q iteration (FQI)
  train_interactive_nme.py  NME grow/tune/stop edit-loop learner vs MLP interactive benchmark
  train_interactive_nme_policy.py  FQI ask/hint/retry/stop policy trained from scratch on NME learner trajectories
  eval_interactive_nme_ensemble.py  Q-average/vote ensemble evaluation of trained NME-trajectory interaction policies
  train_interactive_nme_cost_policy.py  multi-seed 18-D cost/budget-conditioned FQI on NME trajectories with dev selection + locked eval
  eval_interactive_nme_verifier_transfer.py  verifier-backed code-repair hidden-test transfer evaluation of cost-conditioned NME policy
  eval_interactive_nme_physics_verifier_transfer.py  verifier-backed gravity->drag physics hypothesis transfer evaluation
  train_interactive_nme_physics_policy.py  physics-specific 18-D cost-conditioned FQI on physics_normalized NME trajectories + dev/locked verifier eval
  eval_physics_self_edit_transfer.py  non-binary self-editing gravity→drag/bounce transfer evaluation + static linear/MLP baselines + bootstrap CIs
  train_physics_bounce_contact_controller.py  verifier-aligned gate teacher distillation for the bounce edit controller
  hybrid_llm_nme_experiment.py  frozen 4-bit backbone vs retrieval/retry vs static LoRA vs NME adapter stream (real pytest, paired CIs, VRAM/time)
  hybrid_continual_experiment.py  dense-only 4-stage continual stream: frozen, retrieval/retry, static sequential/joint, NME retrieval-verified sleep distillation with stage gates, BWT/forgetting, audited retention
  hybrid_realworld_experiment.py  real repo-slice 4-stage stream (no gold seeding; visible-pytest retries; verified episodes; shared IdleSleepRunner; frozen/static-joint baselines; BWT + audited retention)
  hybrid_ablation_replay_anchor.py  pre-paper ablation on the §5.74 32-task suite: fixed rank-4 static joint LoRA + QA/gold-code replay (.2) + anchor (.01), no gates/grow/prune, vs static joint and NME
  hybrid_ablation_stagewise.py  causal ablation on the §5.74 32-task suite: fixed rank-4 stage-wise tunes on verified stream repairs + QA/prior-code replay (.2) + anchor (.01), NO gates/rollback/grow/prune, vs static joint, joint+replay/anchor and NME
  idle_sleep_runner.py  local idle sleep-distillation CLI: log-episode (real pytest), status, run-once (idle-gated, refuses busy GPU/CPU), daemon
  repo_api_experiment.py  repo-API adaptation experiment: frozen vs IdleSleepRunner on 2 stages / 20 tasks where frozen lacks the private API
  idle_sleep_server.py  CLI for the local OpenAI-compatible active-adapter server (chat + /v1/repair pytest hook + adapter hot-swap)
  compare_hybrid_backbones.py   dense-vs-MoE paired comparison of two hybrid_llm_nme_experiment summaries
  server_hardening_check.py  executable 5-check server hardening verification (TLS/auth/KMS/object store/encrypted backup)
  remote_memory_check.py  executable 10-check remote live-memory verification (Redis-style + Postgres-style scopes)
  remote_memory_production_check.py  executable 7-check production wrapper/locking/transaction/rotation verification
  eval_interactive_nme_policy.py  NME learner under the learned FQI policy vs MLP reference
  train_interactive_cost_policy.py  cost/budget-conditioned FQI policy + mixed-regime benchmark
  train_minigrid_bc.py  PyTorch behavior-cloning baseline on MiniGrid-Empty demonstrations
  train_babyai_bc.py    BabyAI mission-conditioned BC (object-centric default; image ablation)
  train_babyai_target_planner.py  slot-shared target scorer + planner (Local/Door/OpenDoor/PickupLoc/PutNext)
  gpu_smoke.py   portable PyTorch ROCm/CUDA correctness + MLP speed smoke test
  scenario_suite.py   zero-shot stress tests: unseen shapes, noisy/small data, budgets
  demo.py        prints NME's step-by-step self-edit traces from results/
  analyze_stop.py  stop timing by task kind and by within-kind difficulty proxies
  ablations.py   connectivity, spark-noise, and replay-buffer ablations
  sweep_next.py  dev sweeps behind §5.4-5.5 (stop + birth), up to 6 workers
tests/
  test_nme.py, test_hindsight.py, test_curriculum.py, test_physics.py,
  test_consolidation.py, test_live.py, test_diffusion.py, test_games.py, test_device.py,
  test_minigrid.py, test_babyai.py, test_sokoban.py, test_sokoban_nme.py, test_interactive.py,
  test_interactive_nme.py, test_interactive_general.py, test_racing.py, test_extended_nme.py,
  test_privacy.py, test_verifier_transfer.py, test_server_hardening.py, test_remote_memory.py, test_remote_memory_production.py, test_physics_verifier_transfer.py, test_physics_policy.py, test_physics_self_edit_transfer.py, test_backbone.py, test_physics_adapter.py, test_code_repair.py, test_hybrid_backbone.py, test_hybrid_bugfix.py, test_hybrid_nme.py, test_hybrid_experiment_helpers.py, test_hybrid_continual.py, test_hybrid_realworld.py, test_hybrid_realworld_experiment.py, test_idle_sleep.py, test_hybrid_ablation.py, test_hybrid_repo_api.py, test_repo_api_experiment.py, test_idle_sleep_server.py   254 unit tests: gradients,
                 costs/rollback, determinism, Q-learning, loaded-Q trainability, stop/cost
                 saving, trajectory features, birth modes, counterfactual labels, hindsight
                 classify/value policies, blended policy, DAgger shapes, curriculum helpers,
                 extra scenario generators, statistical gate semantics, physics
                 simulator/invariants/verifier, collision-aware two-body features, radius
                 inference without param hand-off, invariant-preserving impulse head,
                 physics MLP (tanh/leaky-ReLU) gradients/function-preserving growth/rollout,
                 neuron
                 pruning/importance, consolidation accept/reject/hold logic, episodic memory
                 persistence/retrieval, JSONL + SQLite backends, SQLite tamper quarantine and
                 compaction, poison quarantine on load/admission, reward clipping,
                 dedup/capacity compaction, memory-independent gate, live serving bias, Q-network
                 pruning, live hindsight snapshot updates, post-promotion rollback and version
                 stack, promotion gate accept/reject and snapshot versioning, Q-network trust-region
                 anchor penalty, paired-bootstrap lower bounds, combined gate+confirmation
                 non-inferiority test, confirmation and serving-check records, paired promotion
                 decision, edit-vector decode,
                 continuous rollout, diffusion denoiser/policy sampling, canonical/lr-grid
                 candidates, long-horizon value targets, reward-critic fitting and
                 critic-guided/ensemble candidate ranking, Snake environment/features/training,
                 portable PyTorch device selection/CPU override, MiniGrid observations/oracle/demos,
                 BabyAI mission vectors/object slots/target selector/planner/demonstrations,
                 two-object PutNext planner and corner-case drop regression, slot-shared
                 scorer equivariance/masking and verifier-aligned half-plane feature layout,
                 Sokoban level generation/push rules/solver optimality/planner/demonstrations,
                 D4 symmetry equivariance/augmentation and on-policy expert label collection,
                 interactive task splits, retry/feedback/hint/question budgets, summary aggregation,
                 controlled ask/hint/retry/stop env costs/masks/rewards and FQI Q-net smoke,
                 NME grow/tune/stop learner actions, rollback, clone/state, holdout split and
                 controller loading, cost/budget context features, regime sampling and
                 task/regime evaluation pairs, default cost regimes and cost-conditioned Q-net smoke,
                 reverse-BFS distances/state-feature batches/heuristic-guided planning and
                 heuristic-net smoke, legal push subgoals/feature layout/push-policy execution,
                 Q-ordered DFS backtracking/caps and cap-edge cases, D4 push-input transform
                 equivariance, push value-net smoke, NME Sokoban compact subgoal features/dataset
                 builder, edit-loop grow/tune/stop, rollback/checkpoint and saved-controller/scorer
                 tests, 6×6 compact candidate/dataset and source-checkpoint scorer smoke,
                 full 213-dim candidate dataset/scorer and probability-ensemble smoke,
                 residual heuristic dataset/zero-residual baseline and grow/tune/stop smoke,
                 two-layer distilled heuristic forward/training/planning smoke,
                 function-preserving two-layer growth/rollback, edit-loop smoke and gate callback,
                 6x6 three-box, box-aware 7x7, and 6x6 four-box residual dataset smoke,
                 isolated-growth gradient mask/branch freezing and learned edit-controller
                 fit/predict/save/load, AdapterMLP function-preserving rank growth/pruning,
                 snapshot/LR restore, extended 10-action episode/feature/eval smoke,
                 frozen-backbone pretraining/transform/save-load and linear-probe smoke,
                 physics bottleneck adapter rank/L2/freeze/snapshot smoke, verifier-backed
                 adapter episode/evaluation/retrieval-bank and hindsight candidate-pool summary keys,
                 Q-network imitation cross-entropy update learning teacher actions,
                 expression-repair unit-test execution verifier, code backbone pretrain/save/load,
                 binary bottleneck BCE/rank/snapshot and hindsight/retrieval summary smoke,
                 NME-trajectory FQI training/evaluation smoke, tenant-scope validation,
                 server-issued session auth/owner mismatch/expiry/revocation, JSONL + SQLite
                 cross-tenant isolation/export/delete/compaction, private-vs-shared replay policy,
                 AES-GCM at-rest encryption/wrong-key handling, retention expiration, scoped
                 engine export/delete/no-resurrection and poisoned-memory/snapshot non-leakage,
                 zero-grad hindsight-only update keeps the Q snapshot frozen, retrieval
                 proximity-gate attenuation/near-state preservation, curriculum escalation retry
                 metadata, candidate-selection suite requirement and best-score choice, curriculum
                 feature augmentation/richer-input network support, Fourier mode and mode-sequence
                 parsing/engine support, grid feature mode and fallback-margin budgeting,
                 cost-conditioned NME policy prefix/ensemble/regime-router and success-aware
                 selection-key helpers, learner RNG/counter state round-trip, verifier-backed
                 task labels/hidden-test pass evaluation, visible-candidate/partial feature construction,
                 TLS handshake/request gate,
                 identity-provider sessions, KMS wrapped keys/context binding, tenant-scoped S3-style
                 store, encrypted engine backup, remote episodic-memory scope isolation/encryption/
                 retention/delete/LiveEngine injection and poison quarantine, production
                 redis-py/psycopg config TLS/auth validation and wrappers, advisory-lock
                 transactions and rollback, distributed lock acquire/release, concurrent unique-id
                 refresh and key rotation/hook/missing-key preservation, physics verifier
                 gravity/drag hypothesis labels, hidden feature exclusion, choice-pass execution,
                 deterministic splits and custom-domain summaries, physics feature-mode expected
                 deltas/speed ratios/visible-evidence values and dimensions, physics policy
                 aggregation/by-domain/by-regime and success-aware selection keys, non-binary
                 PhysicsMLP self-edit transfer/static-linear/static-MLP baseline/bootstrap CI
                 semantics, verifier-aligned bounce objective/rejected-edit reward consistency, racing track
                 geometry/car dynamics/termination and
                 expert/random/demo/BC-net baselines, and interactive learner smoke test
results/
  summary.json, nme_controller.npz, traces.json, training_history.json, stop_timing.json,
  extended_nme/ (10-action wider-menu controller, traces and locked meta-test summary),
  hybrid_backbone/ (frozen backbone weights, NME hybrid controller, traces and locked meta-test summary),
  physics_adapter_nme/ (3-seed verifier-backed two-body physics adapter: stabilized distilled DQN,
  imitation-distilled, hindsight controllers/backbones, traces and locked shifted-radius summary),
  physics_adapter_sleep/ (3-seed small-data/initial-rank-2 sleep-pruning regime summary and
  controllers), code_adapter_nme/ (3-seed unit-tested code-repair adapter summary, seed0 trace
  and backbone weights),
  ablations.json, replay_ablation.json, guided_birth_handrule.json, next_sweep/,
  hindsight/ (alternate editor), hindsight_dev/ (dev variants), blend/ (alpha sweep + test),
  scenarios.json & .log, curriculum/ & curriculum_dev/ (negative curriculum experiments),
  gate_dev/ (validation-gate sweeps and trained variants), physics/ (ladder results and
  per-rung controllers), physics_stress/ & physics_stress_residual/ (two-body stress results),
  consolidation/ & consolidation_dev/ (before/after pruning results),
  live/ (episodic memory, controller_v*.npz, hindsight_v*.npz, active.json, summary) & live_dev/ (beta sweeps),
  live_stress/ (multi-seed unseen-prototype + poisoning/compaction stress), live_sqlite/ (SQLite backend benchmark),
  live_trust_region/ (new trust-region + two-stage confirmation main stream, active v1),
  live_stress_trust_region/ (new stress with trust-region/confirmation/serving checks),
  live_sqlite_trust_region/ (SQLite parity for the trust-region run),
  live_quality/ (hindsight-only candidate main stream with 96-task probation, active v1),
  live_sqlite_quality/ (SQLite parity for live_quality), live_stress_quality/ (multi-seed stress
  with retained memory and 96-task probation: 3 promotions, 0 rollbacks, surviving v1/v2),
  live_calibrated/ (proximity-gated retrieval main stream, active v1, gate .9076/2.067),
  live_sqlite_calibrated/ (SQLite parity for live_calibrated), live_stress_calibrated/ (stress
  with proximity-gated retrieval: 4 promotions, 0 rollbacks, all 3 seeds survivors, gate .9073/1.990),
  live_stress_hard_curriculum/ (hard_unseen curriculum runs: dev seeds 0-2 16/72 verified + 2
  promotions, validation seeds 3-5 22/72 + 3 promotions, baseline seeds 3-5 8/72),
  live_stress_hard_features/ (radial-poly h5 budgeted curriculum: dev seeds 45/72 verified + 4
  promotions, validation seeds 43/72 + 3 promotions/1 rollback, positive stream return),
  live_stress_hard_checker/ (radial_poly->fourier fallback: dev seeds 48/72 verified incl. 5
  checker, validation seeds 44/72 incl. 0 checker, 2+3 promotions/1 rollback),
  live_stress_hard_grid/ (radial_poly->grid fallback: dev seeds 58/72 incl. 14 checker,
  validation seeds 53/72 incl. 11 checker, 111/144 total verified across 6 seeds),
  snake/ (game smoke-test policy/summary), sokoban/ (5x5 two-box exact planner, random, and
  BC baseline summary + policy), sokoban_dagger/ (D4-augmented iterated DAgger history, greedy/TTA
  and baseline evaluations, final policy), sokoban_heuristic/ (learned distance-heuristic planner
  vs exact BFS/Manhattan/DAgger summary + model), sokoban_push_policy/ (learned box/push-subgoal
  Q-policy, greedy/cycle-avoiding rollouts, Q-ordered DFS caps, exact BFS and saved distance-heuristic
  A* comparison summary + model), sokoban_nme/ (NME grow/tune/stop push-subgoal learner: per-seed
  weights, training traces, validation/test summaries vs exact BFS and the §5.29 push-Q MLP),
  sokoban_nme_larger/ (zero-shot 5×5→6×6 two-box NME transfer, one-seed fresh/adapted 6×6
  probe, and 6×6 three-box stress summary + run log), sokoban_nme_full/ (NME grow/tune/stop
  full 213-dim push-Q edits + D4 augmentation, 3-seed weights/summary/run log),
  sokoban_nme_full_egf/ (error-guided full-213 variants, 3-seed weights/summary/run log),
  sokoban_nme_ensemble/ (compact vs full-213 single/ensemble evaluation summary + log),
  sokoban_nme_heuristic/ (NME residual distance heuristic weights, training log and
  Manhattan/§5.28/BFS comparison summary), sokoban_distill_heuristic/ (two-layer distilled
  distance student checkpoint + validation/test summary), sokoban_nme_two_layer/ (genuinely
  growing two-layer NME residual weights, traces and validation/test summary),
  sokoban_nme_two_layer_larger/ (6×6 three-box growing NME residual weights, training traces and
  validation/test summary), sokoban_nme_two_layer_7x7/ (box-aware 7×7 three-box residual weights,
  traces and scoped validation/test summary), sokoban_nme_two_layer_4box/ (box-aware 6×6 four-box
  search-gated residual weights, gate trace and scoped validation/test summary),
  sokoban_nme_two_layer_4box_hybrid/ (hybrid MSE/search gate run, prefit/grown evaluation and
  gate trace), sokoban_nme_4box_controller/ (learned-controller data, controller JSON, prefit/grown
  checkpoints and per-seed summary), interactive/ (7-regime retry/hint/question benchmark
  summary), interactive_policy/ (learned ask/hint/retry/stop FQI benchmark summary + Q-net
  weights), interactive_nme/ (NME grow/tune/stop learner vs MLP regimes summary, run log, and
  holdout-gate ablation), interactive_nme_policy/ (NME learner under learned FQI policy vs MLP
  reference), interactive_nme_policy_trained/ (FQI ask/hint/retry/stop policy trained from
  scratch on NME learner trajectories + held-out summary), interactive_nme_policy_multiseed/
  (3-training-seed aggregate: mean 53.6% / .199 / .842; ensemble_eval.json: Q-average 56.2% /
  .183 / .860, vote 45.3%) plus
  interactive_nme_policy_trained_seed701000/ and interactive_nme_policy_trained_seed702000/
  per-seed summaries/weights, interactive_nme_cost_policy_trained/ (3-seed cost-conditioned
  NME-trajectory FQI: dev selection seed 701000, locked results for selected/seeds/ensemble vs
  fixed/MLP baselines), interactive_nme_cost_policy_regime/ (128-task all-regime dev selection,
  per-regime routed model, cost-MLP behavior data, locked selected .221/.154),
  interactive_nme_cost_policy_5seed/ (5 seeds, success-aware per-regime selection, second locked
  suite 950000, selected .308 reward / 51.6% success, reward-reference comparison),
  interactive_nme_cost_policy_multidev/ (RNG-restored 3-dev-suite selection weight sweep, selected
  beats cost-MLP on average success/reward/cost across locked 940000+950000),
  interactive_nme_verifier_transfer/ (executable hidden-test code-repair transfer summary:
  source/target domains, default/mixed regimes, selected .887 pass / 62.5% mixed success; plus
  summary_seed961000.json replicating target gap),
  interactive_nme_verifier_transfer_visible/ (visible-candidate feature mode summaries for seeds
  960000/961000: target gap closed/saturated at 100% initial success, .997-.998 hidden pass),
  interactive_nme_verifier_transfer_partial/ (visible_partial masked mode summaries for seeds
  960000/961000/962000: non-saturated, target +8.3 pts on 2/3 seeds, source/overall mixed),
  interactive_nme_verifier_transfer/summary_seed962000.json (base seed-962000 check),
  interactive_nme_physics_verifier_transfer/ (3-seed gravity->drag physics verifier transfer
  summaries + logs: source hidden pass .942 vs target .633; selected policy 97.2% source vs
  0% target success),
  interactive_nme_physics_verifier_transfer_features/ (fresh seeds 973000-975000 feature-mode
  validation: base vs physics_normalized 47-D vs visible_evidence 46-D summaries + logs),
  interactive_nme_physics_policy/ (physics-specific FQI: train 980000-982000, dev 983000-984000,
  locked 985000-986000 summaries + per-seed/selected policy weights + run log),
  physics_self_edit_transfer/ (64 tasks/domain non-binary PhysicsMLP self-editing transfer:
  gravity→drag/bounce + static-linear/MLP/fixed baselines + paired bootstrap CIs; §5.71
  summary.json and §5.72 verifier_aligned_summary.json + contact controller weights/training log),
  hybrid_llm_nme/ (frozen 4-bit LLM + hot-swappable NME LoRA adapter experiments on the real
  pytest bug-fix suite: qwen25_coder_14b/ attention-only dense, olmoe_1b_7b/ attention-only MoE,
  qwen25_coder_14b_fulllinear/ strong dense follow-up, architecture_comparison.json; adapter
  .pt snapshots are written locally and gitignored),
  hybrid_continual/ (dense Qwen2.5-Coder-14B 4-stage continual bug-fix v2 stream + audited
  retention: qwen25_coder_14b/summary.json + run.log; adapter .pt files locally gitignored),
  hybrid_realworld/ (real repo-slice 4-stage suite, no gold seeding, local idle sleep runner:
  qwen25_coder_14b/summary.json, run.log, sleep_episodes.jsonl + idle_sleep_state/ audit files;
  §5.75 calibration run; adapter .pt files gitignored),
  hybrid_ablation_replay_anchor/ (summary.json + run.log: §5.76 Static Joint + Replay/Anchor)
  and hybrid_ablation_stagewise/ (summary.json + run.log: §5.77 ungated stage-wise + replay/anchor),
  repo_api/ (qwen25_coder_14b/summary.json + run.log + episodes/state: §5.78 repo-API adaptation
  with context-distilled sleep pairs; adapter .pt files gitignored),
  idle_sleep_server/ (smoke.json: real-GPU local OpenAI-compatible server + hot-swap smoke test),
  server_hardening/ (5-check public-server hardening summary: TLS/auth/KMS/object store/backup),
  remote_memory/ (10-check summary for Redis-style/Postgres-style tenant-scoped live memory),
  remote_memory_production/ (7-check summary for production wrappers, scoped locks/transactions, key rotation),
  privacy_threat_model/ (8-check
  multi-tenant privacy threat-model summary), interactive_cost_policy/
  (cost/budget-conditioned FQI training, mixed-regime
  evaluation summary + Q-net weights), racing/ (continuous-control racing expert/random/BC
  summary + policy), minigrid_bc/ (goal-task BC policy/summary),
  babyai_bc/ (image-MLP baseline), babyai_object_bc/ (object-centric 99/100 policy),
  babyai_target_gotolocals5n2/, babyai_target_gotodoor/, babyai_target_opendoor/,
  babyai_target_pickuploc/ & babyai_target_putnextlocals5n3/ (slot-shared target scorer + planner;
  the PutNext summary also embeds its zero-shot 4-object S6N4 transfer evaluation), gpu/
  (ROCm/CUDA device + MLP smoke report), diffusion/ (denoiser
  + critic weights, training curve, continuous-edit benchmark), v1/ (archive)
```

State features (18): width fraction, missing-synapse fraction, step fraction, train loss,
validation loss, train accuracy, validation accuracy, generalisation gap, validation accuracy vs
best, validation loss vs best, dead fraction, saturation, scaled gradient norm, confidence, plus
trajectory features — **initial validation accuracy, validation gain so far, stall fraction
(rounds since last kept edit), and progress per step**. The last four let the stop decision depend
on both task complexity (what kind of change is needed) and instance difficulty (how quickly this
instance yields gains), without receiving task labels.

### Main experiment defaults

| Setting | Value |
|---|---|
| Task network | `2 -> H -> 1`, tanh hidden, sigmoid output, width 1 -> max 10 |
| Episode | up to 8 edit rounds, 30 full-batch Adam steps per round, lr 0.04, gradient clip 5; a `stop` action ends early (cost 0, saves remaining rounds' base cost) |
| Task data | 64 train / 96 validation / 512 test points per task |
| Actions | `tune` (.02), `neuron` (.09), `neuron_2` (.16), `stop` (0); random birth default |
| Editor | Q-network 18 -> 32 tanh -> 4 Q-values, Huber loss, Double DQN, target net |
| RL | 1200 meta-training episodes, 4 gradient updates/episode, batch 64, gamma 0.99, lr 0.002, epsilon 1.0 -> 0.05 |
| Replay buffer | 64 transitions (recent 8 episodes); chosen from ablation |
| Checkpoint selection | best meta-dev mean_return (validation reward minus cost; test skipped) |
| Locked meta-test | 192 fresh tasks (48 per kind), separate seeds from train and dev |

---

## 4. Results (NME v2 + blended editor)

### Locked meta-test (192 fresh tasks, 48 per kind)

Every policy starts from the same width-1 network on the same task. Mean initial accuracy is
**.512 validation / .518 test**. Validation alone drives edits and reward; test is reported once at
the end. DQN numbers are in `results/summary.json`; blend/hindsight in `results/blend/summary.json`.

| Policy | Val acc | Test acc | Final width | Active params | Cost | Return | Steps | Solve (val >= .90) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| DQN NME v2 (default) | .9486 | .9439 | 6.35 | 26.4 | 0.55 | **4.24** | **6.33** | .870 |
| **Blended editor (Q + 0.75 V)** | .9504 | .9465 | 6.51 | 27.0 | 0.55 | 4.15 | 6.20 | .875 |
| Hindsight value editor | .9513 | .9461 | **5.61** | **23.4** | **0.50** | 4.07 | 7.27 | .875 |
| Hand-written rule (`val_acc >= .90`) | .9522 | .9482 | 6.18 | 25.7 | 0.55 | 3.74 | 8.00 | .896 |
| Hand-written rule + stop at `.95` | .9469 | .9420 | 6.18 | 25.7 | 0.49 | 3.64 | 5.64 | .896 |
| Random edits (no stop) | .9478 | .9424 | 6.68 | 27.7 | 0.72 | 3.72 | 8.00 | .839 |
| Always `tune` | .7604 | .7511 | 1.00 | 5.0 | 0.16 | 1.20 | 8.00 | .255 |
| Always `neuron` | .9474 | .9418 | 6.70 | 27.8 | 0.72 | 3.66 | 8.00 | .854 |
| Always `neuron_2` | .9539 | .9490 | 9.15 | 37.6 | 0.95 | 3.29 | 8.00 | .891 |

What this shows:

- **NME repairs itself from ~51% to ~95% accuracy.** It never sees the test split during editing,
  selection, or reward, and test accuracy stays close to validation (`.9439` vs `.9486`).
- **Accuracy is competitive; efficiency and return are strong.** NME is within `.36-.53` accuracy
  points of the strongest fixed rules (small relative to task noise) while using **30% fewer active
  parameters, 31% fewer neurons and 42% less edit cost** than `always_neuron_2`, and it earns the
  highest cost-aware return (`4.24` vs `3.74` for the hand rule and `3.29` for `always_neuron_2`).
- **It learned to stop.** NME ends early in **77%** of episodes (6.33 rounds on average, 6.33 vs
  8.00), and 88% of its actual edit attempts are kept (vs 73% for the hand rule). The fixed
  `.95`-threshold stop rule saves cost too, but loses ~.5-.6 accuracy points; the learned stop
  gives up less accuracy while still finishing early. Mean action shares: `tune` .232, `neuron`
  .313, `neuron_2` .334, `stop` .121.
- **Random or fixed growth is a surprisingly strong baseline.** Any growth helps on hard tasks;
  the editor's contribution is *where and how much* to grow and *when to stop*, which shows up in
  lower cost, fewer steps, and higher return.
- **Alternate editor (§5.6).** A counterfactual / hindsight value editor reaches **.9513
  validation / .9461 test** with width 5.61, 23.4 active params, cost 0.50 and return 4.07 on the
  same locked suite: slightly more accurate and cheaper than the DQN editor, with a much higher
  tune share (46% vs 23%), but it stops less often (52% vs 77%) and takes more rounds (7.27 vs
  6.33).
- **Blended editor (§5.9).** `score = Q_dqn + 0.75 * V_hindsight` reaches **.9504 val / .9465
  test** (best test accuracy among the three learned editors), stops early in **88%** of episodes
  (6.20 rounds), and keeps DQN-like cost (.55). It gives up ~.09 shaped return vs DQN (4.15 vs
  4.24) and is slightly wider. DQN stays the default for its return/stopping calibration; blend is
  the best accuracy/stopping compromise and the most robust on the hard stress scenarios (§5.8).
- Archive note: the earlier fixed-horizon v1 NME (no stop, 14 features) scored `.9520/.9468` with
  width 5.35, cost 0.50, return 4.09 on the same suite (`results/v1/`). v2 trades ~0.3 accuracy
  points (within noise) for explicit halting and a higher shaped return; the dev 3-seed comparison
  in §5.4 isolates the stop effect directly.

### NME by task kind (same 192-task suite)

| Task kind | Init val | Final val | Test acc | Width | Params | Cost | Stop rate (mean stop round) | Actions (tune / neuron / neuron_2 / stop) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `linear` | .549 | .9861 | .9858 | 3.83 | 16.3 | 0.26 | 1.00 (3.65) | .19 / .28 / .26 / .27 |
| `band` | .490 | .9625 | .9634 | 6.75 | 28.0 | 0.56 | 0.92 (6.36) | .22 / .28 / .36 / .14 |
| `xor` | .518 | .9052 | .8993 | 7.38 | 30.5 | 0.70 | 0.46 (7.59) | .27 / .34 / .34 / .06 |
| `circle` | .491 | .9405 | .9269 | 7.44 | 30.8 | 0.66 | 0.69 (7.06) | .22 / .33 / .35 / .09 |

The policy adapts without seeing the task name. It stops after ~3.6 rounds on easy `linear` tasks
(100% stop rate, width 3.83), takes 6.5-7.8 rounds on hard tasks and grows wider (6.75-7.44).
On `xor` and `circle` it chooses not to stop in 31-54% of episodes because it is still making
useful gains. Cheap tunes are used across every kind (~22-27% of actions), but are not sufficient
on their own.

### One self-repair trace (`circle`, first held-out example)

One of the four traces printed by `scripts/demo.py` (all are in `results/traces.json`). It starts
at `.354` validation / `.369` test with one neuron and ends at `.969` validation / `.963` test with
width 7, then chooses `stop` instead of spending round 8:

| Step | Action | Width | Val acc before -> after | Result | Reward | Cost |
|---:|---|---:|---|---|---:|---:|
| 1 | `tune` | 1 -> 1 | .354 -> .833 | kept | +2.48 | .02 |
| 2 | `neuron_2` | 1 -> 3 | .833 -> .833 | kept (loss gain) | +0.00 | .16 |
| 3 | `neuron_2` | 3 -> 5 | .833 -> .833 | kept (loss gain) | +0.24 | .16 |
| 4 | `tune` | 5 -> 5 | .833 -> .906 | kept | +1.02 | .02 |
| 5 | `neuron` | 5 -> 6 | .906 -> .958 | kept | +0.68 | .09 |
| 6 | `neuron` | 6 -> 7 | .958 -> .969 | kept | +0.12 | .09 |
| 7 | `stop` | 7 -> 7 | .969 -> .969 | episode ends | +0.00 | .00 |

Training took ~78 s and the 7-policy meta-test took ~105 s; the selected controller came from
meta-dev episode 500 (mean return 4.373).

---

## 5. Ablations and fringe ideas

Sections 5.1-5.3 are body-plan ablations run on the **fixed-horizon, random-birth** baseline
(`LoopConfig(allow_stop=False, birth_mode="random")`, 48 meta-dev tasks unless noted) so they stay
comparable to the original setup; files are `results/ablations.json`,
`results/replay_ablation.json`, `results/sparks_extended.json`. Sections 5.4-5.6 test the first
three ideas-shelf items on separate controlled suites noted in each table; §5.8 stress-tests the
kept editors zero-shot on new scenarios (`results/scenarios.json`); §5.9 adds the blended editor
(`results/blend/summary.json`); §5.10 reports the self-generated-curriculum attempt; §5.11 the
validation-gate attempt; §5.12 the physics mastery ladder; §5.13 grow-then-prune consolidation;
§5.14 the live continual replay prototype; §5.15 diffusion-style continuous edit proposals.

### 5.1 Is sparse / partial connectivity worth it? (individual synapse additions)

We built three structural variants and drove all of them with the **same hand-written threshold
rule** (`val_acc >= 0.90 -> tune`; otherwise use missing cheap synapses first, then add neurons) so
the comparison is about the body plan, not the RL controller:

- `dense_no_skip` (NME): fully connected neurons; no separate `synapse` action.
- `dense_plus_skip`: adds a cheap action that enables direct input->output skip synapses.
- `sparse_plus_skip`: neurons are born with only 1 of 2 input synapses plus output; `synapse` can
  wire dormant inputs and direct skips.
- `sparse_only`: sparse-born neurons, no direct skips.

| Environment | Actions used (share) | Val acc | Test acc | Final width | Active params | Cost | Return |
|---|---|---:|---:|---:|---:|---:|---:|
| `dense_no_skip` (NME) | tune .63, neuron_2 .37 | **.9503** | **.9427** | 6.29 | 26.2 | .58 | 3.75 |
| `dense_plus_skip` | tune .53, synapse .17, neuron_2 .30 | .9314 | .9234 | 5.00 | 22.9 | .52 | 3.62 |
| `sparse_plus_skip` | tune .41, synapse .41, neuron_2 .18 | .9273 | .9199 | 3.33 | 15.5 | .39 | **3.88** |
| `sparse_only` | tune .38, synapse .34, neuron_2 .27 | .9297 | .9205 | 4.21 | 17.0 | .46 | 3.56 |

**Verdict.** Partial connectivity is a real trade-off, not a free win. Sparse variants use ~35-40%
fewer active parameters and ~20-33% less edit cost, but give up ~2.3 accuracy points on these tiny
tasks. `sparse_plus_skip` actually has the highest cost-aware return (3.88 vs 3.75) because it is
cheap; dense remains the accuracy default. Adding direct skip synapses (`dense_plus_skip`) is
dominated: the cheap `synapse` action eats 17% of edit rounds without solving the non-linear tasks,
so accuracy falls without a meaningful parameter advantage. We keep dense connectivity for the
main NME and revisit sparse fan-in only when widths/dimensions are large enough that dense
connectivity is genuinely wasteful and masks can be replaced by real sparse storage.

### 5.2 "Hippocampus" replay: does remembering old attempts help?

Fixed-horizon DQN settings (1200 episodes, 4 updates/episode, batch `min(64, capacity)`, gamma
0.99, lr 0.002, seed 3, no checkpoint selection, 18-feature input), varying only replay capacity:

| Buffer | Capacity (transitions) | Val acc | Test acc | Final width | Cost | Return |
|---|---:|---:|---:|---:|---:|---:|
| `ring_8` (latest episode only) | 8 | **.9525** | **.9462** | 5.94 | .53 | 3.78 |
| `ring_64` (recent 8 episodes; **NME default**) | 64 | .9440 | .9377 | 5.48 | .60 | 3.79 |
| `ring_512` | 512 | .9423 | .9353 | **3.56** | **.35** | **4.33** |
| `full_100k` (all episodes) | 100,000 | .9512 | .9452 | 8.00 | .79 | 3.89 |

**Verdict.** Replay size is not a reliable lever at this scale. On this single-seed 48-task check,
one-episode memory (`ring_8`) and full memory (`full_100k`) gave the best accuracy, `ring_64`
slipped, and `ring_512` converged to a cheaper, narrower, lower-accuracy policy with the highest
return. In the earlier 14-feature build the ordering was different again (`ring_64` looked best).
We keep the 64-transition buffer because it is small and performed well in the stop-action dev
sweeps and final run, not because this ablation proves it optimal; there is no evidence here that
a large long-term replay is required. Prioritised replay is only worth revisiting at larger scale.

### 5.3 "Sparks": spontaneous generator-neuron noise bursts

"Keeping itself alive with generator neurons" has no direct analogue in a stateless, episodic
classifier, so we tested the cheapest concrete proxy: a Gaussian **spark burst** (`spark_std`) on
active synapses/biases before each tuning round, followed by fresh Adam moments. Zero means off.

| Spark std | Val acc (48 tasks) | Test acc (48 tasks) | Return (48 tasks) | Val acc (192 tasks) | Test acc (192 tasks) | Return (192 tasks) |
|---:|---:|---:|---:|---:|---:|---:|
| 0.00 | .9503 | .9427 | 3.75 | **.9536** | **.9455** | **3.93** |
| 0.05 | .9525 | .9472 | 3.61 | .9545 | .9460 | 3.79 |
| 0.10 | .9546 | .9462 | 3.73 | .9535 | .9457 | 3.82 |
| 0.20 | .9520 | .9461 | 3.72 | .9541 | .9455 | 3.85 |
| 0.30 | .9518 | .9456 | 3.74 | .9518 | .9446 | 3.81 |

**Verdict: not worth it; rejected.** On 48 tasks it looked like noise (`std=0.10`) might add ~0.4
points, so we reran on 192 tasks. The effect vanished: zero noise is tied for best validation/test
accuracy (differences <= 0.1 point) and has the highest return (`3.93` vs `3.79-3.85`). Spark
bursts add variance and Adam resets without a measurable upside in this setting. We leave
`spark_std = 0.0` and would only revisit spontaneous activity in a continuous/embodied task where
exploration and energy budgets actually exist.

### 5.4 Shelf item 1: a learned `stop` action — adopted

`allow_stop=True` is now the default. `stop` is terminal with reward 0 and cost 0, so it saves the
`.02` base cost of every remaining round; Q-learning uses the usual `done` flag. Four trajectory
features (initial validation accuracy, validation gain so far, stall fraction, progress per step)
were added so the decision can depend on task **complexity** (what kind of change is needed) and
instance **difficulty** (how fast this instance yields gains), without task labels.

**Controlled comparison (meta-dev, 64 tasks, seeds 3/4/5, means; same DQN settings/selection):**

| Editor | Val acc | Test acc | Final width | Cost | Return | Rounds | Stop rate | Kept-edit rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| No stop (fixed horizon 8) | .9430 | .9409 | 4.71 | .47 | 4.25 | 8.00 | .00 | .755 |
| **`stop` (default, base cost .02)** | **.9449** | **.9446** | 5.74 | .48 | **4.37** | **5.94** | **.88** | **.921** |

The return gain was remarkably consistent across seeds: 4.202 / 4.286 / 4.252 without stop versus
4.373 / 4.369 / 4.375 with stop; test accuracy rose from .9373 / .9440 / .9415 to .9443 / .9445 /
.9449. Stop raised accuracy and solve rate (84.4% -> 86.5%) while cutting rounds by 26% at
essentially the same cost; the trade-off is ~1 extra neuron of final width on average. We also
tried raising the per-round base cost to `.05` (single seed, 64 tasks): stop became almost
universal (98% of episodes, mean 4.95 rounds) and accuracy was .9497 / .9464, but growth became
relatively cheaper than tuning and total cost rose to .60, so we kept `.02`.

**When does NME stop on the locked meta-test?** From `scripts/analyze_stop.py`
(`results/stop_timing.json`):

| Task kind | Stop rate | Mean stop round (if stopped) | Mean rounds | Final width | Final val | Final test | Stop-round counts (rounds 1..8) |
|---|---:|---:|---:|---:|---:|---:|---|
| `linear` | 1.00 | 3.65 | 3.65 | 3.83 | .9861 | .9858 | 0, 0, 21, 24, 2, 1, 0, 0 |
| `band` | .92 | 6.36 | 6.50 | 6.75 | .9625 | .9634 | 0, 0, 0, 0, 9, 16, 13, 6 |
| `xor` | .46 | 7.59 | 7.81 | 7.38 | .9052 | .8993 | 0, 0, 0, 0, 0, 1, 7, 14 |
| `circle` | .69 | 7.06 | 7.35 | 7.44 | .9405 | .9269 | 0, 0, 0, 0, 0, 8, 15, 10 |
| **All** | **.77** | **5.82** | **6.33** | 6.35 | .9486 | .9439 | 0, 0, 21, 24, 11, 26, 35, 30 |

Stop timing clearly tracks **complexity**: every `linear` task stops (mostly rounds 3-4), `band`
mostly rounds 6-8, and `xor`/`circle` often run to the horizon because they are still improving.
It also tracks **instance difficulty**: among the 147 stopped episodes, stop round correlates
strongly with how wide the network ended up (Pearson `.853`, Spearman `.816`), and weakly
negatively with initial validation accuracy (`-.306`, i.e. instances that start worse stop later).
Splitting each kind at its median final width, instances needing more growth stop later in every
kind: `band` 6.19 vs 7.12 rounds, `xor` 7.46 vs 7.78, `circle` 6.89 vs 7.27 (`linear` 3.63 vs
4.00, only two wide cases). Final width is a proxy for difficulty; a controlled label-noise /
geometry ladder would sharpen this. The verifier caveat from §2 stands: this works because a
validation-based completion proxy exists; physics/maths should gate stop on explicit equations or
invariants, and language needs separately calibrated halting signals.

### 5.5 Shelf item 2: guided neuron birth — tested, not adopted as default

New neurons originally arrive with random weights. We implemented and tested five alternatives:

- `error_grad`: incoming weights along the negative gradient of BCE with respect to a direct linear
  logit, positive outgoing weights, small noise
- `error_grad_first`: error-guided only for the first growth edit, random afterwards
- `mixed`: one error-guided + one random neuron for `neuron_2`
- `net2net`: copy a useful neuron, split its outgoing weight so the function is preserved, perturb
  the copy to break symmetry
- `screened`: sample 8 random units, score them on current training residual logits with a few
  output scales/signs, and add the best one (plus one error-guided candidate)

Fixed hand-written rule, 96 meta-dev tasks (no stop):

| Birth rule | Val acc | Test acc | Final width | Cost | Return |
|---|---:|---:|---:|---:|---:|
| `random` (NME default) | .9490 | .9456 | 6.19 | .55 | **3.75** |
| `error_grad` (scale 2, out 1) | .9397 | .9387 | 6.19 | .58 | 3.35 |
| `error_grad` soft (1.5, 0.6) | .9448 | .9413 | 6.15 | .56 | 3.42 |
| `error_grad_first` | .9439 | .9401 | 6.00 | .56 | 3.31 |
| `mixed` (1.5, 1.0) | .9469 | .9433 | 5.81 | .54 | 3.46 |
| `net2net` | .9151 | .9094 | 6.29 | .66 | 2.97 |
| `screened` (8 candidates) | **.9507** | **.9478** | **5.48** | **.51** | 3.34 |

On a larger 192-task check, `screened` kept accuracy (val .9546 / test .9444 vs random .9530 /
.9446) while needing fewer neurons and less cost (width 5.12 vs 6.10, cost .49 vs .54). Its lower
return is mostly a reward-shaping artifact: screening front-loads large utility jumps that hit the
`+2.5` per-step clip, whereas random birth spreads gains across more rounds.

Under the **learned editor** (64-task meta-dev, seed 3, stop action on), the advantage did not
carry over:

| Editor + birth | Val acc | Test acc | Final width | Cost | Return |
|---|---:|---:|---:|---:|---:|
| `stop_random` (NME) | **.9474** | **.9443** | 6.31 | .55 | **4.37** |
| `stop_screened8` | .9450 | .9418 | **3.70** | **.31** | 4.23 |

With the higher `.05` round cost, `stop_screened8` was `.9476 / .9461` (width 6.06, cost .63)
against `stop_random` at `.9497 / .9464` (width 6.41, cost .60). In short, error-guided births
improve the *first* edit's immediate gain (our single-step probe: +.435 vs +.372 validation
utility for one random neuron) but do not improve the final policy; screening is a useful optional
efficiency knob, not a free accuracy win. **Default stays `random`**; the modes remain available
for experiments.

### 5.6 Shelf item 3: counterfactual / hindsight editor — tested, competitive alternate

Instead of learning from TD backup of the action actually taken, we can ask **what every edit would
have done** at each visited state:

1. Clone the task-network snapshot (weights, masks, Adam state); try `tune`, `neuron`, `neuron_2`
   on the clone; record each immediate reward from `apply_edit`. `stop` has immediate reward 0. If
   no edit yields a strictly positive immediate reward, label `stop`; otherwise label the best edit.
2. **Classify:** train an MLP (18 -> 32/64 tanh -> 4 softmax) on the hindsight-best labels.
   **Value:** regress the full 4-vector of immediate counterfactual rewards with MSE and act
   greedily on predicted reward. The value variant uses reward magnitudes and noise averaging
   instead of a hard label.
3. **DAgger rounds:** round 0 collects states under random edits; later rounds run the current
   policy with 15% random-edit exploration, label its visited states, aggregate and retrain.
   The best round is selected on meta-dev mean_return, mirroring the DQN checkpoint procedure.

No replay buffer, no target network, no Bellman backup: just counterfactual lookahead + supervised
learning. Training took 60-98 s per variant and collected 1,472-2,650 labeled states (each state
costs three clone edits to label).

**Dev sweep** (64 meta-dev tasks; best meta-dev-return round per variant):

| Editor | Val acc | Cost | Width | Return | Rounds | Stop rate | Tune share | Labeled states |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| DQN NME v2 (seed 3, 1200 episodes) | .9474 | .549 | 6.31 | 4.373 | 6.31 | .78 | .23 | — |
| Hindsight classify (best: hidden 64, 4 rounds) | .9434 | .368 | 4.22 | **4.462** | 6.59 | .81 | **.58** | 2,000 |
| Hindsight value (hidden 32, 3 rounds) | .9482 | .464 | 5.48 | 4.185 | 6.98 | .58 | .45 | 1,472 |

Classification hindsight learned an extremely cheap, tune-heavy policy with the highest shaped
return (`4.46`) but ~0.4 accuracy points below DQN on val. Value regression stayed close to DQN's
accuracy (`.9482` val / `.9448` test on the same dev suite) at ~15% lower cost and ~13% narrower
networks, with less stopping. Training labels are hard to fit from the 18 features (batch accuracy
only ~45-55%; accuracy often slipped after round 2), so DAgger helps less than hoped.

**Locked meta-test (192 tasks)** for the value variant (`scripts/train_hindsight.py`, selected
meta-dev round 2):

| Editor | Val acc | Test acc | Width | Active params | Cost | Return | Rounds | Stop rate | Tune share |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| DQN NME v2 (default) | .9486 | .9439 | 6.35 | 26.4 | .55 | **4.24** | **6.33** | **.77** | .23 |
| **Hindsight value (alternate)** | **.9513** | **.9461** | **5.61** | **23.4** | **.50** | 4.07 | 7.27 | .52 | **.46** |
| Hand rule reference (no stop) | .9522 | .9482 | 6.18 | 25.7 | .55 | 3.74 | 8.00 | .00 | .65 |
| Always `neuron_2` | .9539 | .9490 | 9.15 | 37.6 | .95 | 3.29 | 8.00 | .00 | .00 |

**Verdict.** The hindsight value editor is a genuine alternate: it beats the DQN editor on val and
test accuracy (+.27 / +.22 points), uses ~11% fewer parameters and ~9% less cost, and is much
fonder of cheap tuning (46% vs 23% of actions). It is also within 0.3 accuracy points of
`always_neuron_2` while using **38% fewer active parameters and 48% less cost**. But it stops much
less often (52% vs 77%), needs ~0.9 more rounds on average, and has lower shaped return (`4.07` vs
`4.24`) because its one-step labels are myopic — they do not value future growth or finishing
early the way DQN's discounted returns do (it stops 85% of `xor` episodes but only 27% of easy
`linear` ones). **Default stays DQN** for return/stopping; the hindsight editor is kept as a strong,
simpler alternate (`scripts/train_hindsight.py`, `results/hindsight/`). While building the
curriculum warm-start we found and fixed a `load_dict` bug: loaded Q-networks previously kept
Adam bound to the old arrays, silently freezing fine-tuning; a regression test now covers it.

### 5.7 Other experimental ideas considered

- **Adding a learned optimizer / "tweak guesses" from gradients alone:** already implicit in the
  inner loop (Adam adjusts synapses); the outer Q-network is what learns to choose *which kind of
  edit* to try. A meta-learned optimizer or hypernetwork for weight updates is a reasonable future
  experiment, but adds moving parts before the basic controller is trustworthy.
- **Permanent growth vs. pruning:** not included in v0. A failed edit is rolled back, so dead
  branches never accumulate; explicit pruning would be useful once NME grows much wider or runs
  continually.
- **Living / always-on agent:** deferred. It only becomes meaningful with a continuous sensory
  stream and an explicit energy/compute budget; in this episodic testbed it would be complexity
  without a measurable signal.

### 5.8 Scenario stress tests (zero-shot): keeping all three editors

All three learned policies are kept and were evaluated **without retraining** on eight scenarios
(48 tasks each, fresh seeds; `scripts/scenario_suite.py`, `results/scenarios.json`). `moons`,
`spiral`, `rings`, `wave`, and `checker` are extra boundary families; `noisy_small` uses 32
train / 32 validation points with 10% label-noise flips on train+val (test clean); `tight_budget`
and `long_budget` use 4 or 12 rounds instead of the training horizon of 8.

| Scenario | Editor | Val acc | Test acc | Width | Cost | Rounds | Stop |
|---|---|---:|---:|---:|---:|---:|---:|
| unseen `moons` | DQN | .9733 | .9700 | 5.77 | .479 | 5.29 | .98 |
| | Hindsight value | .9831 | .9793 | 5.35 | .535 | 7.73 | .17 |
| | **Blend a=.75** | **.9820** | **.9786** | 6.00 | .494 | 5.65 | 1.00 |
| | Hand rule + stop | .9670 | .9585 | 5.33 | .445 | 5.02 | .85 |
| unseen `spiral` | DQN | .6986 | .6879 | 4.92 | .805 | 8.00 | .00 |
| | Hindsight value | **.7884** | **.7827** | 8.08 | 1.028 | 7.98 | .04 |
| | Blend a=.75 | .7682 | .7603 | 7.27 | 1.018 | 8.00 | .00 |
| | Hand rule + stop | .7812 | .7768 | 7.50 | .987 | 7.98 | .02 |
| unseen `rings` | DQN | .6417 | .6043 | 3.83 | .805 | 8.00 | .00 |
| | Hindsight value | .6419 | .6047 | 6.40 | 1.190 | 8.00 | .00 |
| | Blend a=.75 | .6389 | .6030 | 5.98 | 1.179 | 8.00 | .00 |
| | Hand rule + stop | .6415 | .6046 | 6.29 | 1.123 | 7.98 | .02 |
| unseen `wave` | DQN | .9590 | .9559 | 5.83 | .482 | 5.88 | 1.00 |
| | Hindsight value | .9599 | .9564 | 4.60 | .413 | 7.10 | .40 |
| | **Blend a=.75** | **.9622** | **.9595** | 6.10 | .485 | 5.88 | 1.00 |
| | Hand rule + stop | .9566 | .9520 | 5.50 | .448 | 5.56 | .67 |
| unseen `checker` | DQN | .6606 | .6296 | 4.12 | .863 | 8.00 | .00 |
| | **Hindsight value** | **.7138** | **.6904** | 7.12 | 1.100 | 7.92 | .02 |
| | Blend a=.75 | .7068 | .6854 | 6.65 | 1.098 | 8.00 | .00 |
| | Hand rule + stop | .7159 | .6961 | 6.92 | 1.050 | 8.00 | .00 |
| noisy + small data | DQN | .7923 | .8243 | 4.73 | .964 | 7.96 | .06 |
| | Hindsight value | .7852 | **.8282** | 5.08 | 1.005 | 7.44 | .29 |
| | Blend a=.75 | **.7923** | .8241 | 5.15 | 1.074 | 7.90 | .08 |
| | Hand rule + stop | .7878 | .8265 | 5.67 | 1.130 | 7.85 | .04 |
| tight budget (4 rounds) | DQN | .9138 | .9140 | 5.25 | .404 | 3.90 | .25 |
| | Hindsight value | .9392 | .9397 | 6.04 | .456 | 4.00 | .00 |
| | Blend a=.75 | .9288 | .9294 | 5.92 | .452 | 3.96 | .25 |
| | Hand rule + stop | **.9403** | **.9436** | 6.21 | .440 | 3.54 | .38 |
| long budget (12 rounds) | DQN | .9499 | .9439 | 6.25 | .605 | 7.40 | .94 |
| | Hindsight value | **.9536** | .9411 | **5.44** | **.531** | 8.73 | .71 |
| | Blend a=.75 | .9531 | **.9436** | 6.46 | .602 | 6.94 | .96 |
| | Hand rule + stop | .9512 | .9372 | 6.08 | .538 | 6.96 | .60 |

What the stress tests say:

- **Normal clean shapes:** all three solve `moons` and `wave`. The blend gets the best `wave`
  accuracy (`.9622/.9595`, 100% solved) and near-best `moons` (`.9820/.9786`) while still stopping
  in ~5.5-5.9 rounds; hindsight is best on `spiral` and `checker` but takes ~8 rounds.
- **Hard shifts (`spiral`, `checker`):** DQN specializes to its four training families and
  under-grows — `.6986/.6879` on `spiral` with a negative shaped return (`-0.41`) and
  `.6606/.6296` on `checker`. Adding the hindsight term recovers most of that gap: blend reaches
  `.7682/.7603` on `spiral` and `.7068/.6854` on `checker`. Neither is "solved", but the blend
  keeps DQN's stopping behaviour while borrowing hindsight's generalization.
- **`rings`:** radial XOR is unsolved by every policy within width 10 and 30 steps/round
  (all ~.60 test). The edit loop cannot invent capacity the task network cannot reach in budget.
- **Noisy + small data:** clean test accuracy ~.824-.828 for all; validation is itself noisy, so
  shaped returns go negative from rejected edits and wasted costs. Hindsight is marginally most
  accurate on test; the blend does not help here and costs a little more than DQN.
- **Budgets:** shrinking to 4 rounds hurts the 8-round DQN most (`.9138/.9140`); the blend recovers
  to `.9288/.9294` (and positive return 4.12) while still stopping 25% of episodes, and hindsight /
  hand rule reach ~`.94`. At 12 rounds all three beat the hand rule; blend `.9531/.9436` with
  DQN-like stopping, hindsight lowest cost/width.
- **Bottom line:** keep all three. DQN is the default for clean-task return and early stopping;
  hindsight is the cheapest and most robust on severe shape shifts; **blend is the best
  accuracy/stopping compromise and the strongest overall zero-shot policy**. None replaces
  training on the new scenarios; the self-generated-curriculum attempt in §5.10 tried to broaden
  coverage but did not work as hoped.

### 5.9 Blended editor: combining DQN and hindsight — adopted as a third option

The DQN Q-network and hindsight value network have compatible action scores (both include edit
costs and set `stop = 0`). We combine them at inference without retraining:

```
score(a) = Q_dqn(s, a) + alpha * V_hindsight(s, a)       # alpha = 0 recovers DQN
```

`alpha = 0.75` was chosen on the 72-task curriculum meta-dev suite (base 4 + moons + spiral + noisy;
`scripts/evaluate_blend.py`, `results/blend/summary.json`):

| Alpha | Dev val acc | Dev return | Spiral val | Noisy val | Cost | Stop rate |
|---:|---:|---:|---:|---:|---:|---:|
| 0.00 (DQN) | .8815 | 2.11 | .721 | .812 | .69 | .57 |
| 0.25 | .8880 | 2.07 | .751 | .813 | .73 | .58 |
| 0.50 | .8912 | 2.02 | .767 | .813 | .74 | .57 |
| **0.75** | **.8912** | 2.05 | **.773** | .813 | .75 | .58 |
| 1.00 | .8905 | 1.98 | .767 | .813 | .75 | .60 |
| 4.00 | .8916 | 1.90 | .772 | .820 | .75 | .57 |

On the locked original meta-test, alpha 0.75 scores `.9504` validation / `.9465` test (vs DQN
`.9486/.9439` and hindsight `.9513/.9461`), stops early in 88% of episodes (6.20 rounds, vs DQN
6.33), and preserves DQN-like cost (`.549` vs `.546`). It gives up ~0.09 shaped return vs DQN and
is slightly wider (6.51 vs 6.35). The blend is implemented in `nme/ensemble.py` and evaluated
alongside the other editors in the scenario suite above. It is not the default (DQN keeps its
strong return/stopping calibration) but is the best accuracy/stopping compromise and is included
as a kept policy.

### 5.10 Self-generated curriculum — tested, not adopted (and a bug fixed)

We built the self-generated curriculum loop (`nme/task_features.py`, `scripts/train_curriculum.py`):
sample a 160-task candidate pool (base 4 families 40%, moons 15%, spiral 20%, noisy small-data
variants 25%), score the current editor on every candidate, keep family quotas while selecting the
hardest instances within each family, then train on a mixture of selected hard tasks + fresh base
tasks. Results (all on the separate 72-task curriculum meta-dev; logs and summaries in
`results/curriculum/` and `results/curriculum_dev/`):

| Attempt | Dev val (v2 = .8815) | Outcome |
|---|---:|---|
| Warm-start DQN fine-tune (3 rounds, lr 5e-4, 2 updates/ep, 400 eps, base mix .35) | .847 / .849 / .847 | stop rate .94-.97; over-stops; round 0 (v2) kept |
| Conservative fine-tune (3 rounds, lr 3e-4, 1 update/ep, 300 eps, base mix .5) | .856 / .859 / .846 | still worse than v2; round 0 kept |
| Scratch DQN on 50% / 35% hard mixture (1200 eps) | .854 / .868 | locked meta-test .9265/.9233 and .9367/.9328 (vs v2 .9486/.9439); stop rate 1.00 |
| Hindsight-value curriculum (3 rounds, 96 tasks/round) | .8838 (baseline hindsight .8908) | spiral .766 -> .760, noisy average .821 -> .791; no gain |

Why it failed: hard tasks (especially `spiral` and noisy validation) have low or negative shaped
returns, so reinforcement learning rationally learns to stop or give up on them; overlapping state
features then carry that over-stopping to the base families. Even supervised hindsight labels did
not transfer enough signal from 18 features. A viable next version needs a better progress signal
on hard tasks (e.g. relative improvement or dense verifier-like milestones), hard-task validity
gating, or trust-region/behavior regularization that protects base performance. We did **not**
adopt curriculum training; the infrastructure and negative results are kept for the next attempt.

**Bug found and fixed along the way:** warm-started networks initially did not change at all,
which exposed `load_dict` replacing weight arrays without rebinding Adam (`opt.params` still
pointed at the old arrays). Fixed in `QNetwork` / policy classes; regression test
`test_loaded_qnetwork_remains_trainable` covers it. The earlier warm-start sentence in §5.6 was
removed because that experiment had been invalid.


### 5.11 Statistical validation gate — tested, not adopted

Idea: keep an edit only when the validation gain is statistically credible, especially with small
or noisy validation sets. For each validation point we compute per-sample utility
`u_i = 1[correct] - 0.5 * BCE_i`; the paired difference `d_i = u_i(candidate) - u_i(current)` has
mean equal to the old utility gain. The gate accepts only if the lower confidence bound

```
mean(d) - gate_z * SE(d) > 0        # SE(d) = std(d, ddof=1) / sqrt(n_val)
```

is positive. `LoopConfig.gate_z` (default `0.0`, disabled) controls strictness. A gated-out edit
with positive raw gain is rolled back, earns no gain reward (`reward = -cost`), and records
`gate_lb` in the trace. Implemented in `nme/loop.py`; results in `results/gate_dev/`, reproducible
with `scripts/evaluate_gate.py`.

**Zero-shot on existing editors** (held-out dev suites: 48 clean small-data tasks and 48 noisy
small-data tasks with 32 train / 32 validation points, 10% label noise; test clean). Clean-test
accuracy / noisy-test accuracy:

| gate z | DQN clean / noisy | Hindsight clean / noisy | Blend clean / noisy | DQN keep rate clean / noisy |
|---:|---:|---:|---:|---:|
| 0.0 (off) | **.9019 / .8479** | .8985 / **.8600** | **.9029** / .8595 | .74 / .43 |
| 0.5 | .8993 / .8204 | **.8994** / .8384 | .8989 / .8335 | .65 / .31 |
| 1.0 | .8905 / .7948 | .8853 / .8203 | .8929 / .8142 | .58 / .25 |
| 1.645 | .8659 / .7436 | .8671 / .7618 | .8742 / .7488 | .45 / .17 |
| 2.0 | .8227 / .7235 | .8433 / .7401 | .8308 / .7357 | .37 / .13 |

The gate only hurts zero-shot: even mild `z=0.5` lowers clean and noisy test accuracy, and stricter
gates collapse performance. Rejected edits still pay their cost (cost rises `.93 → 1.07` on noisy
small data for DQN) while networks under-grow (width `4.96 → 2.29`).

**Training with the gate on clean tasks** (DQN, 1200 episodes, seed 3, meta-dev checkpoint
selection):

| Training gate z | Locked val | Locked test | Small-clean test | Noisy-small test | Width | Cost |
|---:|---:|---:|---:|---:|---:|---:|
| 0.0 (shipped DQN) | **.9486** | **.9439** | **.9019** | **.8479** | 6.35 | .546 |
| 0.5 | .9469 | .9414 | .8951 | .8337 | 5.72 | .498 |
| 1.0 | .9395 | .9325 | .8835 | .7911 | 4.77 | .457 |

**Training with the gate on noisy small-data tasks** (DQN, 1000 episodes, 32 train / 32 noisy
validation points; held-out noisy-small and small-clean suites):

| Training gate z | Noisy-small test | Small-clean test | Width | Cost | Return |
|---:|---:|---:|---:|---:|---:|
| 0.0 (no gate) | **.8247** | **.8475** | 3.44 | .327 | 1.68 |
| 0.5 | .7617 | .8066 | 2.25 | .216 | 1.29 |
| 1.0 | .7755 | .7973 | 2.58 | .302 | 1.53 |
| 1.645 | .6855 | .6752 | 1.58 | .083 | 1.27 |

**Verdict: not adopted.** The paired utility confidence gate was too conservative on every tested
regime: rejections of genuinely useful early edits cost accuracy, induce under-growth, and make
the policy stop early to avoid paid costs. On noisy validation the accuracy indicator adds variance
without identifying which edits will improve clean test accuracy. The code stays as an optional
`gate_z` switch (default off) with tests; a future version should gate on something closer to the
real objective (e.g. require accuracy non-decrease plus a calibration split, use verifier checks in
physics/math, or estimate validation noise explicitly).

### 5.12 Physics mastery ladder — implemented, 5/5 rungs mastered and stress-tested

We built a tiny 2-D physics world (`nme/physics.py`, `scripts/physics_ladder.py`) and adapted NME
from classification to next-state regression (`nme/physics_nme.py`):

- **Rungs (unlock order):** constant velocity -> gravity -> drag -> bounce (elastic walls) ->
  two-body elastic collisions. States are raw vectors (`[x, y, vx, vy]`, or two particles for
  rung 4); labels come from the exact one-step equations.
- **Task network:** `PhysicsMLP`, a growing MLP with vector outputs (width 1 -> up to 24) trained
  by MSE. It uses **leaky-ReLU** piecewise-linear units (`leak = .02`, He-style input init) with
  60 training steps per edit; the earlier smooth tanh version and 40 steps remain available via
  `PhysicsConfig(activation="tanh", train_steps=40, max_width=16)`. Growth is
  **function-preserving**: new hidden units start with zero outgoing weights, and existing Adam
  moments are extended rather than reset, so adding neurons does not disrupt a tuned network.
- **Two-body representation:** rung 4 uses a **22-D collision-aware feature map** — raw state,
  free-motion positions, relative position/unit normal, relative velocity and its normal component,
  predicted overlap, and a contact indicator. The disk radius is **not handed off**: `nme/physics.py`
  estimates it from the task's training transitions (for a contact,
  `r = dist/2 + ||q2_after - q2_free||`; median over detected contacts, exact on generated data).
- **Invariant-preserving head:** the rung-4 network has one output, a scalar equal-and-opposite
  normal impulse `a` with target `min(vn, 0) * contact`. Positions get the analytic overlap
  correction `q1 - 0.5*overlap*n`, `q2 + 0.5*overlap*n`; velocities get `v1 + a*n`, `v2 - a*n`.
  Total momentum and no-overlap hold by construction; kinetic energy is learned (not projected).
- **Editor:** a physics DQN controller sees 12 state/trajectory features (width, step, log MSEs,
  relative gain, stall, gap, activation statistics, ...) and is trained for 800 episodes per rung.
- **Verifier-first mastery gate:** a rung is mastered only if held-out next-state MSE is below
  threshold **and** a physics verifier passes equations + invariants: per-sample position/velocity
  equation residuals plus bounds and speed preservation for bounce, non-increasing speed for drag,
  and no-overlap + momentum + kinetic-energy conservation for two-body collisions. Results are in
  `results/physics/ladder.json` (all five controllers saved).

| Rung | NME test MSE | Verifier pass | Width | Steps | Cost | always_tune MSE | always_neuron_2 MSE | Hand-rule MSE | Gate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| constant_velocity | **.00015** | **.981** | 4.00 | 5.67 | .35 | .11556 | .00008 | .00018 | **mastered** |
| gravity | **.00006** | **.985** | 4.17 | 6.17 | .37 | .06425 | .00006 | .00473 | **mastered** |
| drag | **.00018** | **.975** | 4.00 | 6.25 | .36 | .14891 | .00011 | .00049 | **mastered** |
| bounce | **.08338** | **.383** | 4.67 | 7.25 | .45 | .50517 | .08849 | .08719 | **mastered** (violation .617 <= .85) |
| two_body_elastic | **.00089** | **.544** | 2.17 | 5.08 | .27 | .00112 | .00036 | .00121 | **mastered** (violation .456 <= .85) |

Gate thresholds: rungs 0-2 need MSE <= `.02` and verifier violation rate <= `.60`; rungs 3-4 need
MSE <= `.10` and violation rate <= `.85` (so at least `.15` of held-out samples must pass).

**What worked:** on the three smooth rungs NME masters with 4.0-4.2 neurons and cost `.35-.37`,
versus 9.5-11.5 neurons and cost `1.52` for always-grow, at test MSE `.00006-.00018` and verifier
pass `.975-.985`. The editor still saves compute: constant-velocity uses 5.67 of 8 rounds, gravity
6.17, drag 6.25. Leaky-ReLU units plus function-preserving growth also strengthened **bounce**:
MSE `.0834`, verifier pass `.383` (violation `.617`) with 4.67 neurons and cost `.45`, versus
always-grow's `.0885` / `.516` pass at 8.83 neurons and cost `1.52` (hand rule `.0872` / `.539`
at cost `1.38`).

**Two-body stress and the invariant head:** after the previous ballistic-residual head reached only
a narrow ladder pass, a stress test (`scripts/physics_two_body_stress.py`: 4 controller seeds x
7 fixed radii `.18-.24` x 2 eval seeds x 12 tasks = 56 conditions, plus 4 mixed-radius conditions)
showed that representation was **not robust**: only 51/56 fixed-radius and 1/4 mixed-radius
conditions passed the gate (worst pass `.124`, violation `.876`; kept in
`results/physics_stress_residual/`). Replacing the 8-D residual with the invariant-preserving
impulse head fixed this: the official ladder passes with MSE `.00089`, verifier pass `.544`
(violation `.456`), width 2.17, cost `.27`, and the stress test now passes **60/60 conditions**
(56/56 fixed-radius + 4/4 mixed-radius) with worst pass `.502`, per-radius mean pass `.537-.580`,
average width ~1.7, and average cost ~`.21` (results in `results/physics_stress/`). On the official
suite always-tune is also strong under this head (pass `.573`, width 1, cost `.16`), so NME's gain
there is lower MSE (`.00089` vs `.00112`) and fewer rounds (5.08 vs 8), not higher pass rate;
always-grow reaches pass `.727` but uses 14.67 neurons and cost 2.72.

**Honest limits:** the invariant head is a strong physics prior: it encodes equal-mass hard-disk
overlap geometry and symmetric normal impulses, so the MLP only learns the scalar impulse; radius
is inferred from training transitions rather than learned end-to-end. Momentum and non-overlap are
guaranteed by construction, but kinetic energy is not projected, so some near-boundary collisions
still fail invariants. More general collision geometries, imperfect/noisy radius estimates, and
cross-domain pruning remain natural next steps.

Regression check: the classification editors, blend, and scenario pipeline are unchanged; all 48
unit tests pass (including leaky-ReLU gradients, function-preserving growth, radius inference, and
invariant-head momentum/no-overlap checks).

### 5.13 Grow-then-prune consolidation ("sleep") — adopted as post-episode pass

After an episode ends, NME can run a sleep-like consolidation pass (`nme/consolidation.py`):

1. Score hidden neurons by first-order saliency `|outgoing weight| * mean |activation|` on the
   task's training split; pick the least important neuron.
2. Prune it, then briefly retrain the remaining network on the training split (30 Adam steps,
   lr 0.035).
3. Keep the smaller network only if validation accuracy does not drop (`acc_tol = 0`) **and**
   validation utility drops by no more than `utility_tol = 0.01`; otherwise roll back that prune
   and stop. Repeat up to 4 accepted prunes. Test accuracy is only reported, never consulted.
4. Account for consolidation compute at `.02` per prune attempt; no other part of the edit loop or
   controller changes.

Implementation: `nme/consolidation.py`, `scripts/evaluate_consolidation.py`; calibration logs in
`results/consolidation_dev/`. On a 48-task dev suite, relaxing `utility_tol` from strict `0` to
`.01` pruned 1.3-1.5 neurons per episode and *raised* test accuracy for all three kept editors:

| Dev consolidation setting | DQN width / test | Hindsight width / test | Blend width / test |
|---|---|---:|---:|
| no prune | 6.38 / .9395 | 5.65 / .9380 | 6.62 / .9426 |
| strict (`utility_tol=0`) | 5.48 / .9419 | 4.98 / .9403 | 5.75 / .9441 |
| **`utility_tol=.01` (chosen)** | **4.90 / .9422** | **4.38 / .9397** | **5.15 / .9445** |
| `utility_tol=.02` | 4.79 / .9423 | 4.27 / .9390 | 4.98 / .9444 |

**Evaluation on the locked original meta-test and all 8 stress scenarios** (cells are test
accuracy before -> after; parentheses show final width before -> after. 48 tasks per scenario,
192 for the locked suite; 6 parallel workers):

| Suite | DQN test (width) | Hindsight test (width) | Blend test (width) |
|---|---|---|---|
| locked original meta-test | .9439 -> **.9450** (6.35 -> 5.04) | .9461 -> **.9478** (5.61 -> 4.59) | .9465 -> **.9474** (6.51 -> 5.24) |
| unseen `moons` | .9700 -> **.9804** (5.77 -> 3.52) | .9793 -> **.9806** (5.35 -> 3.73) | .9786 -> **.9835** (6.00 -> 3.85) |
| unseen `spiral` | .6879 -> **.6959** (4.92 -> 4.35) | .7827 -> **.7924** (8.08 -> 7.33) | .7603 -> **.7708** (7.27 -> 6.62) |
| unseen `rings` | .6043 -> .6030 (3.83 -> 3.73) | .6047 -> **.6065** (6.40 -> 6.19) | .6030 -> **.6055** (5.98 -> 5.79) |
| unseen `wave` | .9559 -> **.9584** (5.83 -> 4.52) | .9564 -> .9561 (4.60 -> 3.65) | .9595 -> **.9611** (6.10 -> 4.90) |
| unseen `checker` | .6296 -> **.6372** (4.12 -> 3.77) | .6904 -> **.6976** (7.12 -> 6.62) | .6854 -> **.6938** (6.65 -> 6.08) |
| noisy + small data | .8243 -> **.8244** (4.73 -> 4.56) | .8282 -> .8275 (5.08 -> 4.79) | .8241 -> **.8245** (5.15 -> 4.92) |
| tight 4-round budget | .9140 -> **.9332** (5.25 -> 3.60) | .9397 -> **.9448** (6.04 -> 4.60) | .9294 -> **.9440** (5.92 -> 4.19) |
| long 12-round budget | .9439 -> **.9443** (6.25 -> 4.81) | .9411 -> **.9436** (5.44 -> 4.46) | .9436 -> **.9453** (6.46 -> 5.12) |

On the locked meta-test, consolidation cuts active parameters by **17-20%** (DQN 26.4 -> 21.2,
hindsight 23.4 -> 19.4, blend 27.0 -> 22.0), prunes 1.0-1.3 neurons per episode, improves
validation utility (`+0.004` to `+0.007`) and raises test accuracy for all three editors. Gains
are largest where policies had over-grown: `moons` (width drops by 2.0-2.2 neurons, accuracy +1.0
to +1.4 points) and the tight 4-round budget (+1.5 to +1.9 points, width -1.6 to -1.7). The
validation hold gate does its job: with no validation or noisy small validation there is little
safe pruning (noisy-small changes are within noise), and `rings` stays near unsolved. The cost is
one extra sleep pass (~`.04` accounting units per episode, 1-2 prune attempts).

**Verdict: adopted as an optional post-episode pass.** It is nearly a free win for the kept
editors: fewer parameters and often better test accuracy, because pruning redundant neurons +
brief retraining acts as regularization. Like the live-morphing design in §2, this is the "sleep"
half of a continual learner; the still-untested live half is persistent episodic replay of real
requests with validated snapshot promotion.

### 5.14 Live continual replay / "personal hippocampus" — hardened prototype with hindsight + rollback

`nme/live.py` + `scripts/live_loop.py` implement the live half of the morphing-model idea from §2:

- **Episodic memory (`EpisodicMemory`):** verified episodes (final validation accuracy >= `.90`;
  test accuracy is only logged, never used for verification or training) are persisted as JSONL
  with their full transition traces `(s, a, r, s_next, done)` and metadata. Memory survives process
  restarts: persisted files are reloaded through the defensive validator (not wiped or trusted).
- **Poisoning defenses:** every record is validated on load and on admission for schema, finite
  states, action range, `verified` flag, validation-accuracy threshold, per-transition reward
  bounds (`|r| <= 3.5`), metadata consistency and `return == sum(rewards)`. Rejected records are
  quarantined, counted (`rejected_on_load`, `rejection_reasons`), and rewritten out of the JSONL
  file. Valid memory rewards are clipped to `[-2.5, 2.5]` in both retrieval and replay. Promotion
  gates evaluate controller snapshots with **retrieval disabled** (`gate_use_retrieval=False`), so
  a poisoned or drifted memory cannot bias the gate; the final held-out regression report still
  evaluates serving with retrieval enabled.
- **Compaction / forgetting (`EpisodicMemory.compact`):** episodes are compared by state-centroid
  MSE; with `memory_dedup_mse > 0` a newer near-duplicate replaces the older copy. Episode and
  transition caps (`memory_max_episodes`, `memory_max_transitions`) then evict lowest-priority
  episodes (validation accuracy, return, recency), keeping at least one episode even if it exceeds
  the transition cap. Rewrites are atomic (`.tmp` + rename) and ids are reindexed; compaction runs
  on load and after each admitted episode.
- **Storage backends (`memory_backend`):** `"jsonl"` remains the default for readable artifacts;
  `"sqlite"` uses `SqliteEpisodicMemory`: an embedded WAL-mode SQLite database with episode metadata
  plus float64 state BLOBs in a `transitions` table (foreign-key cascade), the same load/admission
  validation, reward clipping and compaction semantics. External SQL-table tampering is quarantined
  on reload. The SQLite live benchmark (`results/live_sqlite/summary.json`, ~40 s) reproduces the
  JSONL trajectory exactly: verified 45/50, memory 32 episodes/177 transitions, 6 hindsight
  updates, 3 promotions and 3 rollbacks, and identical stream/final metrics.
- **Retrieval bias (`LiveServingPolicy`):** for a new state, take the `k=12` nearest stored states
  (z-scored feature distance, temperature `.5`), compute their reward-weighted action values
  (clipped rewards), and add `beta * retrieval_q` to the blended editor's scores. `beta=0.2` was
  chosen after a dev sweep (`results/live_dev/`); empty memory recovers the frozen blend.
- **Background replay + sleep consolidation (`LiveEngine.background_update`):** every 8 requests,
  build a replay buffer from clipped memory transitions + 8 fresh base tasks collected by the
  current serving policy, warm-start a candidate Q-network from the active snapshot, train 100 TD
  steps, then prune the lowest-importance hidden unit and retrain 30 TD steps (`32 -> 31`).
- **Live hindsight update:** in the same background update, collect counterfactual labels with
  `collect_dataset` on 4 fresh tasks (all 4 actions tried on cloned networks, ~20-45 states),
  warm-start a candidate `HindsightValuePolicy` from the active snapshot, and fit 60 epochs
  (`hindsight_v{N}.npz` is saved with every snapshot). The candidate Q-network and candidate
  hindsight network are gated and promoted together; `active.json` tracks both snapshot files.
- **Held-out promotion gate:** evaluate candidate vs current Q+hindsight snapshots on a separate
  24-task regression suite (16 base + 4 moons + 4 spiral, fresh seeds) without retrieval bias.
  Promote only if `val_acc >= current - .01`, `return >= current - .05`, **and** the candidate does
  not fall below the initial baseline floor (`val_acc >= initial - .005`, `return >= initial - .03`).
  Promotion writes `controller_v{N}.npz` + `hindsight_v{N}.npz`, bumps `active.json`, and swaps the
  in-memory Q and hindsight snapshots atomically; otherwise the old snapshots stay active.
- **Post-promotion probation + automatic rollback:** at promotion, record the previous snapshot's
  score on a **separate 24-task probe suite** (fresh seeds) and schedule a check after 8 requests.
  `check_rollback` re-evaluates the active Q+hindsight snapshot on that probe; if `val_acc` or
  `return` drops below the pre-promotion baseline by more than `.01` / `.05`, it restores the
  previous version's Q+hindsight snapshot, pops the version stack, marks the update `rolled_back`,
  logs the check in `rollback_checks`/`rollbacks`, and rewrites `active.json` with
  `reason="rollback"` (next promotion uses a fresh monotonically increasing version id).

**Repeated-prototype stream (hardened defaults with live hindsight + rollback):** 10 fixed
prototypes (2 each of `linear`, `band`, `xor`, `circle`, `moons`), 50 shuffled/repeated requests,
identical tasks and seeds for frozen blend vs live (`results/live/summary.json`, ~42 s):

| Metric | Frozen blend | Live NME |
|---|---:|---:|
| Stream test accuracy | .9566 | .9560 |
| Stream val accuracy | .9544 | .9533 |
| Stream shaped return / cost | 4.121 / .52 | 3.930 / .56 |
| First-third / last-third stream test | .9524 / .9565 | .9536 / .9535 |
| Held-out regression suite val | .9067 | **.9141** |
| Held-out regression suite return | 1.983 | **2.480** |
| Memory / promotions | none | 45/50 verified; 45→32 episodes (260→177 transitions), 13 capacity evictions; 6/6 hindsight updates; **3 of 6 updates passed gate, all 3 rolled back; active v0** |

All three gate-passing candidates (updates 2, 5, 6) improved the 24-task promotion gate (val
`.9067 -> .9149/.9136/.9132`, return `1.983 -> 2.535/2.566/1.984`) but regressed on the independent
probe suite relative to the v0 snapshot (probe baseline val `.9323` / return `3.600`; candidates
`.9236/3.211`, `.9262/3.394`, `.9184/3.448`), so the post-promotion probation **rolled back all
three** to v0 and saved the v1-v3 Q+hindsight snapshots for audit. With v0 controller/hindsight plus
the retrieval memory, final serving still improves the held-out regression suite by +.74 val points
and +.50 return; the repeated stream itself is slightly lower than frozen (test -.06 pt, return
-.19). This is a useful negative result: the 24-task promotion gate alone was too noisy/overfit and
the probe/rollback correctly prevented bad snapshots from staying active, at the cost of no
learned snapshot surviving this stream.

**Unseen-prototype stress + defenses (`scripts/live_stress.py`):** 3 seeds, each running two fresh
unseen-prototype streams through frozen vs hardened live, with a poisoned JSONL file (malformed
JSON, low validation accuracy, huge reward, mismatched return, bad action, NaN state, unverified
record) pre-seeded before engine init. Results in `results/live_stress/summary.json` (~67 s on 3
workers):

| Condition | Requests / verified | Frozen test / val / return | Live test / val / return | Promotions / rollbacks (hindsight updates) | Poison quarantined | Compaction |
|---|---:|---:|---:|---:|---:|---|
| unseen_mix (fresh linear/band/xor/circle/moons + unseen `wave`) | 144 / 138 | .9637 / .9640 / 4.323 | .9639 / .9653 / 4.090 | 11 / 10 (18) | 21/21 | 116 events, 131 dedup removals; final 7 ep / 42 tr across 3 seeds |
| hard_unseen (`spiral`/`rings`/`checker`) | 72 / 3 | .6660 / .6879 / -1.582 | .6714 / .6936 / -1.423 | 6 / 6 (9) | 21/21 | 1 event, 1 dedup removal; final 2 ep / 16 tr (verification gates almost everything out) |

Across the stress suite **42/42 poisoned records** were quarantined, **17 promotions** produced
**27 hindsight candidate updates** and **17 rollback checks / 16 rollbacks** (only unseen_mix seed 0
kept an active v3 snapshot, stack `[0, 3]`). On unseen_mix, live stream test/val are slightly above
frozen (`+.0002` / `+.0013`) while return is lower (`-.233`) and cost higher (`+.038`); the final
gate suite comes out at val `.9008` vs frozen `.9067` (return `2.108` vs `1.983`). On hard_unseen,
the `.90` verification threshold keeps 69/72 episodes out of memory, so the small stream gains
(test `.6660 -> .6714`, val `.6879 -> .6936`, return `-1.582 -> -1.423`) again come from background
controller/hindsight replay, not retrieval; final gate val/return are essentially equal to frozen
(`.9065/1.981` vs `.9067/1.983`).

**Tests (held-out gate, defenses, hindsight + rollback, SQLite):** poison records on load and
admission, reward clipping, dedup/capacity compaction with atomic reload, SQLite persistence/tamper
quarantine/compaction and engine integration, memory-bounded serving, memory-independent
`gate_eval`, live hindsight update snapshot persistence, post-promotion rollback restoring
Q+hindsight snapshots and version stack, promotion accept/reject with versioned snapshots
(`tests/test_live.py`).

**Honest limits:** defenses are structural/heuristic, not cryptographic attestation or per-user
isolation; dedup at `memory_dedup_mse=0.01` in stress was aggressive; retrieval beta was tuned on
the repeated stream; hard unseen families still mostly fall below the verification threshold;
and the independent probe currently rolls back almost every gate-passing candidate (3/3 in the main
stream, 16/17 in stress), so the live loop ends at v0 with retrieval providing the held-out gain
rather than a surviving learned snapshot. §5.42 follows with a trust-region + two-stage
confirmation gate experiment; the original results remain in `results/live/`,
`results/live_sqlite/` and `results/live_stress/`, and the new run lives in
`results/live_trust_region/`, `results/live_sqlite_trust_region/` and
`results/live_stress_trust_region/`.

### 5.15 Value-guided diffusion continuous edit proposals — near-parity, experimental

`nme/diffusion.py` + `scripts/evaluate_diffusion.py` implement the generative-edit idea: instead
of choosing among four discrete actions, NME proposes a **low-dimensional continuous edit vector**
conditioned on its state:

```
x in [-1, 1]^3  ->  stop if x[2] > 0.5
                     else n_neurons = round(clip(x[0],-1,1)+1) in {0,1,2}
                          lr_scale = 2 ** clip(x[1],-1,1) in [0.5, 2.0]
```

The decoded edit adds `n_neurons`, trains for the usual 30 steps at `lr * lr_scale`, is kept only
if validation utility improves, and pays the same edit costs. This defines a **shared
continuous-edit environment**: DQN, hindsight and blend are adapted through canonical edit vectors
(`tune -> (-1,0,-1)`, `neuron -> (0,0,-1)`, `neuron_2 -> (1,0,-1)`, `stop -> (0,0,1)`), while the
diffusion controller generates continuous vectors.

**Value-guided diffusion controller (`DiffusionCriticPolicy`):**
- **Proposal mixture (16 candidates):** 4 samples from the current denoiser (2-hidden-layer tanh
  MLP, 64-64, 10-step DDIM-style reverse denoising) + 9 canonical action vectors (`tune`,
  `neuron`, `neuron_2` x continuous lr residuals `{0.71x, 1x, 1.41x}`) + `stop` + 2 uniform
  exploration vectors. Round 1 uses the 12 canonical+uniform candidates before a denoiser exists.
- **Long-horizon critic targets:** the critic is a 21->64->64->1 tanh MLP trained by Adam MSE.
  Instead of the immediate edit reward `r`, its targets bootstrap long-horizon value from the
  behavior blend's action scores at the candidate's next state:
  `target = r + 0.3 * 0.97 * max_a S_blend(s_next)` for non-terminal candidates (stop / horizon
  end get no bootstrap). `S_blend` is used only while collecting training targets; after training
  the deployed controller uses only its denoiser, critic and canonical/lr-grid candidates. Critic
  targets are computed on all scored candidates at blend-expert states (1,896 -> 4,280 -> 6,456
  candidates over 3 rounds; losses `.090 -> .092 -> .089`).
- **Denoiser training:** same states, reward-weighted best-of-M targets from the top 2 candidates
  by immediate reward (886 examples over 3 rounds x 24 tasks; denoise losses `.273 -> .218 -> .232`,
  mean top reward `.924 -> .968 -> 1.044`).
- **Acting:** rank all 16 candidates with the critic and take the argmax. An ensemble of critics
  (`critics=[...]`, ranked by mean + `critic_beta * std`) is supported and unit-tested; a 5-critic
  immediate-reward ensemble was tested in dev and gave a small dev gain over a single
  immediate-reward critic, but long-horizon value targets gave the larger gain and are used by
  default (`critic_ensemble=1`). DAgger-style on-policy/mixed state collection also did not
  improve dev accuracy (it shifted the critic toward over-stopping), so collection stays at blend
  expert states with model candidates included. Training + benchmark takes ~80 s.

**Locked meta-test in the shared continuous-edit environment** (192 tasks):

| Controller | Val acc | Test acc | Width | Params | Cost | Return | Steps | Stop | Keep rate | Mean neurons | Mean lr scale |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Diffusion value-guided** | .9466 | .9439 | **4.90** | **20.6** | **.404** | 4.012 | 6.15 | .84 | .84 | .83 | **1.24** |
| Diffusion denoiser-only (ablation) | .9304 | .9272 | 4.87 | 20.5 | .418 | 3.948 | 5.97 | .84 | .85 | .90 | 1.20 |
| DQN adapted | .9486 | .9439 | 6.35 | 26.4 | .546 | **4.241** | 6.33 | .77 | .88 | 1.13 | 1.00 |
| Hindsight adapted | **.9513** | .9461 | 5.61 | 23.4 | .495 | 4.073 | 7.27 | .52 | .81 | .79 | 1.00 |
| Blend adapted | .9504 | **.9465** | 6.51 | 27.0 | .549 | 4.148 | 6.20 | .88 | .87 | 1.20 | 1.00 |

**Verdict:** value-target critic guidance is a further improvement over the immediate-reward
critic (`.9462` val / `.9422` test / 3.951 return): +.0004 val, +.0017 test, +.061 return, and
+1.62 / +1.67 test points over the denoiser-only ablation (`.9304/.9272`). It now **ties adapted
DQN on test accuracy** (`.9439`), sits `.20-.47` val points and `.22-.26` test points behind the
kept editors, and has the lowest parameters and cost (20.6 / `.404` vs 23.4-27.0 / `.495-.549`).
It still trails all kept editors on shaped return (`4.012` vs `4.073-4.241`) and remains an
**optional experimental** controller, not the default (`nme/diffusion.py`, `results/diffusion/`).
Dev (48 tasks) reaches val `.9588` / return `4.506` / width `4.94` / cost `.400`. Remaining gap:
a small accuracy/return deficit from training targets bootstrapped to blend scores rather than
true returns; future work can add ensemble uncertainty, learned value targets trained on
on-policy data, or a few-step lookahead.

### 5.16 Game environments: Snake smoke test and the simple-game ladder

The first game-environment step is deliberately minimal and dependency-free (`nme/games.py`,
`scripts/train_snake.py`):

- **Environment:** 10x10 Snake, length-3 start, four absolute moves (reverse is ignored), food +1,
  step -0.01, wall/body collision -1, 500-step cap and 80-step hunger cap. Observation is an
  18-dim compact state (direction one-hot, straight/left/right danger, relative food direction and
  normalized offset/distance, head position, length, hunger, wall distance, alignment).
- **Policy baseline:** NME's existing `QNetwork` (18 -> 32 tanh -> 4) trained with Double DQN,
  replay, epsilon decay 1.0 -> .05, 64-step batches; 1,200 episodes take ~61 s on CPU.
- **Result:** greedy evaluation over 100 seeds: **mean score 17.65, median 17.5, max 38**,
  mean length ~20.6, mean 143.2 steps; deaths 86 body / 14 wall. Random policy: mean **0.16**,
  max 2. This validates the game loop, observation/action plumbing and Q-controller reuse; it is
  **not yet NME self-editing**, just the environment/baseline layer.
- **Next rung:** MiniGrid-Empty behavior cloning is in §5.17, BabyAI mission conditioning in
  §5.18, the learned target-selector + planner for GoToLocal/Door/OpenDoor/PickupLoc/PutNext in
  §5.19, the self-contained Sokoban adapter + exact planner baseline in §5.20, its D4-augmented
  iterated DAgger policy in §5.21, the interactive retry-and-hint learning benchmark in §5.22,
  its learned ask/hint/retry/stop policy in §5.23, the NME grow/tune/stop edit-loop learner
  integration in §5.24, the self-contained continuous-control 2-D racing rung in §5.25, the
  learned heuristic-guided Sokoban planner in §5.28, the learned push-subgoal policy +
  Q-ordered DFS search in §5.29, the NME grow/tune/stop push-subgoal selector in §5.30, its
  6×6 two-box zero-shot transfer in §5.31, full 213-dim NME push-Q edits in §5.32, and the
  error-guided full-213 single/ensemble evaluation in §5.33, the NME residual distance heuristic
  in §5.34, its two-layer distillation comparison in §5.35, and the genuinely growing two-layer
  NME regressor in §5.36, its 6×6 three-box extension in §5.37, its box-aware 7×7 three-box
  probe in §5.38, and the box-aware 6×6 four-box search gate in §5.39. Next is ViZDoom+Freedoom
  perception (or a heavier external racing adapter such as TORCS/Speed Dreams), then the owned
  Infestation environment.

**Game ladder (planned):**

| Rung | Environment | Purpose |
|---|---|---|
| 1 (done) | Snake (self-contained) | loop/features/Q baseline smoke test |
| 2 | MiniGrid (Empty BC done) / BabyAI (object BC 99/100; slot-shared target+planner Local/Door/OpenDoor/PutNext 100, PickupLoc 97, zero-shot PutNext-S6N4 100) | goals, language instructions, hierarchy |
| 3 (planner + DAgger done) | Sokoban (self-contained 5×5 2-box: planner 100/100, DAgger+D4 56/100 greedy / 75/100 TTA, matched naive BC 12/100, random 0/100) | planning, subgoals, irreversible actions |
| 4 (self-contained baseline done) | Racing micro-env (direct-state 2-D car: pure-pursuit 100/100, random 0/100, BC 100/100; TORCS/Speed Dreams optional later) | continuous control/reflex |
| 5 | ViZDoom + Freedoom | vision/perception and combat |
| 6 (deferred) | **Infestation (`OpenInfestation`)** | owned story/objectives + slow/fast hierarchy |
| optional | Trackmania | external reflex benchmark, not a first target |

**Why Infestation is last:** it is the most valuable environment long-term because we own the Rust
codebase and can expose direct state plus a dev-only action bridge, but its 3-D 6-DoF vehicle
control, mission logic and rendering/bridge work are a much larger integration than the simple
games. Do not start there. When we do, scope one short mission, build a **state/action bridge first**
(observations, fixed tick, reset via `--start`, reward/done from mission state), validate with a
scripted controller, and add vision later. **Trackmania** remains an optional external reflex
benchmark, not an open-source/owned first environment. Use direct privileged state for training and
human-like pixels/controller for evaluation/deployment; do not start with pixels.

### 5.17 MiniGrid goal task: oracle demonstrations + PyTorch behavior cloning

The second game rung is **MiniGrid-Empty-5x5-v0**, a small goal-conditioned gridworld with a
mission string (`"get to the green goal square"`), a 7x7x3 image, and discrete actions. The adapter
(`nme/minigrid.py`) exposes the three task-relevant actions (left/right/forward), a 151-dim
observation (image / 10 + direction one-hot), and a shortest-path oracle.

A sparse-reward DQN pilot did not find the goal within 20k steps, so the first reliable baseline is
**oracle demonstrations -> behavior cloning** (a common practical warm start for game agents):

- 100 oracle episodes / 600 visited states; expert success 100/100;
- PyTorch MLP 151 -> 128 -> 128 -> 3, cross-entropy, 30 epochs, batch 256;
- trained on the RX 9070 XT via ROCm in **8.9 s**;
- closed-loop greedy evaluation on 100 held-out seeds: **100/100 successes, mean 6.0 steps**
  (vs a random policy that never reached the goal in 100 trials).

This is a policy baseline, not NME self-editing, and it uses a hand-coded demonstrator rather than
learning from sparse reward. It validates the MiniGrid observation/action plumbing and GPU training
path. The next rung is **BabyAI** language missions (mission-conditioned policies/grounding), then
Sokoban; Infestation remains last.

### 5.18 BabyAI mission conditioning: language goals with demonstrations

The third game rung adds the first **mission-conditioned** policy: `BabyAI-GoToObj-v0`, a single
room with colored objects and instructions such as `"go to the green key"`.

- **Observation:** MiniGrid 7x7x3 image / 10 + 4 direction one-hot + 12-word mission bag-of-words
  (`go`, `to`, six colors, four object types) = **163 dims**.
- **Oracle:** parse the mission's target color/type, BFS to a free cell adjacent to it, convert the
  path to left/right/forward actions, then face the target. Expert success: **200/200** episodes.
- **Policy:** PyTorch MLP 163 -> 128 -> 128 -> 3 behavior cloning, 200 episodes / 1,057 states,
  40 epochs, batch 256; trained on the RX 9070 XT in **9.3 s**.
- **Closed-loop evaluation (image MLP):** **90/100 held-out seeds** (mean 11.95 steps, mean return
  .822). The policy uses the mission vector to choose the target; failures are mostly compositional
  color/object/path cases, not missing mission plumbing.
- **Object-centric improvement (current best):** replace the flat image with up to 12 object slots
  (relative x/y + type4 + color6 + mask), plus mission tokens, direction and agent xy = **174
  dims**. An MLP 174 -> 256 -> 256 -> 3, trained for 60 epochs on the same 200 demonstrations,
  reaches **99/100 held-out goals at 6.21 steps** in **8.3 s** on the ROCm GPU. This is the current
  BabyAI-GoToObj baseline; `--arch image` is kept as the ablation.

This is still a demonstration baseline, not NME self-editing.

**Longer-training check (pilots, not adopted):** simply adding epochs or wall-clock does not close
the remaining gap. On the same task, 200 demos / 40 epochs gave 90/100; 1,000 demos still gave
87/100; a small CNN gave 91/100 initially, but DAgger + CNN rounds were 85/83/90; harder
`BabyAI-GoToLocal` and `GoToDoor` pilots fell to 70/100 and 54/100, and a Sokoban BC pilot to
39/100. The limit is demonstration coverage, spatial/language generalization and compounding
errors — not training time. A 2–3 hour repeat of these behavior-cloning runs would mostly overfit.
The object-centric architecture closed most of the gap without extra epochs (90 -> 99); the next
useful steps were therefore harder BabyAI missions (`OpenDoor`, `Pickup`, `PutNext`) via a learned
target-selector + planner (§5.19), not longer runs on the same states. Then Sokoban.

---

### 5.19 BabyAI slot-shared target scorer + planner: five 100s, PickupLoc 97, zero-shot transfer 100

The stronger spatial/mission architecture separates **language grounding** from **navigation**:

- **Learned slow layer (slot-shared):** fixed **248-dim** input = up to 12 object slots of 19
  dims each (relative x/y, type-4, color-6, presence mask, verifier-aligned front/behind/left/right
  half-plane flags, color-match, type-match = 228) + 20-dim context (16 locative mission tokens +
  direction-4). A **shared per-slot MLP** scores each slot together with the context: 39 -> 256 ->
  256 -> 1, applied identically to all 12 slots with empty slots masked (~76.3k parameters; PutNext
  trains **two selectors**, one for the move object and one for the fixed destination object).
  Sharing weights across slots makes grounding invariant to object count and slot order, unlike the
  earlier flat 260 -> 256 -> 256 -> 12 MLP. Target accuracy is measured against any
  verifier-accepted matching object, not an arbitrary first slot. The feature layout also fixes an
  earlier mislabeled 20-dim stride (slots are 19 dims) and left/right half-plane flags that were
  swapped relative to the verifier.
- **Fast planner:** a shortest-path planner takes the predicted target cell, reaches a free cell
  adjacent to it, turns to face it, appends **toggle** for `OpenDoor`, and appends **pickup** for
  pickup missions. It can route through unlocked doors for multi-room pickup. For PutNext a
  two-object planner picks up the move object, carries it to an empty neighbor of the fixed object,
  and drops it; when the only free neighbor is the agent's own cell (corner cases), it steps off,
  turns back, and drops into the vacated cell. Navigation is symbolic; only target grounding is
  learned.
- **Results (held-out seeds):**
  - `BabyAI-GoToLocalS5N2`: target 100/100, task success **100/100**, mean 3.36 actions (1,000
    demos / 100 epochs, 11.7 s);
  - `BabyAI-GoToDoor`: target 100/100, task success **100/100**, mean 5.86 actions (1,000 / 100,
    14.1 s);
  - `BabyAI-OpenDoor`: target 100/100, task success **100/100**, mean 7.55 actions (2,000 / 150,
    22.9 s; up from 95/100 with the flat selector); includes the final toggle action;
  - `BabyAI-PickupLoc`: target 97/100, task success **97/100**, mean 6.71 actions (1,000 / 100,
    12.1 s; up from 92/100); includes the final pickup action;
  - `BabyAI-PutNextLocalS5N3`: move-object target 100/100, fixed-object target 100/100, joint
    target **100/100**, task success **100/100**, mean 8.32 actions (1,000 / 100, 12.3 s); two
    selectors + pickup/carry/drop planner (oracle planner 200/200 on held-out seeds, including the
    corner cases);
  - **zero-shot transfer:** the S5N3-trained PutNext selectors, evaluated unchanged on the 4-object
    `PutNextLocalS6N4`, reach move-object 100/100, fixed-object 100/100, joint target
    **100/100**, task success **100/100** (mean 9.50 actions). The earlier flat selector managed
    only 41/100 joint target / 42/100 task on the same transfer, confirming that slot sharing fixes
    the slot-count dependence.
- This beats the end-to-end object policies (GoToLocal 55/100, GoToDoor 11/100) and is a clean
  slow-grounding + fast-navigation hierarchy. Standard multi-room `BabyAI-Pickup-v0` sampling hit
  repeated environment rejections/ROCm coredumps in this setup, so the locked pickup benchmark is
  the single-room `PickupLoc` variant. **Remaining limits:** slots are scored independently (no
  object-object relational reasoning), the planner is hand-coded symbolic search, and none of this
  is NME self-editing yet; the Sokoban planner baseline is in §5.20, and eventually NME edits
  should be applied to the learned selector/planner components.

---

### 5.20 Sokoban environment + exact planner baseline (rung 3): planner 100, random 0, naive BC 1

Sokoban is the planning/subgoal/irreversible-action rung. It is implemented as a self-contained,
deterministic, direct-state adapter in `nme/sokoban.py` (no external engine or pixels):

- **Environment:** 5×5 interior grid with outer walls, **2 internal walls, 2 boxes, 2 targets**,
  4 absolute moves (up/right/down/left), and a 120-step cap. `generate_level(seed)` draws disjoint
  wall/target/box/player cells and accepts only candidates the exact planner solves, so every
  seeded level is guaranteed solvable and starts unsolved. Observation is a padded 7×7×4 board
  (wall including border, target, player, box) plus boxes-on-target and step fractions =
  **198 dims**.
- **Exact planner baseline:** BFS over `(player, boxes)` states returns a shortest action sequence
  and push count. On 100 held-out seeds (`900000..900099`): **100/100 solved**, mean **13.06
  actions**, **4.97 pushes**, **1,063.7 expanded states** (~1.7 s total). Uniform-random actions
  on the same levels: **0/100**, mean 120 steps, 1.81 boxes left unsolved.
- **Learned BC baseline:** `scripts/train_sokoban_bc.py` trains a 198 -> 256 -> 256 -> 4 MLP for
  80 epochs on 3,987 planner demonstration states from 300 training levels (17.4 s including
  demonstration collection). Closed-loop held-out success is only **1/100** (loss 1.38 -> 0.0074).
  Naive action cloning collapses on two-box Sokoban because small deviations leave the
  demonstration state distribution and errors compound (shortest-path action ties add ambiguity);
  the exact planner is therefore the useful baseline for this rung.
- **Not full NME self-editing yet.** §5.21 adds symmetry-augmented iterated DAgger, §5.28 adds
  a learned distance heuristic inside push search, §5.29 adds a learned box/push-subgoal Q-policy
  with Q-ordered backtracking search, and §5.30 applies NME's grow/tune/stop edit loop to a
  compact push-subgoal selector; still open are NME edits on the full push-Q/heuristic stack and
  scaling to larger levels.

---

### 5.21 Sokoban iterated DAgger + D4 symmetry: 1/100 naive -> 56/100 greedy / 75/100 TTA

§5.20 showed that naive action cloning memorizes training levels and collapses on held-out
Sokoban levels. `scripts/train_sokoban_dagger.py` adds the two ingredients that close most of that
gap: **D4 symmetry augmentation** and **iterated DAgger**, with held-out evaluation.

- **Symmetry augmentation:** Sokoban's dynamics are equivariant under the 8 rotations/reflections
  of the board; `nme.sokoban.transform_observations` and `SYMMETRY_ACTION_PERMUTATIONS` map each
  7×7 board state and action label into the transformed frame (verified equivariant against env
  transitions in tests). Expanding each demonstration state 8× gives 159,792 training states from
  19,974 planner states (1,500 training levels).
- **Matched baselines (100 held-out seeds `900000..900099`):** exact BFS planner **100/100**;
  random **0/100**; matched naive BC on the same 1,500 levels / 30 epochs without augmentation
  **12/100** (the earlier 300-level naive BC in §5.20 scored 1/100).
- **DAgger rounds (greedy / symmetry-averaged TTA):**
  - round 0, augmented BC (30 epochs, 159,792 states): **49/100** greedy / **57/100** TTA;
  - round 1 DAgger: roll the greedy policy on 200 fresh levels (seeds `10000..10199`), query the
    exact planner at every visited state -> 9,111 expert labels (102/200 levels solved, 40
    deadlocks), symmetry-expand and add to the 232,680-state aggregate, continue 15 epochs:
    **54/100** greedy / **73/100** TTA;
  - round 2 DAgger: 200 more fresh levels (`10200..10399`) -> 9,012 labels (115/200 solved, 33
    deadlocks), 304,776-state aggregate, 15 epochs: **56/100** greedy / **75/100** TTA.
- **Test-time augmentation (TTA):** at evaluation only, average the model's action scores over all
  8 symmetry views after mapping them back to the original action frame; this is a pure inference
  ensemble (8 views per step), not extra training data. It adds +19 points over greedy in the
  final round and is the strongest learned policy on this rung so far.
- **Honest read:** D4 augmentation is the main generalization win (12 -> 49 greedy); DAgger adds
  on-policy corrections (+7 greedy, +18 TTA by round 2), but the learned policy still solves only
  three quarters of held-out levels and remains far from the exact planner's 100/100. This
  benchmark takes ~281 s on the RX 9070 XT. It is still an imitation/learning baseline, not NME
  self-editing; §5.28 adds a learned distance heuristic inside the push planner, §5.29 adds a
  learned box/push-subgoal selector with Q-ordered backtracking search, and §5.30 applies NME's
  grow/tune/stop edit loop to a compact subgoal selector; open follow-ups are NME edits on the
  full learned components and larger levels.

---

### 5.22 Interactive retry-and-hint learning benchmark (user-proposed): hints 51.6%, full 50.0% vs one-shot 21.9%

This is the user-proposed stage where the learner may be wrong, is told the verdict, and can improve
over bounded retries with diagnostic hints and an optional question budget.

- **Task and learner:** 64 held-out 2-D concept tasks (16 each of `linear`, `band`, `xor`, `circle`,
  suite seed `940000`). Each task gives the learner **8 labeled support points**, a **32-point
  unlabeled query batch** graded on every attempt (pass if accuracy >= 0.90), a private **32-point
  hint probe pool**, and a **512-point locked test split** never used for training/feedback/hints/
  questions. The learner is a fresh 2 -> 32 -> 32 -> 1 tanh MLP (PyTorch, CPU) initialized and
  trained on support (200 full-batch Adam steps), then cloned with identical weights for every
  regime so comparisons are paired.
- **Interaction loop:** up to **5 attempts**; after each failed attempt the learner gets retraining
  compute (100 Adam steps on accumulated labels) and the opportunity for:
  - **verifier feedback:** `verdict` = right/wrong + query-accuracy scalar only (no per-query
    labels); `none` gives nothing; the `diagnostic` ablation also reveals incorrect query indices
    (for binary labels this leaks those labels).
  - **diagnostic hints when stuck** (a failed attempt with no accuracy improvement): up to 2 hints
    of 2 labeled probes each from the private hint pool, prioritized by confident model errors and
    then uncertainty.
  - **question budget:** up to 2 oracle questions; after a failed attempt the learner chooses the
    most uncertain still-unlabeled query point and receives its label.
  - Regimes: `one_shot` (1 attempt), `no_feedback` (blind retries), `feedback_only` (verdict
    retries, no hints/questions), `questions_no_hints`, `hints_no_questions`, `full_interactive`
    (verdict + hints + questions), and the `diagnostic_feedback` leakage ablation.

Held-out results (64 paired tasks, 5 attempts max, suite seed `940000`):

| Regime | Success | Mean attempts | Test acc | Hints | Questions |
|---|---:|---:|---:|---:|---:|
| one_shot | 14/64 (21.9%) | 1.00 | .765 | 0 | 0 |
| no_feedback | 16/64 (25.0%) | 4.03 | .770 | 0 | 0 |
| feedback_only | 16/64 (25.0%) | 4.03 | .770 | 0 | 0 |
| questions_no_hints | 22/64 (34.4%) | 3.83 | .796 | 0 | 1.50 |
| hints_no_questions | **33/64 (51.6%)** | 3.72 | **.859** | 1.16 | 0 |
| full_interactive | 32/64 (50.0%) | 3.70 | .848 | 0.86 | 1.50 |
| diagnostic_feedback (ablation) | **64/64 (100%)** | 2.09 | .905 | 0 | 0 |

- **What helps:** blind retries and verdict-only retries barely move success (21.9% -> 25.0%) or
  test accuracy (.765 -> .770): knowing "wrong" without actionable information does not teach.
  Active questions help (34.4% success, .796 test), diagnostic hints help more (51.6%, .859), and
  the cumulative success curves are recorded in the summary (hints: .219 -> .250 -> .359 -> .453 ->
  .516; full: .219 -> .281 -> .375 -> .422 -> .500; questions: .219 -> .281 -> .328 -> .344 ->
  .344). Hints are strongest on `linear` (16/16) and weakest on nonlinear boundaries: hints-only
  solves `band` 5/16, `xor` 5/16 and `circle` 7/16 (full: 8/16, 6/16, 3/16).
- **Hints + questions are not additive yet:** `full_interactive` is 50.0% vs 51.6% for hints-only
  (test .848 vs .859) on this 64-task suite; the difference is within noise and questions partly
  preempt hint triggers (mean hints 0.86 vs 1.16). The question budget helps when there are no
  hints, but this first verifier-driven hint policy does not gain from also asking questions.
- **Answer leakage warning:** the `diagnostic_feedback` ablation reveals incorrect query points
  (binary labels implied, 9.25 labels/task on average) and solves 100% in 2.09 attempts (.905
  test), making hints/questions unnecessary. Verifier feedback should stay verdict-level (or use
  multi-class answers where "wrong" does not reveal the answer) for an honest retry benchmark.
- **Honest read:** this is a first interactive stage with a per-task MLP whose only learning
  mechanism is gradient updates on revealed labels; no meta-learned policy yet decides when to
  ask, retry, or stop, and 64 tasks carry roughly 6% standard error on success rates. It is not NME
  self-editing yet. A first learned question/hint/retry/stop policy trained across tasks is in
  §5.23 and NME grow/tune/stop edit-loop learner integration is in §5.24; open follow-ups are
  cost-conditioned/general interaction policies and held-out transfer with non-leaking verifier
  feedback.

---

### 5.23 Learned ask/hint/retry/stop policy via fitted Q iteration: reward 0.298 vs 0.241 hint-first

§5.22 showed that diagnostic hints and active questions help a learner, but used fixed interaction
schedules. `scripts/train_interactive_policy.py` trains a **learned interaction controller** across
tasks on a cost-aware version of that benchmark.

- **Decision environment:** after every failed attempt the policy chooses one of **`ask`** (one
  question label), **`hint`** (diagnostic probe labels), **`retry`** (extra training on current
  labels), or **`stop`** (end interaction). Budgets: 2 questions, 2 hints, 5 attempts max. Costs:
  `cost_attempt=0.05`, `cost_question=0.05`, `cost_hint=0.15`; reward is
  `success - (attempts-1)*0.05 - questions*0.05 - hints*0.15`. Disabled actions are masked when a
  budget is exhausted.
- **Policy state (12 features, no labels or task kind):** attempt fraction, attempts left, query
  accuracy, best accuracy, gap to threshold, accuracy delta, no-improve fraction, mean prediction
  confidence, fraction uncertain, question-budget fraction, hint-budget fraction, bias. The inner
  learner is the same 2 -> 32 -> 32 -> 1 tanh MLP (150 base steps on support, 80-step updates; CPU).
- **Training (disjoint seeds):** **64 training tasks** (seed `700000`, 16/kind) with **3 rounds x
  400 environment steps** (1,200 logged transitions). Round 0 collects with a random/heuristic
  behavior mixture; later rounds use 40% random mix + 60% greedy Q-policy. Each round fits a
  12 -> 32 -> 32 -> 4 ReLU Q-network by **batch fitted Q iteration** (40 iterations x 10 epochs,
  gamma 1, MSE Bellman backups, lr 1e-3, weight decay 1e-4). The held-out suite is 64 tasks (seed
  `940000`) used only for final evaluation.
- **Held-out results (64 tasks, 5 attempts max):**

| Policy | Success | Reward | Test acc | Mean attempts | Questions | Hints |
|---|---:|---:|---:|---:|---:|---:|
| fixed stop | 20.3% | .203 | .765 | 1.00 | 0 | 0 |
| fixed retry | 21.9% | .062 | .771 | 4.14 | 0 | 0 |
| fixed ask-first | 62.5% | .216 | .867 | 3.81 | 1.53 | 1.28 |
| fixed hint-first | 62.5% | .241 | .864 | 3.39 | 0.94 | 1.45 |
| learned round 0 | 54.7% | .237 | .842 | 3.14 | 0.78 | 1.09 |
| learned round 1 | 64.1% | .306 | .853 | 3.23 | 0.94 | 1.17 |
| **learned round 2 (final)** | **65.6%** | **.298** | **.861** | **3.23** | **0.86** | **1.36** |

- **Read:** the final learned policy beats every fixed heuristic on cost-aware reward (.298 vs
  .241 hint-first) and success (65.6% vs 62.5%) while using fewer attempts (3.23 vs 3.39), fewer
  questions (0.86 vs 0.94), and fewer hints (1.36 vs 1.45); its locked test accuracy (.861) is
  essentially tied with hint-first (.864) and ask-first (.867). It learns to ask/hint selectively
  and to stop on unpromising tasks. Rounds 1 and 2 both beat fixed baselines; round 2 is reported
  as the pre-specified final checkpoint (not selected on held-out tasks).
- **Honest limits:** the state features are coarse, costs are a fixed hand-set regime, 64 tasks
  carry ~6% standard error on success rates, and the policy is trained on one cost setting rather
  than across varying budgets/costs. The inner per-task learner here is a fixed PyTorch MLP with
  Adam updates; §5.24 replaces it with the NME grow/tune/stop edit loop, §5.26 tests the learned
  policy with the NME learner, and §5.27 trains a cost/budget-conditioned policy across four
  regimes. Open: NME-trained interaction policies and held-out transfer with non-leaking
  verifier feedback.

---

### 5.24 NME grow/tune/stop edit-loop learner in the interactive benchmark: full 56.2% vs MLP 50.0%

`nme/interactive_nme.py` and `scripts/train_interactive_nme.py` replace the fixed-size MLP's
Adam-only updates with **NME's grow/tune/stop edit loop** as the interactive learner:

- **Learner:** a persistent `GrowingMLP` starts at width 1 and receives NME editing sessions via
  `fit`. Each session runs up to `round(steps / 30)` edit rounds (7 edits for the initial support
  fit, 3 per interactive update). The action at each round comes from the saved **learned NME
  Q-controller** (`results/nme_controller.npz`, greedy `QPolicy`: `tune`, `neuron`, `neuron_2`,
  `stop`). `apply_edit` trains the candidate with NME's loop settings (`train_steps=30`, `lr=.04`,
  `max_width=10`, random birth) and keeps it only if utility improves, otherwise rolls back.
  `stop` ends the current editing session early; the grown network persists across retries.
- **Edit gate on tiny interactive data:** interactive tasks start with only 8 support labels and
  add a few labels per hint/question, so the default `gate_mode="observed"` trains and gates edits
  on the observed labels (support + revealed labels; locked test split never used). A
  `gate_mode="holdout"` ablation carves 2-3 validation points from those labels; that gate rejects
  many edits and is much weaker (see ablation file). This is an explicit small-data adaptation,
  not a separately held-out validation set.
- **Base-fit structure (64 tasks, observed gate):** mean final width **4.5** (range 2-8, 13.6
  synapses) after the initial support fit; mean actions per base fit: tune 0.91, neuron 0.84,
  neuron_2 1.34, stop 1.00. Networks stay small and grow further only when interaction adds
  labels: mean final width is 5.6 for questions-only, 6.0 for hints-only, and **6.3** for full
  interaction. Mean stop actions over full episodes rise from 1.0 in `one_shot` to 3.6 in
  `full_interactive` (4.3 in `no_feedback`), i.e. NME's stop action ends editing sessions early.
- **Held-out results (64 paired tasks, same suite/regimes as §5.22):**

| Regime | NME success | MLP success | Δ success | NME test | MLP test | Δ test | NME width |
|---|---:|---:|---:|---:|---:|---:|---:|
| one_shot | 17.2% (11/64) | 21.9% (14/64) | -4.7 pp | .747 | .765 | -.017 | 4.5 |
| no_feedback | 17.2% (11/64) | 25.0% (16/64) | -7.8 pp | .747 | .770 | -.024 | 4.6 |
| feedback_only | 17.2% (11/64) | 25.0% (16/64) | -7.8 pp | .747 | .770 | -.024 | 4.6 |
| questions_no_hints | 31.2% (20/64) | 34.4% (22/64) | -3.1 pp | .775 | .796 | -.021 | 5.6 |
| hints_no_questions | 46.9% (30/64) | 51.6% (33/64) | -4.7 pp | .855 | .859 | -.004 | 6.0 |
| full_interactive | **56.2% (36/64)** | 50.0% (32/64) | **+6.2 pp** | **.851** | .848 | **+.004** | 6.3 |
| diagnostic_feedback | 100% (64/64) | 100% (64/64) | 0.0 pp | .892 | .905 | -.014 | 6.1 |

- **Read:** the NME edit-loop learner is competitive with the 2 -> 32 -> 32 -> 1 MLP despite
  using tiny grown networks and running the whole 64-task x 7-regime benchmark in **6.9 s on CPU**
  (the MLP benchmark takes ~128 s). It wins `full_interactive` on both query-pass success (+6.2
  pp) and locked test accuracy (+.004); the MLP remains slightly ahead on one-shot, questions-only
  and hints-only success (-3 to -5 pp) and diagnostic test accuracy (-.014). So replacing fixed
  Adam updates with NME's loop costs a little on simpler regimes and helps when hints and
  questions combine.
- **Gate honesty and ablation:** under the observed-label gate the keep rate is 1.0 (every
  candidate edit improves training utility after its Adam steps), so rollback rarely triggers and
  the main gains come from persistent unbounded width, neuron births, tuning and stop-budgeting.
  The holdout gate exercises rollback but is much weaker on 8-label supports: full-interactive
  drops to **34.4% / .786 test**, one-shot to 15.6% / .682, and mean final width to 2.7-4.2
  ([holdout_gate_ablation.json](https://github.com/xndbogdan/nme/blob/6cfa0f6/results/interactive_nme/holdout_gate_ablation.json)). Selective
  validation gating needs larger support sets or a real validation pool.
- **Honest limits:** this integrates NME's network/edit loop as the interactive task learner, not
  full recursive NME self-editing of the interaction policy or controller; the editor remains the
  previously trained NME Q-controller, and the observed-label gate is a small-data adaptation.
  §5.26 tests the NME learner under the §5.23 learned ask/hint/retry/stop policy and §5.27 trains
  a cost/budget-conditioned policy; open follow-ups are training the interaction policy directly
  on NME learner trajectories, sweeping support sizes for rollback gating, and testing the NME
  learner under the cost-conditioned policy.

---

### 5.25 Continuous-control racing rung (rung 4): pure-pursuit 100/100, random 0/100, BC 100/100

Rung 4 adds continuous control/reflex with a self-contained direct-state 2-D car racing adapter in
`nme/racing.py` (no external engine or pixels):

- **Environment:** a kinematic car with continuous `[steering, throttle]` actions in [-1, 1] drives
  counter-clockwise around a procedurally generated closed track (radius ~20, width 4.2, 256
  centerline samples). Track shape from a seed varies via radial 2nd/3rd harmonic terms; episodes
  allow up to 350 steps (`dt=0.1`), succeed on one full lap, and fail when off the track or at
  timeout. Reward is per-step centerline progress - 0.01, +10 for a lap, -10 for off-track.
- **Direct-state observation (8 features, no pixels):** normalized lateral error, heading error,
  speed fraction, current and lookahead curvature, and car-frame lookahead forward/left offsets
  and lookahead tangent heading error. Features use the speed-dependent lookahead distance.
- **Pure-pursuit expert baseline:** steering from pure-pursuit curvature toward a lookahead
  centerline point; target speed decreases with lookahead curvature. Uses privileged simulator
  track geometry. On 100 held-out tracks (seeds `900000..900099`): **100/100 laps**, mean
  **214.98 steps**, max 217, off-tracks 0, mean final speed 5.89, mean return 134.36.
- **Random baseline:** uniform steering/throttle: **0/100**, 100 off-tracks, mean 51.25 steps,
  mean final lap fraction .078.
- **Learned BC policy:** `scripts/train_racing_bc.py` collects 12,910 expert states from 60
  training tracks (2.3 s) and trains an 8 -> 64 tanh -> 64 tanh -> 2 tanh MLP for 40 epochs with
  Adam MSE (5.1 s on CPU; loss .00723 -> .00045). Closed loop on the 100 held-out tracks it
  completes **100/100 laps** with mean **214.70 steps**, 0 off-tracks, mean final speed 5.90
  (7.8 s eval; 20.7 s total). This shows the 8 track-relative direct-state features are sufficient
  for a small learned continuous controller to match the pure-pursuit expert on held-out tracks.
- **Honest read:** this is a direct-state micro-env and small BC baseline, not a heavy external
  racing simulator adapter (TORCS/Speed Dreams/SuperTuxKart) or pixel driving; the expert uses
  privileged track geometry for labels, and BC matches rather than exceeds it. It is not NME
  self-editing yet. Next for rung 4/5: close the loop with on-policy DAgger or a learned controller
  under perturbations/latency, add a heavier external racing or ViZDoom+Freedoom vision adapter,
  and eventually apply NME edits to the learned controller.

---

### 5.26 NME edit-loop learner under the learned ask/hint/retry/stop policy: reward .185 vs .172 stop

`scripts/eval_interactive_nme_policy.py` cross-evaluates the NME edit-loop learner from §5.24 on
the cost-aware controlled benchmark from §5.23 (64 held-out tasks, seed 940000; costs attempt .05,
question .05, hint .15; 2 questions, 2 hints, 5 attempts max). Both learners are scored with the
same saved learned FQI policy (`results/interactive_policy/policy_model.pt`) and the four fixed
heuristics. NME base support fit is 210 steps / 7 edit rounds; each 80-step update maps to 3 edit
rounds. Runtime 7.0 s on CPU.

| Policy | NME success | MLP success | NME reward | MLP reward | NME test | MLP test |
|---|---:|---:|---:|---:|---:|---:|
| fixed stop | 17.2% | 20.3% | .172 | .203 | .747 | .765 |
| fixed retry | 17.2% | 21.9% | .006 | .062 | .747 | .771 |
| fixed ask-first | 54.7% | 62.5% | .147 | .216 | .856 | .867 |
| fixed hint-first | 54.7% | 62.5% | .137 | .241 | .861 | .864 |
| learned FQI policy | **56.2%** | **65.6%** | **.185** | **.298** | .850 | .861 |

- **Read:** the learned interaction policy transfers to the NME learner and is its best policy:
  success 56.2% vs 54.7% for the best fixed heuristics, reward .185 vs .172 for the best fixed
  policy (stop; ask-first .147) with 3.48 attempts vs 3.78 for ask-first, 1.12 questions, 1.31
  hints. However, the FQI policy was trained with the MLP learner, and the MLP benefits more from
  it (reward .298 vs .185; success 65.6% vs 56.2%; test .861 vs .850). NME's smaller grown nets
  and observed-label gate leave a different state/action distribution; training the interaction
  policy directly on NME learner trajectories is the next step.

---

### 5.27 Cost/budget-conditioned ask/hint/retry/stop policy: mixed-regime reward .318 vs .250 unconditioned

The §5.23 policy was trained under one cost/budget setting. `nme/interactive_general.py` extends
the controlled state from 12 to **18 dims** with six cost/budget context features
(`cost_attempt`, `cost_question`, `cost_hint`, `question_budget/3`, `hint_budget/3`,
`max_attempts/5`) and adds four named regimes: `default` (.05/.05/.15), `cheap_hints` (hint .05),
`expensive_hints` (hint .35), and `tight_budget` (3 attempts, 1 question, 1 hint, costs
.08/.08/.20). `scripts/train_interactive_cost_policy.py` trains a single 18 -> 32 -> 32 -> 4 FQI
Q-policy across mixed (task, regime) training episodes: 64 training tasks (seed 700000), 3 rounds
x 400 env steps = 1,200 transitions, 40 FQI iterations x 10 epochs (134 s training + 24 s base
fits + 75 s evaluation = 232 s total on CPU).

Held-out evaluation uses 64 held-out tasks (seed 940000) with a balanced mixed-cost stream: task
`i` is scored once under `regimes[i % 4]` (16 pairs per regime, 64 pairs total). The same pairs
score every policy; the unconditioned policy is §5.23's 12-feature FQI policy applied to the first
12 state features.

| Policy | Success | Reward | Test acc | Attempts | Questions | Hints | Mean cost |
|---|---:|---:|---:|---:|---:|---:|---:|
| fixed stop | 20.3% | .203 | .765 | 1.00 | 0 | 0 | .000 |
| fixed retry | 21.9% | .069 | .771 | 3.77 | 0 | 0 | .150 |
| fixed ask-first | 56.2% | .130 | .859 | 3.47 | 1.34 | 1.12 | .432 |
| fixed hint-first | 57.8% | .179 | .856 | 3.14 | 0.86 | 1.28 | .399 |
| unconditioned FQI (§5.23) | 60.9% | .250 | .850 | 2.92 | 0.72 | 1.19 | .359 |
| **cost-conditioned FQI** | 54.7% | **.318** | .823 | **2.53** | **0.55** | **0.89** | **.229** |

Per-regime reward (unconditioned -> cost-conditioned): `default` .375 -> .344, `cheap_hints` .528
-> .550, `expensive_hints` -.100 -> **.225**, `tight_budget` .197 -> .153.

- **Read:** cost conditioning works on the objective it trains. The cost-conditioned policy earns
  the highest reward **.318** (+.068 over unconditioned .250, +.115 over best fixed stop .203,
  +.139 over hint-first .179) with mean cost .229 vs .359/.399 for unconditioned/hint-first,
  2.53 attempts vs 2.92/3.14, .55 questions and .89 hints. Its
  biggest gain is `expensive_hints` (-.100 -> .225): it avoids costly hints and stops earlier
  (success 50.0% -> 37.5% there), plus a smaller `cheap_hints` gain (.528 -> .550).
- **Tradeoff:** it is more conservative, so overall success is 54.7% vs 60.9% unconditioned and
  locked test accuracy is .823 vs .850 (and below fixed ask/hint-first .856/.859). It trails the
  unconditioned policy on `default` and `tight_budget`, where the unconditioned policy received
  all 1,200 training steps vs ~300 per regime for the cost-conditioned policy. This is the first
  cost-conditioned policy; more regime-balanced data/iterations and NME-learner training are open.

---

### 5.28 Learned distance heuristic-guided Sokoban planner: 100/100 with 12.8× fewer expansions than BFS

§5.20-§5.21 produced an exact BFS planner and a D4-augmented DAgger policy. `nme/sokoban.py` and
`scripts/train_sokoban_heuristic.py` now add a **learned heuristic-guided push planner**:

- **Training labels (reverse BFS, labels only):** `all_state_distances(level)` runs reverse BFS
  from all goal states over the tiny `(player, boxes)` state graph, giving exact shortest
  moves-to-goal for every solvable state (deadlocks are absent). On 300 training levels (seeds
  `0..299`) we sample 80 solvable states plus 40 random valid states per level: 36,000 base states
  (27,521 solvable, 8,479 deadlock states labeled 60; max solvable distance 39). Features are the
  198-dim direct grid features with the step scalar zeroed (`state_feature_batch`). D4 symmetry
  augmentation of states (labels invariant) expands this to 288,000 training states.
- **Heuristic network:** 198 -> 256 ReLU -> 256 ReLU -> 1 MLP (116,993 parameters) trained 12
  epochs with Adam MSE (batch 512, lr 1e-3, distance normalized by 30) on the ROCm GPU; loss
  .1745 -> .01345. Data collection takes 7.5 s, training 38.7 s, and the whole benchmark 66 s.
- **Planner:** `plan_with_heuristic(level, heuristic_fn, weight=w, max_expansions=2000)` runs
  weighted best-first search over `(player, boxes)` states with priority `g + w*h`, duplicate
  g-best pruning, batch heuristic scoring, and a 2,000-expansion cap. The primary weight is
  **1.0** (A* with the learned approximate heuristic); weights 1.5 and 2.0 are swept.

Held-out results (100 levels, seeds `900000..900099`):

| Planner | Solved | Mean steps | Mean pushes | Mean expanded | Max exp | Optimal path rate | Mean gap | Wall s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| exact BFS | 100/100 | 13.06 | 4.97 | 1063.7 | 5054 | 100% | 0.00 | 0.58 |
| Manhattan w=1.0 | 96/100 | 12.59 | 4.77 | 327.0 | 2000 | 100% | 0.00 | 0.40 |
| Manhattan w=1.5 | 97/100 | 12.68 | 4.80 | 243.8 | 2000 | 99.0% | 0.01 | 0.33 |
| Manhattan w=2.0 | 99/100 | 13.04 | 4.86 | 153.0 | 2000 | 87.9% | 0.15 | 0.19 |
| **learned heuristic w=1.0** | **100/100** | 13.42 | 4.95 | **83.4** | **651** | 77.0% | 0.36 | 3.03 |
| learned heuristic w=1.5 | 100/100 | 13.56 | 4.99 | 61.0 | 753 | 71.0% | 0.50 | 2.08 |
| learned heuristic w=2.0 | 100/100 | 13.95 | 4.99 | 55.5 | 899 | 64.0% | 0.89 | 1.89 |
| D4 DAgger greedy (§5.21) | 56/100 | 17.05* | 4.29 | — | — | — | — | 8.2 |
| D4 DAgger TTA (§5.21) | 75/100 | 16.85* | 5.07 | — | — | — | — | 8.2 |

`*` DAgger steps are means over solved episodes; pushes are means over all 100 episodes (no search).
- **Read:** the learned heuristic is the only guide that solves **100/100** at every weight. At
  w=1.0 it cuts mean expanded states **12.75× vs exact BFS** (83.4 vs 1063.7; max 651 vs 5054)
  while finding 77% optimal-length paths with only +0.36 moves / +0.03 pushes average (13.42 vs
  13.06 steps, 4.95 vs 4.97 pushes). Higher weights reduce expansions further (61.0 / 55.5) at
  larger optimality gaps (.50/.89). It also dominates the DAgger policy's success (100% vs 75%
  TTA / 56% greedy) and needs no action-cloning dataset. Matching-Manhattan weighted A* is a
  strong fast baseline at w=2 (99/100, 153.0 mean expansions, gap .15); w=1.0 solves 96/100 at
  327.0 mean expansions (257.3 on solved-only) with optimal paths.
- **Honest limits:** the learned heuristic is not admissible (regression from reverse-BFS labels;
  deadlocks use a fixed target 60), so w=1 A* is not guaranteed optimal and the 2000-expansion cap
  is not formal completeness; at w=2 tuned Manhattan A* has a lower optimality gap (99/100 vs
  100/100). Despite 12.8× fewer expansions, wall-clock is 3.0 s vs 0.6 s for exact BFS because of
  per-node feature/MLP Python overhead; batched NumPy inference or a smaller distilled heuristic
  would be needed to turn expansion savings into wall-clock speedup. It is still not NME
  self-editing: §5.29 follows with a learned box/push-subgoal policy + Q-ordered backtracking
  search; still open are NME edits on the learned components and larger levels.

---

### 5.29 Learned box/push subgoal policy + Q-ordered backtracking search: 97/100 with 7.9 push-state expansions

§5.28's distance heuristic improved push *search*; the open Sokoban item was a learned
box/target subgoal selector. `nme/sokoban.py` and `scripts/train_sokoban_push_policy.py` now add
a **learned push-subgoal Q-policy** that scores candidate pushes directly and executes/explores
them through a symbolic shortest-walk layer:

- **Subgoal layer (`nme/sokoban.py`):** `legal_pushes(level, player, boxes)` enumerates every
  executable box/direction push: the player must be able to walk (BFS avoiding walls/boxes) to
  the cell behind a box and the destination must be free. Each candidate carries its walk path,
  `walk_steps`, `push_action`, and next `(player, boxes)` state. `run_push_policy` runs the greedy
  closed-loop policy (chosen push = lowest predicted Q; optional cycle avoidance masks pushes
  returning to an already-visited state). `plan_push_subgoals` runs depth-first search over legal
  pushes ordered by predicted Q: its first descent is exactly greedy+cycle-avoidance, and on a
  deadlock or pruned cycle it backtracks to the next-best push subgoal up to an expansion cap
  (primary 60 scored states; path limits 40 pushes / 120 steps).
- **Candidate features:** each legal push is represented by **213 dims** = the 198-dim global
  grid state (`state_feature_batch`) + **15 local subgoal features** (`box_r/c`, `dest_r/c`,
  direction one-hot, box/destination on-target, boxes-on-target fraction after, box-to-nearest
  target, matching Manhattan distance after, walking steps, destination dead-corner flag).
  `transform_push_candidate_inputs` applies D4 rotations/reflections to both the global board and
  local coordinates/direction; tests verify it matches recomputing features on the transformed
  level for all 8 views.
- **Training labels (reverse BFS, labels only):** on 300 training levels (seeds `0..299`) we
  sample 120 solvable states per level (all with exact distance > 0): 36,000 base states ->
  **184,901 legal push candidates** (mean 5.14/state; 134,160 lead to a solvable next state and
  50,741 to a deadlock state). Each push is labeled with the exact optimal cost of taking it,
  `walk_steps + 1 + V(next_state)` from `all_state_distances`, with deadlock/capped pushes set to
  60 and labels normalized by 30 (max solvable cost 47). No BFS distances are queried by the
  policy or DFS at evaluation time. D4 augmentation of candidate inputs (costs invariant)
  expands training to **1,479,208 candidates**.
- **Network and training:** 213 -> 256 ReLU -> 256 ReLU -> 1 MLP (**120,833 parameters**), Adam
  MSE, batch 512, lr 1e-3, 20 epochs, seed 0 on the ROCm GPU; loss **.07391 -> .00770**. Data
  collection 9.7 s, D4 augmentation 2.1 s, training 340.1 s, full benchmark **362.4 s (~6.0 min)**.
  Evaluation uses CPU inference; no test-time symmetry averaging is used.

Held-out results (100 levels, seeds `900000..900099`; means over solved episodes except
expanded/max/cap hits over all 100; optimal rate/gap vs exact BFS over solved):

| Planner | Solved | Mean steps | Mean pushes | Mean expanded | Max exp | Cap hits | Optimal path rate | Mean gap | Wall s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| exact BFS | 100/100 | 13.06 | 4.97 | 1063.7 | 5054 | 0 | 100% | 0.00 | 0.45 |
| learned distance heuristic A* w=1.0 (§5.28 saved) | 100/100 | 13.42 | 4.95 | 83.4 | 651 | 0 | 77.0% | 0.36 | 2.66 |
| push-Q greedy (no cycle avoidance) | 90/100 | 14.18 | 4.96 | 5.3 | 16 | 0 | 57.8% | 1.63 | 0.30 |
| push-Q greedy + cycle avoidance | 94/100 | 15.80 | 5.39 | 5.8 | 23 | 0 | 55.3% | 3.15 | 0.33 |
| push-Q DFS cap 20 | 95/100 | 15.79 | 5.38 | 6.2 | 20 | 5 | 54.7% | 3.13 | 0.34 |
| push-Q DFS cap 40 | 96/100 | 15.96 | 5.45 | 7.1 | 40 | 4 | 54.2% | 3.24 | 0.38 |
| **push-Q DFS cap 60 (primary)** | **97/100** | 16.33 | 5.55 | **7.9** | **60** | **3** | 53.6% | 3.56 | 0.41 |

Greedy failures are 10 loops without cycle avoidance and 4 deadlocks + 2 loops with cycle
avoidance; all 3 DFS failures at cap 60 are expansion-cap hits (0 exhausted-within-budget
failures).
- **Validation (seeds `800000..800099`, used for the recipe/cap, not test tuning):** exact BFS
  100/100 (13.14 steps, 867.2 expanded); push-Q greedy 96/100, greedy+cycle-avoidance 100/100
  (15.77 steps, 5.33 pushes, 5.33 expanded, max 17); DFS caps 20/40/60 all 100/100 with 5.33
  mean expansions and 0 cap hits (cap 60 is already enough on every validation level).
- **Read:** symbolic walking + a learned push-subgoal scorer is enough to solve most levels with
  almost no search. Cycle avoidance raises greedy success 90% -> 94% (+4, at 5.3 -> 5.8 mean
  expanded states); Q-ordered DFS backtracking adds +3 over greedy+avoid (94% -> 97%) for 5.8 ->
  7.9 mean expanded states. The primary 60-expansion cap solves **97/100** with **10.6× fewer
  push-state expansions than the §5.28 distance-heuristic A*** (7.9 vs 83.4; max 60 vs 651) and
  **135× fewer than move-level BFS** (1063.7 vs 7.9; BFS expands individual moves while
  push-state planners expand macro push states and solve walking inside each expansion). CPU
  evaluation is 0.41 s vs 2.66 s for distance-heuristic A* and 0.45 s for exact BFS. It also
  clearly beats the D4 DAgger action policy's 75/100 TTA (§5.21) at the push-subgoal level.
- **Tradeoff and limits:** the push-Q DFS is not optimal and not complete: success is 97% vs 100%
  for exact BFS and distance-heuristic A*, mean steps 16.33 vs 13.06 (+3.27) and pushes 5.55 vs
  4.97. Only 52/97 solved episodes are BFS-optimal (53.6%; 80/97 within 5 steps, median gap 0),
  with 9 detours >10 steps and one 63-step detour. The 3 test failures are all 60-expansion cap
  hits; a bigger cap can recover some but loses the low-expansion advantage. Training takes ~6
  min on the ROCm GPU vs 66 s for §5.28, and labels require reverse-BFS distances and a symbolic
  walker (no pixels/vision). It is not NME self-editing; §5.30 applies the NME grow/tune/stop
  edit loop to a compact 17-dim push-subgoal selector, while full NME edits on the 213-dim
  push-Q/heuristic components and larger levels remain open.

---

### 5.30 NME grow/tune/stop edit-loop Sokoban push-subgoal selector: 75.7% greedy / 88.0% DFS from width 1

§5.29's push-Q MLP used 213 inputs and 120,833 parameters. `nme/sokoban_nme.py` and
`scripts/train_sokoban_nme.py` now apply NME's own **grow/tune/stop edit loop** to a compact
**17-dim push-subgoal selector**:

- **Compact subgoal input (`compact_push_subgoal_features`):** 2 global progress scalars
  (boxes-on-target fraction, step fraction) + the 15 local push features from §5.29 (box and
  destination coordinates, direction one-hot, box/destination on-target flags, boxes-on-target
  fraction after the push, nearest box-to-target distance, matching Manhattan distance after,
  walking steps, destination dead-corner flag). The selector is NME's `GrowingMLP` starting at
  width 1 (17 -> 1, 20 parameters) with max width 10.
- **Near-optimal push labels and gate:** 60 training-family levels (seeds `0..59`) × 100 sampled
  solvable states -> 6,000 states / **30,804** legal push candidates (positive rate 34.4%,
  gap==0 rate 23.4%, 8,278 deadlock candidates). A push is positive when it leads to a solvable
  next state and its exact cost gap `walk_steps + 1 + V(next) - V(state)` is <= 2 from reverse-BFS
  labels (deadlock cost 60; labels only). Levels 0..49 form the training pool (25,583 candidates;
  12,000 sampled, 35.3% positive); levels 50..59 form a separate **5,221-candidate validation
  gate** (3,000 sampled, 33.2% positive) used by NME to accept or roll back edits. Validation
  (seeds `800000..800099`) and locked test (seeds `900000..900099`) levels are never used for
  training or gating.
- **Edit loop (`NMESokobanPushLearner`):** persistent `GrowingMLP`, 4 sessions × up to 8 edit
  rounds per seed, saved NME Q-controller (`results/nme_controller.npz`, greedy) choosing
  `tune` / `neuron` / `neuron_2` / `stop`; horizon 8, 150 inner Adam steps per edit, lr .04,
  max width 10, random birth, stop enabled. Each accepted edit needs gate utility improvement
  (`acc - .5*BCE`), otherwise NME restores its snapshot; stop ends the session immediately.
  Three seeds (`0,1,2`) initialize the net with RNG `seed+11` and edit/birth RNG `seed+23`.
- **Learned structure (3 seeds):** initial width 1 (20 params) -> final width **10** (180
  synapses, **191 parameters**) for all seeds. Mean 31.0 edit attempts (30-32), 9.33 kept (8-10;
  keep rate 30.2%), 1.0 stop (0-2), cost 3.33; action counts mean tune 18.0, neuron 0, neuron_2
  13.0, stop 1.0. Gate accuracy ends .7847-.7867 (loss .459-.470). Kept edits are concentrated
  in the first two sessions (seeds keep 7+3, 6+2, and 5+4 = 10, 8, 9 edits), with one more kept
  edit for seed 2 in session 3; session 4 keeps zero edits and seeds 0 and 2 end with a stop, so
  the editor hits its width-10 setting and saturates quickly.

Held-out results (3 NME seeds, 100 validation + 100 locked test levels; solved counts are means
over seeds with [min-max]; other columns are seed means over solved episodes except
expanded/max/cap hits over all 100; test seeds `900000..900099`):

| Policy | Test solved | Mean steps | Mean pushes | Mean expanded | Max exp | Cap hits | Optimal path rate | Mean gap | Eval wall s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| initial width-1 NME net, greedy+avoid | 2.3/100 [1-3] | 15.56 | 4.11 | 5.2 | 9.7 | 0 | 44.4% | 3.44 | 0.18 |
| initial width-1 NME net, DFS cap 60 | 14.3/100 [12-18] | 27.84 | 7.88 | 54.6 | 60 | 85.7 | 27.8% | 15.56 | 1.14 |
| **NME grow/tune/stop, greedy+avoid** | **75.7/100 [73-79]** | 16.12 | 5.16 | 6.0 | 26.3 | 0 | 40.0% | 4.07 | 0.20 |
| NME grow/tune/stop, DFS cap 20 | 85.0/100 [83-86] | 16.93 | 5.34 | 8.0 | 20 | 15.0 | 38.0% | 4.48 | 0.24 |
| NME grow/tune/stop, DFS cap 40 | 87.3/100 [86-88] | 17.82 | 5.61 | 10.7 | 40 | 12.7 | 37.0% | 5.23 | 0.33 |
| **NME grow/tune/stop, DFS cap 60 (primary)** | **88.0/100 [87-89]** | 17.92 | 5.65 | **13.2** | 60 | 12.0 | 36.0% | 5.32 | 0.41 |
| §5.29 213-dim push-Q MLP, DFS cap 60 (greedy+avoid 94/100) | 97/100 | 16.33 | 5.55 | 7.9 | 60 | 3 | 53.6% | 3.56 | 0.55 |
| exact BFS | 100/100 | 13.06 | 4.97 | 1063.7 | 5054 | 0 | 100% | 0.00 | 0.45 |

- **Validation (seeds `800000..800099`, 3-seed aggregate):** NME grown greedy+avoid
  **81.7/100 [77-84]** (15.86 steps, 5.20 pushes, 5.5 expanded), DFS cap 60 **92.3/100 [90-96]**
  (17.40 steps, 5.59 pushes, 10.4 expanded, 7.7 cap hits); exact BFS 100/100 (13.14 steps, 867.2
  expanded). Test is 4-6 points below validation, a moderate generalization gap for the compact
  selector.
- **Read:** the NME edit loop reliably turns a 20-parameter width-1 network that solves 2.3%
  greedy / 14.3% DFS into a 191-parameter width-10 selector solving **75.7% greedy / 88.0% DFS**
  across all three seeds (min 73% / 87%). It uses **80.4× fewer expanded states than move-level
  BFS** (13.2 vs 1063.7) and **633× fewer parameters than the §5.29 push-Q MLP** (191 vs
  120,833), while slightly beating D4 DAgger TTA (75/100) on greedy+avoid and clearly beating it
  on DFS. Greedy+avoid is already close to DFS cap 60 (75.7% -> 88.0% for +7.3 expanded states).
- **Tradeoff and limits:** the §5.29 213-dim MLP remains stronger on success and search cost
  (97% vs 88% DFS; 94% vs 75.7% greedy; 7.9 vs 13.2 expanded), with only 3 cap hits vs 12.0 for
  NME, and its BFS-optimal path rate is higher (53.6% vs 36.0%, mean gap 3.56 vs 5.32); NME's
  advantage is its 633× smaller model. NME's late-session saturation (zero kept edits after
  session 2, stops in 2/3 seeds) shows the saved controller's grow/tune/stop policy and width-10
  cap limit further gains; better stop/edit control or wider growth would be needed. The compact
  selector still uses reverse-BFS labels, the symbolic walking layer and local engineered
  features (no pixels). §5.31 tests its size-agnostic features on larger 6×6 two-box levels
  and §5.32 applies NME edits to the full 213-dim candidate component; multi-box/7×7 levels
  and the distance-heuristic stack remain open.

---

### 5.31 NME compact push-subgoal selector transfers zero-shot to 6×6 two-box Sokoban: 85.0% DFS / 72.3% greedy

§5.30's selector uses normalized 17-dim local/progress features and a 191-parameter NME-grown
net, so unlike the 213-dim §5.29 MLP it is not tied to a 5×5 board. `scripts/eval_sokoban_nme_larger.py`
tests that claim on **6×6 two-box** Sokoban with 4 internal walls:

- **Zero-shot transfer:** load the three §5.30 5×5 NME checkpoints unchanged (no 6×6 labels
  for training or gating). Generate 100 validation levels (seeds `800000..800099`) and 100 locked
  test levels (`900000..900099`) at 6×6; evaluate greedy push selection (with/without cycle
  avoidance) and Q-ordered DFS caps 20/40/60 (primary 60), max 40 pushes / 120 steps.
- **Target adaptation probe:** 60 6×6 two-box training-family levels (seeds `0..59`) × 100
  states -> 6,000 states / **32,201** candidates (33.4% positive, 7,367 deadlock candidates).
  Levels 0..49 form the training pool (26,970 candidates; sample 12,000); levels 50..59 form a
  separate **5,231-candidate gate** (sample 3,000). The 6×6 validation/test levels are disjoint.
  One seed (0) is trained fresh from width 1 and one continues from the saved 5×5 checkpoint,
  each for 4 sessions × up to 8 NME grow/tune/stop edits with the same saved controller.
- **Baselines:** exact BFS solves **100/100** validation and test levels; test means **16.97
  steps**, **6.53 pushes**, **2,892.2 expanded move states** (0.98 s). An untrained width-1 NME
  net solves only **3.7/100** greedy+avoid and **8.3/100** DFS60 (6-11 range; 91.7 cap hits).
- **Adaptation probe (single seed 0):** fresh 6×6 training grows width 1 -> 10, keeps 14/32
  edits (gate acc .753), and reaches **70/100 greedy / 83/100 DFS60** on test. Continuing from
  the saved 5×5 checkpoint keeps only 3/32 edits and reaches **71/100 / 82/100**. Both are
  slightly below the seed-0 zero-shot transfer (**76/100 greedy / 84/100 DFS60**), so more
  same-box-count target labels/editing do not improve this compact prior in the one-seed probe.

Held-out zero-shot results (3 seeds, 100 locked 6×6 two-box test levels; solved counts are means
over seeds with [min-max]; other columns are seed means over solved episodes except
expanded/max/cap hits over all 100; test seeds `900000..900099`):

| Policy | Test solved | Mean steps | Mean pushes | Mean expanded | Max exp | Cap hits | Optimal rate | Mean gap | Eval s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| initial width-1 NME net, greedy+avoid | 3.7/100 [1-7] | 22.59 | 5.54 | 6.4 | 16.3 | 0 | 30.0% | 7.90 | 0.17 |
| initial width-1 NME net, DFS60 | 8.3/100 [6-11] | 29.72 | 8.19 | 56.5 | 60 | 91.7 | 20.0% | 14.31 | 1.02 |
| **NME 5×5→6×6 zero-shot, greedy+avoid** | **72.3/100 [66-76]** | 25.09 | 7.57 | 9.6 | 36.7 | 0 | 30.0% | 9.12 | 0.26 |
| NME zero-shot, DFS20 | 75.0/100 [68-80] | 24.37 | 7.25 | 10.5 | 20 | 25.0 | 29.0% | 8.53 | 0.28 |
| NME zero-shot, DFS40 | 82.0/100 [75-89] | 27.10 | 8.16 | 14.6 | 40 | 18.0 | 27.0% | 10.82 | 0.37 |
| **NME zero-shot, DFS60 (primary)** | **85.0/100 [81-90]** | 29.41 | 8.95 | **18.0** | 60 | 15.0 | 26.0% | 13.03 | 0.45 |
| exact BFS | 100/100 | 16.97 | 6.53 | 2892.2 | 14310 | 0 | 100% | 0.00 | 0.98 |

- **Validation:** the same zero-shot ensemble reaches **69.0/100 [64-74]** greedy+avoid and
  **77.7/100 [72-81]** DFS60 on 100 6×6 validation levels; the locked test sample is higher, and
  no target test data is used for selection.
- **Read:** changing the board from 25 to 36 interior cells costs only **3.0 points DFS**
  (88.0% -> 85.0%) and **3.3 points greedy** (75.7% -> 72.3%) relative to §5.30, with search
  expansions rising 13.2 -> 18.0 (1.36×) and steps 17.92 -> 29.41. The NME net, its 191
  parameters, and its saved controller are unchanged: normalized box/destination coordinates,
  walking steps, matching distance and progress scalars carry over without 6×6 retraining.
- **Three-box stress (limit):** the same zero-shot models on 30 held-out 6×6 **three-box**
  levels solve **44.4% greedy / 52.2% DFS60** (13.3 / 15.7 of 30; 14.3 cap hits) vs exact BFS
  30/30 (21.3 steps, 8.6 pushes). The local 17 features describe the pushed box and progress but
  not enough of the other boxes; board-size transfer works for the same two-box structure,
  multi-box context remains open.

**Honest limits:** this tests board size with the same two-box structure, not 7×7/4-box scaling;
the three-box probe is weak. The adaptation results are one-seed probes (not a tuned multi-seed
comparison), and §5.32 handles the separate full 213-dim NME edit experiment. The selector still
uses reverse-BFS labels, engineered local features and a symbolic walker; full recursive NME
self-editing remains open.

---

### 5.32 NME grow/tune/stop edits on the full 213-dim push-Q component: 73.0% greedy / 85.0% DFS

§5.30 used 17 engineered local/progress features; §5.29's full 213-dim push-Q MLP used 120,833
parameters. `nme/sokoban_nme.py` now supports `feature_mode="full"` and
`make_full_candidate_cost_scorer`, and `scripts/train_sokoban_nme_full.py` applies the NME
grow/tune/stop edit loop directly to the **full 213-dim candidate component**:

- **Data:** 60 5×5 training-family levels × 100 sampled solvable states -> **30,804** full
  candidate rows (198-dim global board + 15 local push features; 34.4% near-optimal positive,
  8,278 deadlock candidates). Exact labels are reverse-BFS push costs with positive labels only
  for solvable pushes within a 2-move gap. D4 augmentation (costs invariant) expands this to
  **246,432** candidates; the training sample is 8,000 from the 204,664 train-level D4 candidates,
  and the edit gate is 1,500 from the 41,768 held-out training-family D4 candidates (levels
  50..59). Validation/test levels are never used for training or gating.
- **Edit loop:** persistent `GrowingMLP` starts at width 1 (213 -> 1), max width 24; the saved NME
  Q-controller chooses tune/neuron/neuron_2/stop, 4 sessions × up to 8 edits, 100 inner Adam steps
  per edit, lr .04, random birth, D4 augmentation. Every edit is accepted only if validation
  utility improves on the 1,500-candidate gate, otherwise NME restores the snapshot.
- **Learned structure (3 seeds):** widths 7 / 7 / 9 (mean 7.67), **1,506 / 1,506 / 1,936**
  active parameters (mean **1,649**; 73× fewer than the §5.29 120,833-param MLP); 32 edit attempts
  each, 4.33 kept on average (13.5% keep rate), gate accuracy .7604 / loss .5068, no stop actions,
  cost 131.4. All kept edits occur in session 1; sessions 2-4 accept none, so the net plateaus at
  width 7-9 despite the 24-unit cap.

Held-out test results (3 seeds, 100 levels, seeds `900000..900099`; solved counts are means with
[min-max]; other columns are seed means over solved episodes except expanded/max/cap hits over
all 100):

| Policy | Test solved | Mean steps | Mean pushes | Mean expanded | Max exp | Cap hits | Optimal rate | Mean gap | Eval s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| initial width-1 full NME net, greedy+avoid | 4.0/100 [2-6] | 15.61 | 3.78 | 5.6 | 15.3 | 0 | 47.0% | 5.14 | 0.17 |
| initial width-1 full NME net, DFS60 | 18.0/100 [15-22] | 31.03 | 8.62 | 52.9 | 60 | 82.0 | 19.0% | 18.36 | 0.98 |
| **full-213 NME, greedy+avoid** | **73.0/100 [67-79]** | 14.52 | 4.66 | 5.5 | 21.3 | 0 | 46.0% | 2.84 | 0.16 |
| full-213 NME, DFS20 | 83.0/100 [78-88] | 15.71 | 4.91 | 8.0 | 20 | 17.0 | 42.0% | 3.59 | 0.21 |
| full-213 NME, DFS40 | 84.7/100 [82-89] | 16.10 | 4.99 | 11.1 | 40 | 15.3 | 42.0% | 3.86 | 0.27 |
| **full-213 NME, DFS60 (primary)** | **85.0/100 [83-89]** | 16.10 | 4.99 | **14.1** | 60 | 15.0 | 41.0% | 3.85 | 0.32 |
| compact §5.30 NME, greedy+avoid / DFS60 | 75.7 / 88.0 | 17.92 (DFS) | 5.65 | 13.2 | 60 | 12.0 | 36.0% | 5.32 | 0.41 |
| §5.29 213-dim push-Q MLP, greedy+avoid / DFS60 | 94 / 97 | 16.33 (DFS) | 5.55 | 7.9 | 60 | 3 | 53.6% | 3.56 | 0.55 |
| exact BFS | 100/100 | 13.06 | 4.97 | 1063.7 | 5054 | 0 | 100% | 0.00 | 0.68 |

- **Validation (seeds `800000..800099`):** full-213 NME greedy+avoid **74.0/100 [70-80]**,
  DFS60 **86.0/100 [84-89]**, mean 13.6 expanded and 16.30 steps. Test is within ~1 point of
  validation for both success metrics; no test data is used for selection.
- **Read:** NME edits on the raw 213-dim candidate component lift the width-1 net from **4.0%
  greedy / 18.0% DFS** to **73.0% greedy / 85.0% DFS**. The full-feature net uses 1,649
  parameters, 8.6× more than the compact 191-param §5.30 selector, but 73× fewer than the §5.29
  MLP. It is close to compact on DFS (85.0 vs 88.0) and slightly below on greedy (73.0 vs 75.7),
  while its successful paths are shorter/fewer-push (14.52 steps / 4.66 pushes greedy and 16.10 /
  4.99 DFS) and it uses 14.1 push-state expansions vs 13.2 compact. The large §5.29 MLP remains
  stronger (94/97; 7.9 expansions): at this NME scale, raw board features do not beat the
  engineered compact selector, and the 120k-param MLP is what converts full features into higher
  success.
- **Honest limits:** the full-feature NME loop accepts edits only in its first session (4-5 of 32
  attempts) and never stops; the saved controller/width account for the plateau. It is still a
  direct-state classifier with reverse-BFS labels and a symbolic walking layer, not recursive
  self-editing, and it trails both the compact selector and the large MLP. §5.33 improves this
  variant with error-guided births and a 3-seed ensemble (78.0% greedy / 92.0% DFS); the
  distance-heuristic stack, multi-box/7×7 levels and recursive editor edits remain open.

---

### 5.33 Error-guided full-213 NME births + 3-seed ensemble: 78.0% greedy / 92.0% DFS, beating the compact ensemble

§5.32's random-birth full-213 nets plateaued at width 7-9 and reached 73.0% greedy / 85.0% DFS.
`scripts/train_sokoban_nme_full.py` now exposes the NME `error_grad_first` birth mode, which guides
the first added neuron(s) along the negative BCE gradient and then uses ordinary random births.
`scripts/eval_sokoban_nme_ensemble.py` compares single seeds and probability-averaged ensembles of
the compact §5.30 and error-guided full-213 models on the same 100 validation and 100 locked test
levels; exact BFS is the reference. No test data selects seeds or ensemble members.

- **Error-guided full-213 recipe:** same full feature data, D4 augmentation, split, 4 sessions ×8
  edits, 100 inner steps, lr .04 and width cap 24 as §5.32, with `birth_mode="error_grad_first"`.
  Three seeds grow to widths **5 / 5 / 9** (mean 6.33), **1,076 / 1,076 / 1,936**
  parameters (mean **1,363**); 32 attempts each, 3.67 kept (11.5%), no stops, gate accuracy
  .7782 / loss .4873, cost 132.9.
- **Single-seed test:** **74.7/100 greedy [72-77]** and **86.0/100 DFS60 [85-88]**, with
  14.9 steps / 4.72 pushes greedy, 16.56 / 5.19 DFS, 13.7 mean expanded and 14.0 cap hits.
  Per-seed DFS is 88 / 85 / 85; validation aggregate is 79.0/100 greedy and 91.3/100 DFS.
- **3-seed probability ensemble:** averaging predicted near-optimal-push probabilities reaches
  **78.0/100 greedy and 92.0/100 DFS60** on locked test levels, with **17.45 steps**, **5.42
  pushes**, **10.9 mean expanded**, 8 cap hits, 41.3% BFS-optimal paths and mean gap 4.93.
  Validation ensemble is **81.0/100 greedy / 94.0/100 DFS60**.

Held-out test results (100 levels, seeds `900000..900099`; single rows are seed means with
[min-max]; expanded/cap hits over all 100):

| Policy | Test solved | Mean steps | Mean pushes | Mean expanded | Max exp | Cap hits | Optimal rate | Mean gap | Eval s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| full-213 error-guided single, DFS60 | 86.0/100 [85-88] | 16.56 | 5.19 | 13.7 | 60 | 14.0 | 40.0% | 4.36 | 0.33 |
| **full-213 error-guided 3-seed ensemble, DFS60** | **92.0/100** | 17.45 | 5.42 | **10.9** | 60 | 8 | 41.3% | 4.93 | 0.45 |
| compact §5.30 3-seed ensemble, DFS60 | 90.0/100 | 17.73 | 5.77 | 12.2 | 60 | 10 | 36.7% | 5.04 | 0.42 |
| compact §5.30 single mean, DFS60 | 88.0/100 [87-89] | 17.92 | 5.65 | 13.2 | 60 | 12.0 | 36.0% | 5.32 | 0.41 |
| §5.29 213-dim push-Q MLP, DFS60 | 97/100 | 16.33 | 5.55 | 7.9 | 60 | 3 | 53.6% | 3.56 | 0.55 |
| exact BFS | 100/100 | 13.06 | 4.97 | 1063.7 | 5054 | 0 | 100% | 0.00 | 0.68 |

Greedy+avoid comparison: full error-guided single **74.7%**, compact single mean **75.7%**;
full ensemble **78.0%**, compact ensemble **78.0%**, big MLP **94%**.
- **Read:** error-guided births improve the full-213 single-net result over §5.32 (73.0/85.0 ->
  74.7/86.0) but still leave it slightly below the compact single mean (75.7/88.0). The ensemble
  helps the full-feature family more (86.0 -> 92.0 DFS; greedy 74.7 -> 78.0) than the compact
  family (88.0 -> 90.0; 75.7 -> 78.0), so the three-seed full-213 ensemble **beats the compact
  ensemble by 2.0 DFS points and ties greedy**, with **11% fewer expansions** (10.9 vs 12.2),
  more BFS-optimal paths (41.3% vs 36.7%) and fewer cap hits (8 vs 10). It still trails the
  §5.29 120,833-param MLP on success and expansions. The ensemble uses 3× inference and a total
  of 4,088 parameters across its members (still 29.6× fewer than the big MLP).
- **Honest limits:** this is an ensemble result, not a single-net win; the individual error-guided
  full-213 net remains below compact. The compact ensemble is also a legitimate baseline and is
  included above. The recipe still uses engineered labels, symbolic walking and D4-augmented
  training; §5.34 applies NME edits to a 198-dim residual distance heuristic, but that small
  model remains far behind the §5.28 big heuristic. Multi-box/7×7 levels, heavier perception and
  recursive editor edits remain open.

---

### 5.34 NME residual distance heuristic: 97/100 with 319 expansions, only 2.5% better than Manhattan and 3.8× the §5.28 heuristic

§5.28 trained a 198 -> 256 -> 256 -> 1 MLP on absolute distance-to-goal and reached 100/100 with
83.4 expansions. `nme/sokoban_nme_heuristic.py` instead uses NME to learn only the **residual above
the matching-Manhattan lower bound**:

- **Target and initializer:** `residual = (V(state) - manhattan(state)) / 30` on 198-dim state
  features; a width-1 `PhysicsMLP` starts with zero output weights, so its initial heuristic is
  exactly Manhattan. The planner uses `h = Manhattan + max(0, 30 * residual_prediction)`.
- **Data:** 300 5×5 training-family levels × (120 solvable + 40 random valid states) =
  **48,000 states** (39,493 solvable, 8,507 deadlock-labeled states). Levels 0..249 provide a
  40,000-state training pool (sample 8,000); levels 250..299 provide a separate 8,000-state gate
  (sample 2,000). Validation/test levels are never used for training or gating.
- **NME edits:** one scripted session of four `neuron_2` growths, three tunes, and a stop
  (`[2,2,2,2,0,0,0,3]`), 500 inner Adam steps/edit, lr .005, max width 16, three seeds. Every edit
  is kept only if validation MSE improves; otherwise NME restores its snapshot. This is a scripted
  grow-heavy schedule, not a learned controller, and is stated explicitly in the results.
- **Learned structure:** widths 9 / 7 / 7 (mean 7.67), **1,801 / 1,401 / 1,401** parameters (mean
  1,534; ~76× fewer than the 116,993-param §5.28 MLP). Gate MSE falls from .648 to
  .110 / .103 / .126; each seed attempts 7 edits, keeps 4.33 on average (62% keep rate), and stops
  once. Training takes ~22-28 s per seed; the full benchmark is ~91 s on one CPU thread.

Held-out test results (100 levels, seeds `900000..900099`; NME rows are 3-seed means with
[min-max]; expanded counts are over all 100 levels):

| Planner | Solved | Mean steps | Mean pushes | Mean expanded | Max exp | Optimal rate | Mean gap | Eval s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **NME residual heuristic w=1.0** | **97.0/100 [96-98]** | 13.83 | 4.85 | **318.9** | 2000 | 61.5% | 0.87 | 1.71 |
| Manhattan w=1.0 | 96/100 | 12.59 | 4.77 | 327.0 | 2000 | 100% | 0.00 | 0.38 |
| Manhattan w=2.0 (§5.28 reference) | 99/100 | 13.04 | 4.86 | 153.0 | 2000 | 87.9% | 0.15 | 0.19 |
| §5.28 big learned heuristic w=1.0 | 100/100 | 13.42 | 4.95 | **83.4** | 651 | 77.0% | 0.36 | 3.03 |
| exact BFS | 100/100 | 13.06 | 4.97 | 1063.7 | 5054 | 100% | 0.00 | 0.36 |

- **Validation:** NME residual **99.0/100 [98-100]** with **290.0** mean expanded; Manhattan
  100/100 with 270.9 expanded.
- **Read:** the NME residual improves over Manhattan w=1 by **+1 solved level** (97 vs 96) and
  reduces mean expansions by **2.5%** (318.9 vs 327.0), while remaining much smaller (1,534 vs
  116,993 parameters). However, it is slower per solved path (13.83 vs 12.59 steps), has a much
  lower BFS-optimal rate (61.5% vs 100%) and trails Manhattan w=2 (99/153) and the §5.28 learned
  heuristic (100/83.4) badly. It is a **limited/negative scaling result** for the NME regression
  loop: width 7-9 with one hidden layer and a scripted schedule does not learn a strong distance
  function, even though it learns a useful residual over Manhattan. Per-seed test results are
  96/326 (seed 0), 98/275 (seed 1), 97/355 (seed 2); seed 1 is the best single residual model but
  still needs ~3.3× the §5.28 expansions.
- **Honest limits:** no D4 augmentation, one hidden layer, only 8,000 training states and 500 inner
  steps per edit; the schedule is scripted, not learned. The absolute-distance component has not
  been made competitive by NME; §5.35 follows with a two-layer distilled student, while NME
  growing that two-layer model remains open.

---

### 5.35 Two-layer distilled distance heuristic: 99/100 with 191.8 expansions, 2.3× the §5.28 teacher

The distillation alternative in `nme/sokoban_distill_heuristic.py` and
`scripts/train_sokoban_distill_heuristic.py` uses the saved §5.28 198 -> 256 -> 256 -> 1
heuristic as a teacher and trains a compact two-layer student on D4-augmented state features:

- **Student:** 198 -> 128 ReLU -> 128 ReLU -> 1, **42,113 parameters** (2.78× smaller than the
  116,993-parameter teacher). Inputs are the same 198-dim direct grid features; target is the
  teacher's normalized distance output. Training uses 20,000 D4-augmented states from levels
  0..249 and 4,000 gate states from levels 250..299, Adam MSE, 40 epochs, batch 512, lr 1e-3,
  seed 0. Teacher gate MSE is .01493; distilled student gate MSE is .02633. Training takes 10.3 s
  on the ROCm GPU; the complete benchmark takes 57.7 s.
- **Inference:** heuristic is `max(0, 30 * student(state_features))`; weighted A* uses weight 1.0
  and a 2,000-expansion cap. Validation and locked test use 100 levels each; no test data is
  used for training or selection.
- **Read:** the student solves **99/100** test levels with **191.8** mean expansions, **13.54**
  steps, **4.94** pushes, 72.7% BFS-optimal paths and mean gap .55. It improves substantially on
  the one-layer NME residual (97/100, 318.9 expansions) and Manhattan w=1 (96/100, 327.0), using
  a compact 42k-parameter two-layer net. It still trails the §5.28 teacher (100/100, 83.4;
  2.3× more expansions) and Manhattan w=2 (99/100, 153.0; 1.25× more expansions), so distillation
  compresses the heuristic but does not replace the strong teacher.

Held-out test results (100 levels, seeds `900000..900099`; NME residual is a 3-seed mean with
[min-max]; other rows are single runs/references):

| Planner | Solved | Mean steps | Mean pushes | Mean expanded | Max exp | Optimal rate | Mean gap | Eval s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| NME residual one-layer w=1 | 97.0/100 [96-98] | 13.83 | 4.85 | 318.9 | 2000 | 61.5% | 0.87 | 1.71 |
| Manhattan w=1 | 96/100 | 12.59 | 4.77 | 327.0 | 2000 | 100% | 0.00 | 0.38 |
| **two-layer distilled student w=1** | **99/100** | 13.54 | 4.94 | **191.8** | 2000 | 72.7% | 0.55 | 15.36 |
| Manhattan w=2 (§5.28 reference) | 99/100 | 13.04 | 4.86 | 153.0 | 2000 | 87.9% | 0.15 | 0.19 |
| §5.28 teacher w=1 | 100/100 | 13.42 | 4.95 | **83.4** | 651 | 77.0% | 0.36 | 3.03 |
| exact BFS | 100/100 | 13.06 | 4.97 | 1063.7 | 5054 | 100% | 0.00 | 0.36 |

- **Validation:** student **100/100**, mean **180.2** expanded, 13.76 steps, 71.0% optimal;
  teacher reference 100/100 at 83.4 test (the validation teacher run is not re-evaluated here).
- **Honest limits:** distillation is a supervised compression baseline, not NME grow/tune/stop
  self-editing; the student architecture is fixed and trained from teacher labels, and it still
  trails the teacher and Manhattan w=2. §5.36 follows with a genuinely growing two-layer NME
  regressor; multi-box/7×7 Sokoban, interaction-policy training on NME trajectories, heavier
  external perception, and Infestation remain open.

---

### 5.36 Genuinely growing two-layer NME residual heuristic: 99/100 with 162.8 expansions

`nme/sokoban_nme_two_layer.py` implements the two-layer growth that §5.35 lacked. The network is
**198 -> h1 -> h2 -> 1** with ReLU units; a `neuron_2` edit inserts two units into *both* hidden
layers with function-preserving zero outgoing weights, then tunes. The output weights start at
zero, so the initial residual is exactly zero (Manhattan). The learner prefits, then runs a
scripted NME grow/tune/stop schedule; every post-prefit edit must strictly improve validation MSE
on the 4,000-state gate, otherwise the pre-edit parameters are restored.

- **Recipe:** start widths **32×32**; prefit 3,000 Adam minibatch steps; five `neuron_2` attempts
  and one tune, each with 1,000 steps (batch 512, lr 1e-3), then stop. Uses 20,000 D4-augmented
  training states from levels 0..249 and 4,000 gate states from levels 250..299; D4 expands
  48,000 base states to 384,000.
- **Learned structure (3 seeds):** widths **38×38 / 38×38 / 34×34**, parameters
  **9,083 / 9,083 / 7,991** (mean 8,719). Mean edits attempted 6.0, kept 2.33, one stop per seed;
  gate MSE falls from .0462 to .0438 on average. Training takes 53-68 s per seed; the complete
  benchmark is 266 s on the ROCm GPU (including evaluation).
- **Validation:** 100/100 solved, mean **131.5** expanded, 13.93 steps, 70.0% BFS-optimal paths.
- **Test:** **99/100 [98-100]** solved, mean **162.8** expanded, **13.76** steps, **4.91**
  pushes, 66.3% BFS-optimal and mean gap .745. Per-seed test expansions are 163.5 / 190.0 /
  134.9.

Held-out test results (100 levels, seeds `900000..900099`; where applicable multi-seed means):

| Planner | Solved | Mean steps | Mean pushes | Mean expanded | Max exp | Optimal rate | Mean gap | Eval s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| NME one-layer residual | 97/100 | 13.83 | 4.85 | 318.9 | 2000 | 61.5% | 0.87 | 1.71 |
| fixed distilled student | 99/100 | 13.54 | 4.94 | 191.8 | 2000 | 72.7% | 0.55 | 15.36 |
| **growing two-layer NME** | **99/100 [98-100]** | 13.76 | 4.91 | **162.8** | 1600 | 66.3% | 0.74 | 13.03 |
| Manhattan w=1 | 96/100 | 12.59 | 4.77 | 327.0 | 2000 | 100% | 0.00 | 0.38 |
| Manhattan w=2 (§5.28 reference) | 99/100 | 13.04 | 4.86 | 153.0 | 2000 | 87.9% | 0.15 | 0.19 |
| §5.28 teacher w=1 | 100/100 | 13.42 | 4.95 | **83.4** | 651 | 77.0% | 0.36 | 3.03 |
| exact BFS | 100/100 | 13.06 | 4.97 | 1063.7 | 5054 | 100% | 0.00 | 0.36 |

- **Read:** genuine two-layer growth improves the one-layer NME residual from 318.9 to **162.8**
  expansions (1.96× fewer) and from 97 to 99 solved, while beating the fixed distilled student
  (191.8) with a smaller model. It is now close to Manhattan w=2 (99/153; 1.06× more expansions)
  and still trails the §5.28 teacher (100/83.4; 1.95× more). The growth is validation-gated and
  function-preserving in both layers; starts at 32×32 rather than width 1, and the schedule is
  scripted rather than chosen by a learned controller. No test data is used for training/gating.
- **Honest limits:** the NME regressor still does not beat the teacher or the best hand-crafted
  weighted A* baseline; 8.7k parameters and width 34-38 are far smaller than the 116k teacher.
  §5.37 extends the same growth idea to multi-box 6×6 three-box levels; interaction-policy
  training on NME trajectories, heavier external perception, and Infestation remain open.

---

### 5.37 Growing two-layer NME residual on 6×6 three-box Sokoban: 73.7% solved, beating Manhattan w=1 but not w=2

The same two-layer growth learner is extended to **6×6 interior, 3 boxes, 4 internal walls**;
the 258-dim direct state features replace the 198-dim 5×5 features. The 60-level training family
provides 7,800 base states (6,400 solvable + 1,400 deadlock-labeled); D4 augmentation gives
62,400; training samples 20,000 states and the gate 4,000. The model starts at 32×32, prefits for
5,000 steps, then runs five 1,000-step `neuron_2` attempts, one tune, and stop; every post-prefit
edit is validation-MSE-gated with exact rollback.

- **Learned structure (3 seeds):** widths 34×34 / 32×32 / 34×34; parameters 10,031 / 9,377 /
  10,031 (mean 9,813). Each seed attempts 6 edits, keeps 0 / 0 / 1, and stops once. Prefit MSE
  .1030 falls only to .1016; training takes 73-74 s per seed and the full benchmark 823 s
  (~13.7 min) on the ROCm GPU, including level generation and evaluation.
- **Validation (50 levels):** NME **32.3/50 (64.7%)**, mean **1,144** expanded; Manhattan w=1
  19/50 (1,619 expanded), w=2 **39/50** (943 expanded); exact BFS 50/50.
- **Test (100 locked levels):** **73.7/100 [66-83]**, mean **21.35** steps, **7.47** pushes,
  **979.7** expanded, 39.1% BFS-optimal, mean gap 1.96. It beats Manhattan w=1 by **+21.7
  solved points** and 1.40× fewer expansions, but still trails Manhattan w=2 (81/776.4) and exact
  BFS (100/19,681 expanded).

| Planner | Test solved | Mean steps | Mean pushes | Mean expanded | Max exp | Optimal rate | Mean gap |
|---|---:|---:|---:|---:|---:|---:|---:|
| **growing two-layer NME residual (6×6, 3 boxes)** | **73.7/100 [66-83]** | 21.35 | 7.47 | **979.7** | 2000 | 39.1% | 1.96 |
| Manhattan w=1 | 52/100 | 17.02 | 6.62 | 1371.7 | 2000 | 100% | 0.00 |
| Manhattan w=2 | 81/100 | 19.46 | 7.28 | 776.4 | 2000 | 67.9% | 0.49 |
| exact BFS | 100/100 | 20.74 | 7.99 | 19,681.4 | 69,317 | 100% | 0.00 |

- **Read:** the multi-box result is positive against the unweighted Manhattan baseline, but the
  gain comes mostly from the prefit rather than accepted growth: only 2 of 18 gated edits were
  kept (0 / 0 / 1 across seeds), and the residual model is still weaker than both the tuned Manhattan w=2
  search and exact BFS. It solves substantially more levels than one-step Manhattan (73.7% vs
  52.0%) with 1.4× fewer expansions, but tuned Manhattan still solves 7.3 more points with 1.26×
  fewer expansions.
- **Honest limits:** this is 6×6 three-box/4-wall only, not 7×7 or four-box; the validation set is
  50 levels; the gate rarely accepts growth in this harder state space, and the scripted schedule
  is not a learned controller. The residual base is still Manhattan, not a learned absolute
  distance. §5.38 follows with a box-aware 7×7 three-box scaling probe; multi-box/7×7 improvement,
  interaction-policy training on NME trajectories, heavier external perception, and Infestation
  remain open.

---

### 5.38 Box-aware growing two-layer NME residual on 7×7 three-box Sokoban: 64% test solved, beating Manhattan w=1 but not w=2

`scripts/train_sokoban_nme_two_layer_7x7.py` is a scoped single-seed 7×7 scaling probe. It uses
7×7 three-box/6-wall levels and augments the 326-dim grid state with eight box-aware summaries
(matching Manhattan, min/max box-target distance, dead-corner/wall-edge box fractions, player
reachability, player-box distance, off-target fraction) for **334 input dims**.

- **Data:** 40 training-family levels × (100 solvable + 30 random valid states) = **5,200 states**
  (4,268 solvable + 932 deadlock), D4 to 41,600; 20,000 train / 4,000 gate states. No test data is
  used for training or gating.
- **Learner:** start 32×32, prefit 5,000 Adam minibatch steps, five `neuron_2` attempts and one
  tune (1,000 steps each), stop. Validation-MSE gate accepts an edit only on strict improvement.
  The gate accepted **0 of 6** edits; final widths remain 32×32, parameters 11,809, prefit/final
  MSE .1709. Training takes 81 s; the complete benchmark takes 499 s (~8.3 min) on the ROCm GPU.
- **Validation (30 levels):** NME **21/30 (70%)**, mean 1,175 expanded; Manhattan w=1 8/30
  (1,675 expanded), w=2 19/30 (1,116); exact BFS 30/30.
- **Test (50 locked levels):** NME **32/50 (64%)**, mean **23.72** steps, **8.38** pushes, **1,165**
  expanded, 50.0% BFS-optimal, mean gap 2.03. It beats Manhattan w=1 by **+14 solved levels**
  (18/50) and 1.37× fewer expansions, but trails Manhattan w=2 (39/50, 916.5 expanded) and exact
  BFS (50/50, 38,793 expanded).

| Planner | Test solved | Mean steps | Mean pushes | Mean expanded | Max exp | Optimal rate | Mean gap |
|---|---:|---:|---:|---:|---:|---:|---:|
| **box-aware growing two-layer NME (7×7, 3 boxes)** | **32/50** | 23.72 | 8.38 | **1165.4** | 2000 | 50.0% | 2.03 |
| Manhattan w=1 | 18/50 | 17.72 | 7.50 | 1594.5 | 2000 | 100% | 0.00 |
| Manhattan w=2 | 39/50 | 21.05 | 8.36 | 916.5 | 2000 | 69.2% | 0.51 |
| exact BFS | 50/50 | 22.26 | 8.92 | 38,793.1 | 96,321 | 100% | 0.00 |

- **Read:** the box-aware residual generalizes the prefit to a 7×7 multi-box board and beats
  unweighted Manhattan, but the validation gate rejected **every** growth/tune candidate, so this
  is effectively a single 32×32 prefit model, not a successful growth benchmark. It trails tuned
  Manhattan w=2 by seven solved levels and 1.27× more expansions, and exact BFS remains perfect.
- **Honest limits:** single seed, 30 validation / 50 test levels, 7×7 three-box/6-wall only; no
  accepted growth, no learned edit controller, and no 7×7 four-box run. §5.39 follows with a
  box-aware 6×6 four-box search gate; multi-box NME growth, interaction-policy training on NME
  trajectories, heavier external perception, and Infestation remain open.

---

### 5.39 Box-aware search gate on 6×6 four-box Sokoban: prefit 13/30, 0/6 edits accepted

The next multi-box probe uses **6×6 interior, 4 boxes, 8 internal walls** and 266-dim box-aware
state features (258 grid dims + the same eight summaries as §5.38). A search-aware gate replaces
the strict MSE gate: after each candidate edit, three held-out validation levels are solved with
the candidate heuristic (max 2,000 expansions); the edit is accepted only if it improves the
(successes, negative mean expansions) score, with exact rollback otherwise.

- **Data:** 20 training-family levels × (60 solvable + 20 random states) = **1,600 base states**
  (1,212 solvable + 388 deadlock), D4 to 12,800; 8,000 train / 2,000 gate samples. The search gate
  uses three separate levels (seeds `700000..700002`); test levels are never used.
- **Learner:** start 32×32, prefit 3,000 Adam steps, five growth attempts and one tune, each 1,000
  steps, then stop. Search-gate candidates all scored **0/3 solved, 2,000 expanded** (the three
  gate levels were too hard at the 2,000 cap), so **0 of 6 edits** were accepted; the model remains
  32×32, 9,633 parameters, gate MSE .2264. Training takes 106 s; the complete benchmark takes 519 s
  (~8.7 min) on the ROCm GPU.
- **Validation (15 levels):** NME **7/15 (46.7%)**, mean 1,560 expanded; Manhattan w=1 1/15
  (1,898), w=2 4/15 (1,656); exact BFS 15/15.
- **Test (30 locked levels):** NME **13/30 (43.3%)**, mean **25.54** steps, **8.54** pushes,
  **1,400.9** expanded, 15.4% BFS-optimal, mean gap 3.38. It beats Manhattan w=1 (3/30,
  1,904.1) and w=2 (11/30, 1,529.1) on success and uses fewer expansions, but exact BFS solves
  all 30 (81,151.6 expanded).

| Planner | Test solved | Mean steps | Mean pushes | Mean expanded | Max exp | Optimal rate | Mean gap |
|---|---:|---:|---:|---:|---:|---:|---:|
| **box-aware/search-gated NME (6×6, 4 boxes)** | **13/30** | 25.54 | 8.54 | **1400.9** | 2000 | 15.4% | 3.38 |
| Manhattan w=1 | 3/30 | 19.00 | 8.67 | 1904.1 | 2000 | 100% | 0.00 |
| Manhattan w=2 | 11/30 | 21.91 | 9.09 | 1529.1 | 2000 | 90.9% | 0.09 |
| exact BFS | 30/30 | 30.47 | 11.17 | 81,151.6 | 465,280 | 100% | 0.00 |

- **Read:** the box-aware prefit is a real feature improvement for four-box search: it beats both
  Manhattan baselines on solved levels and uses fewer expansions than w=2, although its paths are
  much less optimal and exact BFS remains perfect. The **search-aware growth gate did not work**
  on this state space: all three validation levels failed at the cap, so no candidate could
  improve the gate score and no growth was accepted. This is a negative result for the controller,
  not evidence that function-preserving growth helps four-box levels.
- **Honest limits:** single seed, 15 validation / 30 test levels, 20 training levels, 8 internal
  walls; no accepted growth; the gate needs easier or more informative validation levels, or a
  learned controller, before it can drive four-box growth. 7×7 four-box levels, interaction-policy
  training on NME trajectories, heavier external perception, and Infestation remain open. §5.40
  tests a hybrid MSE/search gate, §5.41 a learned edit controller, and §5.42 refocuses the roadmap
  on the live self-editing core after an audit.

---

### 5.40 Hybrid MSE + search gate on 6×6 four-box Sokoban: 1/6 edits accepted, test regresses 15→11

`scripts/train_sokoban_nme_two_layer_4box_hybrid.py` keeps the §5.39 6×6 four-box data and
266-dim box-aware features, but tries to make the growth gate informative: a candidate edit is
accepted only if it improves the planner score `(successes, negative mean expansions)` on three
easier gate levels (6 walls, seeds `700000..700002`) **and** its validation MSE is at most
`1.10×` the current MSE. The intent was to stop accepting MSE-improving edits that hurt search
while rejecting search-improving edits that destroy the regression fit.

- **Data / learner:** same 20 levels → 1,600 states → 12,800 D4 states, 8,000 train / 2,000 gate,
  32×32 start; prefit 3,000 steps, five `neuron_2` attempts (1,000 steps each) and one tune (3,000
  steps). Training 95 s; complete benchmark 491 s (~8.2 min) on the ROCm GPU.
- **Gate:** the initial 3-level score was `(1 solved, 1,786.3 expanded)`. All six candidates
  reached 2/3 solved, but only the candidate with MSE `.2368` (`<= .2194 × 1.10` and improving
  the gate score to 2 solved / 1,577.7 expanded) passed the MSE tolerance; the other five were
  rejected, including a candidate scoring 2 solved / 1,045 expanded with MSE `.2650` just above
  the tolerance. **1 of 6 edits accepted**, widths grew 32×32 → **34×34** (10,303 params), and
  gate MSE rose `.2194 → .2368`.
- **Validation (15 levels):** prefit 7/15 (1,353.3 expanded) → grown **8/15** (1,310.7 expanded).
- **Locked test (30 levels):** prefit **15/30** (1,371.2 expanded) → grown **11/30** (1,445.8
  expanded, 30.36 steps, 9.91 pushes, 0% BFS-optimal, gap 5.0). Manhattan w=1 3/30 (1,904.1),
  w=2 11/30 (1,529.1), exact BFS 30/30 (81,151.6).

| Planner | Test solved | Mean steps | Mean pushes | Mean expanded | Optimal rate | Mean gap |
|---|---:|---:|---:|---:|---:|---:|
| box-aware prefit (6×6, 4 boxes) | **15/30** | 29.73 | 10.20 | 1,371.2 | 13.3% | 4.27 |
| hybrid-gated grown (34×34) | 11/30 | 30.36 | 9.91 | 1,445.8 | 0.0% | 5.00 |
| Manhattan w=1 | 3/30 | 19.00 | 8.67 | 1,904.1 | 100% | 0.00 |
| Manhattan w=2 | 11/30 | 21.91 | 9.09 | 1,529.1 | 90.9% | 0.09 |
| exact BFS | 30/30 | 30.47 | 11.17 | 81,151.6 | 100% | 0.00 |

- **Read:** the hybrid gate did accept one structural edit and improved the three gate levels and
  the 15-level validation split, but the edit **regressed the locked test split by four solved
  levels**. The gate is still selecting noise on three levels, and MSE tolerance is a poor proxy
  for planner quality. This is a negative result for hand-designed hybrid gating and motivates a
  learned controller trained on edit outcomes (§5.41).
- **Honest limits:** single seed, 15 validation / 30 locked test levels, 3 gate levels, 6 edit
  attempts; no multi-seed estimate.

---

### 5.41 Learned edit controller on 6×6 four-box Sokoban: 25 candidates, 3 positives, LOSO AUC 0.11, fallback edits regress

`nme/sokoban_edit_controller.py` + `scripts/train_sokoban_nme_4box_controller.py` implement a
small learned edit controller over 12 cheap candidate features: units added, tune flag,
validation MSE before/delta/relative delta, prediction-shift mean/max, search successes and
normalized expansions (delta and after), and post-edit width. Candidates are a pool of
`tune`, normal `neuron2`, and **isolated** growth edits (`isolate2`, `isolate4`, `isolate2_long`)
where `growth_gradient_mask` freezes the old branch and trains only new units, preserving the
prefit function exactly while learning a correction.

- **Controller data:** 5 prefit seeds × 5 candidate kinds = **25 candidate outcomes**. Each
  candidate is scored on 3 search-gate levels (seeds `700000..700002`) and labelled by whether it
  improved the planner score on 4 separate controller levels (seeds `600000..600003`) by more
  solved levels or ≥2% lower mean expansions at equal solved levels. Only **3 of 25** candidates
  were positive. A leave-one-seed-out logistic regression (5 folds) reached accuracy .88 by
  predicting all negative, **balanced accuracy .50, precision/recall 0, AUC .106**; the selected
  threshold was 1.0, so **no candidate ever cleared the learned threshold**.
- **Final run:** 3 fresh prefit seeds (0, 1, 2), 15 validation + 30 locked test levels, 2 edit
  steps per seed. Every accepted edit came from the conservative safety fallback (best candidate
  with MSE ≤ 1.02× current and non-worse search score), and all six were `isolate4`, growing each
  model from 32×32 to **40×40** (12,361 params). The complete benchmark took **2,754 s (~45.9
  min)** on the ROCm GPU (25 controller candidates + 30 final candidates, each with search/planner
  evaluations); dataset build 86.7 s.
- **Per-seed locked test:** seed 0 prefit **15/30** (1,371.2 expanded) → grown **13/30** (1,448.1);
  seed 1 **18/30** (1,315.9) → **16/30** (1,394.5); seed 2 **12/30** (1,540.5) → **14/30**
  (1,463.9).
- **Aggregate (3 seeds):** prefit mean **15.0/30** and 1,409.2 expanded → grown mean **14.33/30**
  and 1,435.5 expanded; validation mean 6.33/15 → 6.67/15 (expanded 1,451.6 → 1,418.5).
  Baselines (same test levels): Manhattan w=1 3/30 (1,904.1), w=2 11/30 (1,529.1), exact BFS
  30/30 (81,151.6).

| Planner (3-seed mean on 30 locked levels) | Test solved | Mean expanded | Max expanded | Mean steps |
|---|---:|---:|---:|---:|
| box-aware prefit | **15.0/30** | 1,409.2 | 2,000 | 29.87 |
| learned-controller grown (fallback edits) | 14.33/30 | 1,435.5 | 2,000 | 29.71 |
| Manhattan w=1 | 3/30 | 1,904.1 | 2,000 | 19.00 |
| Manhattan w=2 | 11/30 | 1,529.1 | 2,000 | 21.91 |
| exact BFS | 30/30 | 81,151.6 | 465,280 | 30.47 |

- **Read:** the learned controller **did not learn** at this sample size: only 3 positive examples
  and 22 negatives across 5 seeds, so LOSO AUC fell below chance and every final acceptance was a
  heuristic fallback. The fallback's isolated 4-unit growth was near-neutral on average but
  slightly negative overall (15.0 → 14.33 solved). The isolated-growth primitive is useful—it
  preserves the prefit function and never blew up—but 25 candidate labels are far too few for a
  12-feature controller.
- **Honest limits:** one dataset, 25 controller samples, 3 positive labels, 3 final seeds, 6
  fallback edits, no 7×7 four-box run, and no evidence that learned edit control helps multi-box
  Sokoban yet. More candidate data, active/online label collection, or a much smaller controller
  feature set is required.

---

### 5.42 Trust-region live self-editing + combined gate/confirmation check: main stream keeps v1, harmful stress survivor rejected

An audit after §5.41 flagged that game-ladder breadth was crowding out NME's core self-editing
thesis: the live loop's gate-passing updates were all rolled back on probation (3/3 main, 16/17
stress), parametric self-improvement stayed at v0 while retrieval did the work, and the edit menu
was still only tune/+1/+2/stop. This section fixes the live promotion path first; §8 reorders the
roadmap around the self-editing core.

Changes in `nme/controller.py`, `nme/live.py`, `scripts/live_loop.py`, `scripts/live_stress.py`:

- **Proximal trust region during replay:** `QNetwork.td_update(..., anchor=active_q,
  anchor_lambda=2.0)` adds the penalty `0.5 * λ * mean((Q_cand(s) - Q_active(s))^2)` on replay
  states, preventing the candidate Q-network from drifting far from the active snapshot. The
  anchor is built from the active parameters inside `train_candidate`.
- **Two-stage promotion with independent confirmation:** after the 24-task gate suite, a
  candidate must also pass a separate 24-task confirmation suite (fresh tasks, seeds `8.6M`/`6.6M`)
  under the same non-inferiority tolerances; otherwise promotion is rejected before probation.
  An optional **paired-bootstrap** non-inferiority gate/probation (`use_paired_gate`,
  `use_paired_rollback`; 500 resamples, 95% one-sided lower bound over per-case results) is
  implemented and tested, but is conservative and produced 0 promotions in the main dev sweep.
- **Combined gate+confirmation non-inferiority (new):** after passing gate and confirmation
  separately, the candidate must also have **mean accuracy non-inferiority across both suites**
  (`0.5 * (gate_acc_delta + confirmation_acc_delta) >= 0`, and mean return delta `>= 0`). This
  rejects candidates that squeeze through each suite's `.01` tolerance while being net
  accuracy-negative across both. Main-stream update 4 has gate acc `-.0030` / confirmation
  `+.0030` (mean **0.0**) and mean return `+.0702`, so it still passes; the previously harmful
  stress update 3 had gate acc `-.0043` / confirmation `-.0017` (mean **-.0030**), so it is
  rejected before promotion. Enabled by default in the scripts; `--no-combined-check` restores
  the previous behavior.
- **Serving-configuration check:** when enabled, the candidate is also evaluated on the gate suite
  with validated retrieval enabled and must be non-inferior to the current serving policy.
- **No destructive pruning by default, gentler hindsight:** ablations showed sleep pruning
  (`consolidation_prunes=1`) was the dominant source of probation regression; live updates now
  default to `consolidation_prunes=0` (pruning remains available as a config flag and in §5.13),
  and live hindsight fits **20 epochs** instead of 60. `trust_region_lambda=2.0`, confirmation and
  serving and combined checks are the new defaults; the original §5.14 configuration remains
  reproducible with `--trust-region 0 --consolidation-prunes 1 --hindsight-epochs 60
  --no-confirmation --no-serving-check --no-combined-check`.

**Main repeated-prototype stream (50 requests, 10 prototypes; `results/live_trust_region/`):**

| Metric | Frozen blend | Old live (§5.14) | New trust-region live |
|---|---:|---:|---:|
| Stream test accuracy | .9566 | .9560 | **.9569** |
| Stream val accuracy | .9544 | .9533 | **.9550** |
| Stream shaped return / cost | 4.121 / .52 | 3.930 / .56 | 4.063 / .52 |
| Held-out regression suite val | .9067 | **.9141** | .9084 |
| Held-out regression suite return | 1.983 | **2.480** | 2.119 |
| Promotions / rollbacks / active | — | 3 / 3 / v0 | **1 / 0 / v1** |

- The single promotion is update 4: gate val `.9067 → .9036` (within the `.01` tolerance) and
  return `1.983 → 2.043`; confirmation val `+.0030` / return `+.0810`; serving check val `-.0039`
  / return `-.0152` (within tolerance). The post-promotion probe gave val `.9284` vs baseline
  `.9323` (drop `.0039 ≤ .01`) and return `3.5546` vs `3.6000` (drop `.0455 ≤ .05`), so **v1
  survived**; final stream test/val are now slightly above frozen and return improved over old
  live, though old live's v0 + retrieval still gives the strongest held-out regression-suite
  gate score. The snapshot is a real parametric survivor, not yet a decisive quality win.
- **SQLite parity:** `results/live_sqlite_trust_region/summary.json` reproduces the JSONL run
  exactly on stream/final metrics, promotions, rollbacks and version stack (62 s vs 69 s in the
  latest single-process runs).

**Multi-seed unseen-prototype stress (`results/live_stress_trust_region/`, 3 seeds; ~178 s):**

| Condition | Frozen test / val / return | New live test / val / return | Promotions / rollbacks (hindsight) | Final gate live val / return |
|---|---:|---:|---:|---:|
| unseen_mix | .9637 / .9640 / 4.323 | .9620 / .9635 / 4.175 | **2 / 2** (18) | .9041 / 1.998 |
| hard_unseen | .6660 / .6879 / -1.582 | .6660 / .6879 / -1.582 | **0 / 0** (9) | .9067 / 1.983 |

- **Harmful stress survivor rejected:** with the combined gate+confirmation check, unseen_mix
  seed-1 update 3 (gate acc `-.0043`, confirmation acc `-.0017`, mean **-.0030**) is rejected
  before promotion. The two remaining promoted candidates (seed 0 and seed 2 update 4) both roll
  back on the independent probe, so all unseen_mix seeds stay at **active v0**; there is **no
  harmful surviving snapshot**. Final gate live val/return improves from `.9029 / 1.982` to
  **`.9041 / 1.998`** (frozen `.9067 / 1.983`), and stream test/val/return improve from
  `.9612/.9633/4.192` to **`.9620/.9635/4.175`** (still slightly below frozen
  `-.0017/-.0005/-.148`). Hard unseen still verifies only 1/72 episodes and promotes nothing;
  poisoning defenses quarantine 21/21 per stress run.
- **Read:** trust-region + confirmation + combined non-inferiority **fixes the main-stream
  rollback problem** (one update survives, zero rollbacks, stream test/val above frozen) and
  **prevents the harmful stress survivor** by requiring net accuracy non-inferiority across gate
  and confirmation. Stress candidates are now either rejected or rolled back by the independent
  probe, so candidate quality in unseen families remains the bottleneck (no stress snapshot
  survives), but the deployed stress loop no longer ends on a harmful updated snapshot. The
  paired-bootstrap gate is implemented but too conservative; the audit's wider edit-menu and
  hybrid-backbone items are now addressed in §5.43–§5.47.
- **Honest limits:** trust-region λ=2.0, no-prune, 20 hindsight epochs, confirmation/serving/
  combined checks were selected from small dev diagnostics; stress has 3 seeds and now ends at
  v0 with 2 promotions / 2 rollbacks (no surviving stress snapshot); the pair-bootstrap option
  did not produce a promotion in dev; and production multi-tenant separation remains deferred as
  documented in §6.

---

### 5.43 Wider edit menu on the original NME suite: adapter rank, LR edits and on-demand sleep (neutral/negative)

The audit's second core item was that NME's menu—tune / +1 / +2 / stop—is micro-NAS rather than
a real self-editing space. `nme/adapters.py` + `nme/extended_loop.py` +
`scripts/train_extended_nme.py` implement and benchmark a **10-action** menu on the original NME
classification task distribution:

- **Menu:** `tune`, `neuron`, `neuron_2`, **`adapter_1`, `adapter_2`** (LoRA-style low-rank delta
  `U @ V` on W1, born with zero `U` columns so growth is function-preserving), **`adapter_prune`**
  (remove the rank with smallest `||u||·||v||`), **`lr_up` / `lr_down`** (per-episode LR scale
  ×2 / ×0.5, clamped to `[.25, 4]`), **`sleep`** (on-demand consolidation: prune the least
  important adapter rank or neuron and retrain 20 steps at half LR), and `stop`. Costs: base
  action cost plus `.04`/adapter rank, `.01`/LR change, `.03`/sleep call.
- **Network / state:** `AdapterMLP` subclasses `GrowingMLP` with adapter `U,V` and an editable
  LR scale; gradients/training include the adapter. State features are the original 18 plus
  adapter-rank fraction, normalized log2 LR scale, and adapter-active flag (**21 dims**).
- **Training:** Double DQN + replay, 1,200 meta-train episodes, 4 updates/episode, batch 64,
  buffer 5,000, lr .002, gamma .99, target update 150, warmup 100, seed 0; meta-dev seed `810000`
  selected episode 1200; locked meta-test seed `920000`, 48 tasks/kind = **192 tasks**, identical
  tasks/init seeds to the original 4-action NME. Training 127.6 s; full benchmark 251.6 s
  (~4.2 min) on one CPU thread (meta-test evaluation 123.7 s for 8 policies).

| Policy (locked 192-task meta-test) | Val acc | Test acc | Width | Params | Cost | Return | Steps | Stop |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **NME-extended (10 actions)** | .9420 | .9358 | 4.14 | **17.5** | **.42** | 4.24 | 7.07 | .77 |
| NME original (4 actions, `nme_controller.npz`) | .9486 | **.9439** | 6.35 | 26.4 | .55 | 4.24 | 6.33 | .77 |
| always `neuron_2` | **.9539** | **.9490** | 9.15 | 37.6 | .95 | 3.29 | 8.00 | .00 |
| always `adapter_2` | .7699 | .7609 | 1.00 | 15.4 | .43 | 1.10 | 8.00 | .00 |
| always `lr_up` | .7661 | .7595 | 1.00 | 5.0 | .19 | 1.16 | 8.00 | .00 |
| always `sleep` | .7407 | .7330 | 1.00 | 5.0 | .40 | .90 | 8.00 | .00 |
| always `stop` (no edits) | .5120 | .5181 | 1.00 | 5.0 | .00 | .00 | 1.00 | 1.00 |

- **What the learned extended editor used:** on the locked test its greedy action distribution was
  `neuron` .374, `lr_down` .206, `lr_up` .148, `stop` .109, `neuron_2` .074, `sleep` .072,
  `adapter_prune` .015, `tune` .002, **`adapter_1` .000, `adapter_2` .000**; mean final adapter
  rank **0.00** and mean final LR scale .956. Adapters appeared in the exploration/early dev
  policies (e.g., dev episode 250 had rank .62, episode 750 rank 1.78) but the best-return greedy
  checkpoint dropped them.
- **Read:** the wider menu is a **neutral/negative result for adapter rank** in this setting and a
  small positive for optimization-level edits: the extended controller uses LR edits and sleep to
  cut parameters by 34% and cost by 23% at the **same return** (4.24), but loses **.81 test
  accuracy points** vs the 4-action controller and never keeps adapter rank greedily. On a small
  dense MLP where full weights are already tuned, a low-rank delta on W1 (input dim 2, max rank 4)
  does not compete with neurons; adapters should matter in the **frozen-backbone** hybrid setting,
  which is the next prototype rather than assuming LoRA helps dense NME. `always neuron_2` has the
  best raw accuracy (.9490) but costs .95 and earns lower return (3.29).
- **Honest limits:** single seed, one task distribution, 10-action DQN; no multi-seed estimate;
  `sleep` on a width-1/no-rank net can be a no-op (as in the circle trace) yet still pays cost;
  adapter rank is capped at 4 and input dim is 2; no frozen backbone yet.

---

### 5.44 Hybrid frozen backbone + NME-managed plastic adapter: first prototype (frozen features strong, NME adapter trails linear probe)

The audit's third core item was to stop adding game domains and build the hybrid architecture:
a frozen backbone paired with an NME-managed plastic adapter. `nme/backbone.py` +
`scripts/train_hybrid_nme.py` are the first scoped prototype.

- **Frozen backbone:** a 32-unit tanh feature encoder is pretrained with **task-specific linear
  heads** on **160 meta-train tasks** (40 per kind, task seed `12345`, separate from dev/test),
  500 steps, batch 32 tasks, lr .01, seed 0, in **3.3 s** on CPU. The encoder is then frozen and
  saved (`results/hybrid_backbone/backbone.npz`); each new task uses an `AdapterMLP` on its 32-D
  frozen features with the §5.43 **10-action extended menu** (tune / neuron / neuron_2 / adapter
  rank / prune / LR up-down / sleep / stop), 21 state features.
- **Training / splits:** Double DQN + replay, 1,200 meta-train episodes, same hyperparameters as
  §5.43; meta-dev seed `810000` selected episode 1200; locked meta-test seed `920000`,
  48 tasks/kind = **192 tasks**, identical to the original NME suite. Training 100.0 s; full
  benchmark **247.8 s (~4.1 min)** on one CPU thread (meta-test evaluation 143.9 s including the
  linear-probe baseline).

| Policy (locked 192-task meta-test) | Val acc | Test acc | Final rank | Width | Params | Cost | Return | Steps | Stop |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **NME-hybrid-adapter (frozen features)** | .9434 | .9378 | .10 | 1.82 | 66.4 | **.49** | **4.60** | 6.91 | .68 |
| NME original 4-action (raw inputs) | .9486 | **.9439** | — | 6.35 | 26.4 | .55 | 4.24 | 6.33 | .77 |
| NME extended 10-action (raw inputs) | .9420 | .9358 | .00 | 4.14 | 17.5 | .42 | 4.24 | 7.07 | .77 |
| **linear probe on frozen features** (300 Adam steps, no edit cost) | **.9505** | **.9511** | — | 1.00 | 33 | — | — | — | — |
| always `neuron_2` (frozen features) | **.9599** | **.9525** | — | 7.69 | 262.6 | 5.45 | -2.78 | 8.00 | .00 |
| always `adapter_2` (frozen features) | .8704 | .8648 | 3.77 | 1.00 | 159.4 | .38 | 2.45 | 8.00 | .00 |
| always `tune` (frozen features) | .8663 | .8582 | — | 1.00 | 35.0 | .16 | 3.05 | 8.00 | .00 |
| always `sleep` (frozen features) | .8315 | .8224 | — | 1.00 | 35.0 | .40 | 3.06 | 8.00 | .00 |
| always `stop` (no edits) | .4919 | .4900 | — | 1.00 | 35.0 | .00 | .00 | 1.00 | 1.00 |

- **Frozen features are useful:** a plain linear head trained for 300 Adam steps on the frozen
  features reaches **.9511 test** (linear .9708, band .9409, xor .9417, circle .9508), above both
  from-scratch NME (.9439) and the NME hybrid (.9378). The pretrained encoder learned features that
  make all four boundary families nearly linearly separable; `always neuron_2` on frozen features
  reaches the best raw accuracy (.9525) but its 32-D inputs make neuron cost enormous (5.45 cost,
  -2.78 return).
- **What NME's adapter did:** the hybrid controller gets the **best cost-aware return among the
  NME policies (4.60)** at the lowest NME cost (.49) and small width (1.82), but loses .61 test
  points vs the raw 4-action controller and 1.33 points vs the linear probe. Its greedy action
  distribution is `adapter_prune` .619, `sleep` .108, `stop` .099, `lr_down` .062, `neuron_2` .055,
  `adapter_1` .025, `neuron` .017, `lr_up` .007, `tune` .005, `adapter_2` .004; mean final rank
  .10. Because `adapter_prune` on a rank-0 adapter performs a no-op prune followed by ordinary
  training, most of that .619 is effectively cheap tuning—not real rank pruning. Adapter rank is
  kept only 10% on average.
- **Read:** the first hybrid prototype confirms the **backbone** half of the thesis—pretrained
  frozen features + a cheap linear probe already beat from-scratch NME—but the **NME-managed
  adapter** half is not yet a win: on a 32-D frozen encoder the optimal plastic layer looks more
  like a simple linear/bottleneck head with LR/regularization edits than a growing MLP, and the
  10-action controller spends most actions on tune-equivalent pruning and stopping. The next
  hybrid step is a linear/bottleneck adapter with explicit rank/regularization/freeze edits and
  **a harder verifier-backed domain** (unit-tested code diffs or formal physics), rather than
  another 2-D classification suite.
- **Honest limits:** the verifier here is still the small 2-D classification validation utility,
  not unit-tested code or a formal math/physics verifier; the backbone is a 32-unit tanh encoder
  trained on the same task families, not a pretrained language/vision model; single seed; the
  linear probe uses 300 steps and no edit-cost accounting so its return is not comparable; the
  `adapter_prune`/`sleep` no-op quirks remain.

---

### 5.45 Verifier-backed hybrid physics adapter: stabilized distilled DQN beats static rank-2 on pass, MSE, return and params

This is the first hybrid benchmark on a **genuine formal verifier**, not a 2-D toy classifier:
physics rung 4 (`two_body_elastic`, equal-mass hard-disk collisions) checked by
`verify_physics` (one-step equation residuals + no-overlap, momentum and kinetic-energy
invariants). `nme/physics_adapter.py` + `scripts/train_physics_adapter_nme.py` implement the
frozen backbone + NME-managed **linear/bottleneck adapter** with 8 actions:

- **Backbone:** 32-unit tanh encoder over the 22-D collision-aware pairwise features,
  pretrained with a shared linear impulse head on **40 source tasks** at radii `.18-.24`
  (500 steps, ~6 s per seed), then frozen.
- **Domain shift:** target meta-dev/test tasks use smaller disks, radius `.08-.14` (source radii
  out of range), so per-task adaptation is needed. Source and target seeds are disjoint; target
  test tasks are locked (seed `9000`, 12 tasks) and never used for backbone, controller, or edit
  selection.
- **Plastic adapter:** linear head initialized from the pretrained head plus a rank-r tanh
  bottleneck on frozen features. Actions: `tune`, `rank_up` (function-preserving zero-outgoing
  birth), `rank_down` (prune lowest-importance rank), `l2_up` / `l2_down` (×2 / ×0.5 weight
  decay), `freeze_linear` (toggle linear-head training), `sleep` (on-demand prune + retrain at
  half LR), `stop`. `rank_down` and `sleep` on a rank-0 adapter are true no-ops. Validation gates
  use state MSE; the formal verifier is evaluated only on the locked test split.
- **Reward calibration + controllers:** `reward_scale=1000`, `action_cost=.01`,
  `rank_cost=.01`, `sleep_cost=.02` (old `200/.02/.04/.03` made second edits negative-reward).
  Three NME variants:
  1. **Hindsight candidate pool:** try every non-stop edit on cloned snapshots per step, keep
     the best strictly positive immediate validation reward, else stop.
  2. **Imitation-distilled Q-network:** collect 120 meta-train hindsight trajectories per seed
     (528-577 state-action pairs), fit Q via cross-entropy (`imitation_update`, 600 steps, batch
     64), snapshot as `NME-imitation-bottleneck`, then DQN fine-tune 800 episodes (eps .5→.05,
     2 updates/episode, gamma .97, hidden 32) **with imitation regularization**: one additional
     cross-entropy step per episode on a random teacher batch at lr .0005, anchoring the policy
     to hindsight while TD learns rewards. `NME-bottleneck-adapter` is the best checkpoint on a
     **16-task meta-dev suite selected by lowest validation MSE** (the physics objective), not
     noisy dev return. This stabilization fixed the previous seed-0 regression: all three seeds
     now select fine-tuned episodes (200 / 400 / 200) whose test pass exceeds their imitation
     snapshot (.514>.509, .482>.477, .564>.549).
- **Runtime:** full 3-seed benchmark **438 s (~7.3 min)** on one CPU thread (~6 s backbone +
  ~38-51 s teacher collection + ~0.25 s imitation + ~85-95 s DQN + ~6-9 s evaluation per seed).

| Policy (3-seed mean on 12 locked shifted-radius tasks) | Test MSE | Verifier pass | Val MSE | Rank | Params | Steps | Cost | Return |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **NME-bottleneck-adapter (stabilized distilled DQN)** | **.00053 ±.00006** | **.520 ±.034** | .00049 | .97 | 66.1 | 7.72 | .085 | 1.363 |
| NME-imitation-bottleneck | .00054 ±.00005 | .512 ±.030 | .00050 | 1.00 | 67.0 | 7.31 | .077 | 1.354 |
| NME-hindsight-bottleneck | .00057 ±.00001 | .497 ±.019 | .00052 | .58 | 52.8 | 4.17 | **.039** | **1.499** |
| static linear fine-tune | .00070 ±.00003 | .452 ±.004 | .00063 | .00 | 33.0 | 8.0 | .08 | 1.242 |
| static rank-2 fine-tune | .00054 ±.00004 | .504 ±.015 | .00047 | 2.00 | 101.0 | 8.0 | .08 | 1.302 |
| zero-shot pretrained | .00202 ±.00036 | .259 ±.011 | .00206 | .00 | 33.0 | 1.0 | .00 | .00 |
| pure retrieval (40 source-task adapters) | .00138 ±.00019 | .317 ±.015 | .00137 | .00 | 33.0 | 0.0 | .00 | .00 |

- **Stabilized DQN beats static rank-2:** +1.6 verifier-pass points, slightly lower test MSE
  (`.000527` vs `.000544`), **+.061 return**, fewer params (66.1 vs 101), rank .97 vs 2, at
  slightly higher edit cost (.085 vs .08). It beats static linear by **+6.8 pass points**, 1.32×
  lower test MSE and +.121 return, and beats retrieval/zero-shot by **+20.3 / +26.1 points**.
  Greedy actions: `l2_down` .613, **`rank_up` .130**, **`freeze_linear` .109**, `rank_down` .067,
  `tune` .032, `l2_up` .016, `stop` .034; mean final rank **.97**. The imitation snapshot alone
  gets .512 pass / .00054 MSE / 1.354 return; hindsight keeps the best return **1.499** at half
  the cost (.039).
- **Read:** with calibrated reward, hindsight distillation, imitation-regularized fine-tuning and
  val-MSE checkpoint selection, the hybrid frozen-backbone + NME adapter now **beats static
  rank-2 fine-tuning** on pass, MSE, return and parameter count, and clearly beats static linear,
  retrieval and zero-shot. The NME controller uses rank growth, L2 edits, freeze-linear and
  stopping; `sleep` remains unused in this large-data regime.
- **Honest limits:** one physics rung and one small-radius shift regime; 3 seeds; DQN 800
  episodes; teacher set 528-577 pairs (batch acc .42-.49); static baselines ignore edit cost and
  static rank-2 starts with free rank; hindsight validation compute is not priced; backbone is a
  small source-trained tanh encoder, not a large pretrained model.

---

### 5.46 On-demand sleep/pruning pays off in a small-data over-capacity regime

Same benchmark with target **`n_train=24`** and **initial adapter rank 2** (over-capacity),
same shifted radii, reward calibration, distillation/regularization, 16-task val-MSE selection
and locked 12-task test suite (`results/physics_adapter_sleep/`, 3 seeds, **212 s ~3.5 min**):

| Policy (3-seed mean; n_train=24, initial rank 2) | Test MSE | Verifier pass | Val MSE | Rank | Params | Steps | Cost | Return |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **NME-hindsight-bottleneck** | **.00103 ±.00008** | **.382 ±.019** | **.00092** | 1.42 | 81.2 | 2.44 | .023 | **.987** |
| NME-bottleneck-adapter (stabilized distilled DQN) | .00109 ±.00008 | .376 ±.019 | .00100 | 1.64 | 88.7 | 2.14 | .020 | .890 |
| NME-imitation-bottleneck | .00111 ±.00006 | .371 ±.015 | .00103 | 1.69 | 90.6 | 2.03 | **.018** | .881 |
| static linear fine-tune | .00132 ±.00005 | .339 ±.002 | .00118 | .00 | 33.0 | 8.0 | .08 | -1.067 |
| static rank-2 fine-tune | .00130 ±.00008 | .345 ±.005 | .00115 | 2.00 | 101.0 | 8.0 | .08 | -.914 |
| zero-shot pretrained | .00190 ±.00033 | .284 ±.015 | .00193 | 2.00 | 101.0 | 1.0 | .00 | .00 |
| pure retrieval bank | .00129 ±.00017 | .322 ±.010 | .00125 | .00 | 33.0 | 0.0 | .00 | .00 |

- **Sleep actively earns its slot:** learned DQN actions were **`sleep` .189, `freeze_linear`
  .317, `stop` .469, `rank_up` .025** (mean final rank 1.64, down from initial 2, cost .020).
  Hindsight used **`sleep` .171, `freeze_linear` .210, `rank_down` .082, `l2_up` .081,
  `rank_up` .011, `l2_down` .022, `tune` .012, `stop` .411**; imitation used `sleep` .173,
  `freeze_linear` .333, `stop` .493. Mean final rank 1.42-1.69 from initial 2.
- **All NME variants beat static fine-tuning:** NME-hindsight reaches .382 verifier pass vs
  static rank-2 .345 (**+3.7 points**) and linear .339 (**+4.2**), with 1.26× lower test MSE
  (`.00103` vs `.00130`), fewer params (81.2 vs 101), and much higher return (.987 vs -.914).
  Stabilized DQN reaches .376 (+3.1 points over rank-2, MSE .00109, return .890); imitation
  reaches .371 (+2.6 points). All beat retrieval (.322) and zero-shot (.284).
- **Read:** sleep/pruning is regime-dependent—it protects an over-capacity adapter when target
  data are scarce and lets every NME variant beat static full-budget fine-tuning; in the main
  large-data regime it is unused.
- **Honest limits:** `initial_rank=2` supplies free over-capacity; small `n_train=24`, one shift
  regime, 3 seeds; static baselines ignore edit cost; small source-trained backbone.

---

### 5.47 Unit-tested code-diff hybrid benchmark: NME adapter beats static fine-tuning and retrieval on hidden expression-repair tests

`nme/code_repair.py` + `scripts/train_code_adapter_nme.py` move the hybrid adapter to a
**unit-tested code-diff verifier**:

- **Domain:** generated Python expressions `f(x, y) = (x op1 c1) op2 (y op3 c2)` with one
  marked buggy operator and two candidate operator patches. Each instance has 3 visible unit
  tests (used to build the 32-D code/test feature vector) and 8 hidden unit tests used only by
  the verifier. `verify_patch` compiles the patched Python expression and executes it on the
  hidden tests; test pass rate is measured by actual execution, and hidden tests are never used
  for backbone, adapter, or edit gating.
- **Domain shift:** 40 source repair tasks use operator pair `+`/`-` with constants 1..3; target
  dev/test tasks are shifted to `*`/`-` with constants 3..7 (`n_train=64`, `n_val=16`,
  `n_test=24`; 12 locked test tasks, seed `9000`). A 32-unit tanh feature backbone with a shared
  source-pretrained linear head is frozen (`~3.4 s` pretrain per seed).
- **Plastic adapter:** linear logit + rank-r tanh bottleneck trained with BCE; NME's 8-action
  menu (`tune`, `rank_up`, `rank_down`, `l2_up`, `l2_down`, `freeze_linear`, `sleep`, `stop`)
  managed by the **hindsight candidate pool** (try all edits on snapshots, keep the best
  positive validation-BCE reward, else stop). Three seeds vary backbone seed and source-task
  seed; target test tasks are fixed. Full benchmark **28.6 s (~0.5 min)** on one CPU thread.

| Policy (3-seed mean on 12 locked code-repair tasks) | Hidden-test pass | Val BCE | Val acc | Rank | Params | Steps | Cost | Return |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **NME-hindsight-code** | **.719 ±.024** | **.631** | .759 | .64 | 54.7 | 2.78 | **.025** | **2.20** |
| static linear fine-tune | .704 ±.030 | .680 | .733 | .00 | 33.0 | 8.0 | .08 | -4.88 |
| static rank-2 fine-tune | .713 ±.040 | .664 | .771 | 2.00 | 101.0 | 8.0 | .08 | -7.34 |
| zero-shot pretrained head | .671 ±.033 | 1.007 | .653 | .00 | 33.0 | 1.0 | .00 | .00 |
| pure retrieval bank (40 source adapters) | .677 ±.020 | .854 | .696 | .00 | 33.0 | 0.0 | .00 | .00 |

- **NME beats static fine-tuning on a real execution-verified code task:** +1.50 hidden-test
  pass points over static linear (val BCE -.049, return +7.08), +.58 points over static rank-2
  (val BCE -.033, return +9.54) with fewer params (54.7 vs 101), lower edit cost (.025 vs .08),
  and strong margins over zero-shot (+4.75 points) and retrieval (+4.17 points). Val BCE is
  .631 vs .680/.664, and val accuracy .759 vs .733/.771; the rank-2 baseline buys higher val
  accuracy (overfitting) but worse hidden-test pass and much worse return.
- **What NME used:** greedy action distribution was `stop` .370, **`rank_up` .218**,
  **`tune` .185**, **`l2_up` .112**, `l2_down` .058, **`freeze_linear` .057** (mean final rank
  .64); `sleep`/`rank_down` were unused. The adapter matches hard test outcomes while stopping
  after 2.78 actions on average.
- **Read:** the unit-tested code-diff domain closes the verifier gap: an NME-managed adapter on a
  frozen source-pretrained encoder beats static fine-tuning and retrieval across hidden-test
  pass, validation BCE, parameter count and cost-aware return.
- **Honest limits:** binary patch choice between two candidate operators on a fixed expression
  template; one shift regime (`+,-/1..3` → `*,-/3..7`); 3 seeds; only the hindsight candidate
  pool is evaluated here (no DQN distillation in the code domain yet); static baselines ignore
  edit cost and rank-2 starts with free rank; `sleep` is unused in this regime.

---

### 5.48 Interaction policy trained directly on NME learner trajectories: 57.8% held-out success

The existing ask/hint/retry/stop FQI policy (§5.23) was trained on fixed-MLP trajectories and
cross-evaluated on NME learners (§5.27: 56.2% success). `scripts/train_interactive_nme_policy.py`
now trains FQI **from scratch on transitions from the NME learner itself**:

- **Learners:** `NMEInteractiveLearner` with the saved `results/nme_controller.npz` editor,
  `LoopConfig(max_width=10, train_steps=30, lr=.04, allow_stop=True, allow_skip=False,
  sparse_birth=False)`, observed-label edit gate, base fit 210 steps (7 edits), update 80 steps
  (3 edits), `edit_budget_unit=30`. Base fit structure: training width mean 4.42 (2-7), held-out
  width mean 4.53 (2-8); 197/194 kept edits on train, 198/198 on held-out.
- **Controlled environment:** max 5 attempts, pass threshold .9, question budget 2, hint budget 2,
  hint examples 2, update steps 80 / lr .01, costs `.05` attempt / `.05` question / `.15` hint.
- **Data / FQI:** 64 training tasks (seed `700000`, 16/kind) and 64 locked held-out tasks
  (seed `940000`, 16/kind), disjoint. Behavior for trajectory collection is the **existing
  MLP-trained ask/hint/retry/stop policy applied to NME learners** (pure greedy, no extra
  randomness); the Q-network (`12 -> 32 -> 32 -> 4`) is then fit **from scratch** on the NME
  `(state, action, reward, next_state, mask)` transitions each round: 3 rounds × 400 env steps =
  1,200 transitions, FQI 40 iterations × 10 epochs, batch 64, lr `1e-3`, gamma 1.0. Held-out
  tasks are never used for fitting or selection; rounds 0/1/2 are all evaluated and the final
  round 2 is reported. Full run **64.3 s** on one CPU thread.
- **Note on behavior data:** earlier attempts using random or self-generated NME behavior were
  unstable (42.2% held-out; the learned policy over-used `retry`). Using the MLP policy only as
  the behavior data-collector on NME transitions gave full state-action coverage, after which FQI
  from scratch learned an ask/hint-oriented policy.

| Policy on locked NME held-out tasks (64, seed 940000) | Success | Mean reward | Test acc | Attempts | Questions | Hints | Cost |
|---|---:|---:|---:|---:|---:|---:|---:|
| **learned NME-trajectory FQI** | **57.8%** (37/64) | **.205** | .858 | 3.59 | 1.45 | 1.14 | .373 |
| MLP-trained FQI policy applied to NME learners | 56.2% (36/64) | .185 | .850 | 3.48 | 1.13 | 1.31 | .377 |
| fixed `ask_first` | 54.7% (35/64) | .147 | .856 | 3.78 | 1.56 | 1.22 | .400 |
| fixed `hint_first` | 54.7% (35/64) | .137 | .861 | 3.59 | 1.09 | 1.50 | .409 |
| fixed `stop` | 17.2% (11/64) | .172 | .747 | 1.00 | .00 | .00 | .000 |
| fixed `retry` | 17.2% (11/64) | .006 | .747 | 4.31 | .00 | .00 | .166 |

- **NME-trajectory training beats the transferred MLP policy:** **+1.56 success points**,
  **+.0195 mean reward**, **+.0085 test accuracy**, slightly lower cost (.373 vs .377), and it
  beats the best fixed heuristics (`ask_first`/`hint_first`) by **+3.13 success points** and
  **+.058 / +.067 reward**. Training-round held-out success was 59.4% → 56.2% → 57.8% (mean
  rewards .195 → .234 → .205); the reported final round is fixed in advance, not test-selected.
- **Per-kind NME-policy success:** linear 100%, band 56.2%, xor 37.5%, circle 37.5% (transferred
  MLP policy: 100% / 43.8% / 56.2% / 25%); the NME-trained policy trades XOR for stronger
  band/circle performance. For context, the MLP learner reference on its own MLP tasks with the
  same suite configuration is 65.6% success / .298 reward / .861 test accuracy; the learner gap
  remains, but the interaction policy itself now transfers and improves when trained on NME
  trajectories.
- **Multi-seed follow-up (§5.51):** the 3-seed mean is 53.6% / .199 / .842, so this single-seed
  result was optimistic; the claim below is this seed's locked result, not a robust expectation.
- **Honest limits:** one training seed and one locked held-out suite; behavior data comes from
  the existing MLP-trained policy (the learned Q-policy itself is fit from scratch on NME
  transitions); final round reported without post-hoc test selection; no multi-seed variance or
  cost-conditioned variant yet; XOR remains weak.

---

### 5.49 Multi-tenant privacy separation: scoped memory/snapshots, server-issued sessions, opt-in shared replay, encryption at rest, retention, export/deletion

The §6 privacy milestone is now implemented as a **local-first multi-tenant boundary** (`nme/privacy.py`,
`nme/live.py`, `scripts/privacy_threat_model.py`, `tests/test_privacy.py`). It replaces the former
single-tenant live layout without changing the §5.42 live benchmarks.

- **Required server-owned namespace:** `TenantScope(tenant_id, conversation_id)` validates safe
  identifiers (alphanumeric start, `._-` only, max 64 chars, no traversal) and every memory backend
  and `LiveEngine` now requires an explicit scope. All engine artifacts live inside
  `<out-dir>/tenants/<tenant_id>/<conversation_id>/` (`episodic_memory.*`, `controller_v*.npz`,
  `hindsight_v*.npz`, `active.json`, `audit.jsonl`). There is no unscoped read/write path.
- **Authenticated sessions, no trusted client owner ID:** `TenantAuth` stores opaque random session
  tokens only as SHA-256 hashes in a server-side SQLite table; `authenticate(token)` resolves the
  `TenantScope` server-side and checks expiry/revocation. `authorize(token, claimed_tenant_id=...,
  claimed_conversation_id=...)` raises `PermissionError` if a client-supplied owner ID differs from
  the session. Deletion helpers revoke sessions for that scope/tenant.
- **Row-level memory isolation (JSONL + SQLite):** every record carries `tenant_id`,
  `conversation_id`, `visibility` (default `private`) and `created_at`. SQLite uses scoped composite
  primary/foreign keys `(tenant_id, conversation_id, id/episode_id, t)` and filters every query,
  insert, export, delete, compaction and quarantine cleanup by scope. JSONL preserves foreign-scope
  lines when a file is rewritten/deleted and quarantines malformed, unscoped, or wrong-scope records.
  Legacy unscoped SQLite databases are rejected with an explicit migration error instead of being
  silently mixed.
- **Private vs shared training split:** private episodes remain available only to their own scope's
  per-conversation snapshots and retrieval. `share=True` (or `set_visibility(id, "shared")`) is the
  explicit opt-in; `replay_arrays(shared_only=True)` returns only shared episodes.
  `LiveConfig.shared_only_training=True` implements the global/shared policy: replay uses only
  synthetic fresh tasks plus explicitly shared episodes, never private memory (verified: a scope
  with only private episodes is skipped with `not enough replay transitions`, while adding one
  consented episode enables the update). Snapshots are never shared across scopes: a promotion in
  tenant A leaves tenant B's active version, parameters and files unchanged.
- **Encryption at rest (AES-256-GCM):** `FieldCipher` (`cryptography` dependency) encrypts with
  scope/field-bound associated data. JSONL lines use `enc:v1:` envelopes with AAD
  `jsonl:<tenant>/<conversation>`; SQLite encrypts `task_tag` and transition `s`/`s2` BLOBs with
  scope/episode/field AAD; snapshots are written as `NMEENC1` blobs with scope+filename AAD.
  `load_or_create_key(path)` creates 32-byte key files with `0600` permissions. A wrong key leaves
  JSONL ciphertext intact as opaque data (no silent deletion; SQLite raises `PermissionError`
  rather than quarantining all rows); plaintext records injected into an encrypted JSONL store are
  rejected as `unencrypted_record_rejected`; cross-scope ciphertext replay does not decrypt.
- **Retention, per-user export and deletion without resurrection:** `retention_seconds` prunes old
  episodes on load/prune/compact (JSONL + SQLite), `LiveEngine.export_data()` returns only the
  scope's decrypted episodes, snapshots, active metadata and audit log, and `delete_data()` removes
  memory rows, snapshots, active metadata and audit log and marks the engine unusable
  (`RuntimeError` on further serve/update). Reopening the scope yields a clean engine with zero
  episodes; compaction after deletion cannot bring deleted context back. `delete_conversation_data`
  and `delete_tenant_data` remove only validated scope directories. `audit.jsonl` records init,
  promotion, rollback and export events with owner scope and no private episode content.
- **Threat-model verification:** `scripts/privacy_threat_model.py` runs 8 isolated checks and writes
  `results/privacy_threat_model/summary.json`: **8/8 passed in under 0.5 s** on one CPU thread.

| Threat-model check | Result |
|---|---|
| Server-issued session auth, hash-only token storage, owner-ID mismatch/forgery/expiry/revocation rejected | PASS |
| JSONL cross-tenant isolation, scoped export/delete, no resurrection, foreign rows preserved | PASS |
| SQLite cross-tenant isolation, scoped compaction/delete, legacy unscoped DB rejected | PASS |
| Private episodes excluded from shared-only replay; explicit opt-in shared episode used | PASS |
| AES-GCM at rest for JSONL/SQLite/snapshots; wrong key handled safely; `0600` key file | PASS |
| Retention expiration on load/prune for JSONL, SQLite and engine load | PASS |
| Engine export/delete lifecycle, scoped audit, other tenant untouched, session revocation | PASS |
| Poisoned private memory rejected; other tenant retrieval/shared replay/snapshot leakage zero | PASS |

`tests/test_privacy.py` adds **12 unit tests** covering the same threat model, including shared
JSONL multi-scope writes and SQLite tamper/legacy cases; the full suite is **149 tests**.

**Honest limits:** this is a local embedded boundary (SQLite/JSONL + local session/key files), not a
production public server. SQLite metadata (episode counts, validation accuracy, return, timestamps)
and file lengths remain visible at rest even when payloads/tags are encrypted; key rotation and
KMS/HSM integration are not implemented; there is no TLS/rate-limiting/secure-enclave story; and
`TenantAuth` is a local session registry rather than an external identity provider. Before exposing
the loop to multiple untrusted public users, replace the local key file/auth store with server
IAM/KMS, add tenant-aware Redis/Postgres/object-storage backends, and perform an independent
security review.

---

### 5.50 Live candidate quality: freeze Q, hindsight-only updates, retain diverse episodes, 96-task probation — stress survivors appear

§5.42 left the live loop with no surviving stress snapshot: 2 promotions / 2 rollbacks, active v0
on all unseen_mix seeds, while the final gate still trailed frozen. A diagnostic across gate,
confirmation, rollback and six fresh 24-task suites (seed 0, updates 2 and 5) isolated three
causes:

1. **Memory dedup collapsed the stream:** `memory_dedup_mse=0.01` in the stress config removed
   **45/43/42 of 44-46 verified episodes** as near-duplicates, leaving 1-2 episodes / 6-13
   transitions. Candidate replay was nearly empty. With dedup off (`memory_dedup_mse=0.0`) and the
   existing capacity caps (16 episodes / 120 transitions), final memory retains **16 episodes /
   82-84 transitions per seed** and compaction evicts only by capacity.
2. **Online Q DQN updates hurt generalization; hindsight refits helped:** on the 8-9 suite
   diagnostic, 100 Q replay steps gave mean accuracy delta **-.0050 / -.0063** and return
   **-.078 / -.053** at updates 2/5 (fresh-suite accuracy **-.0069 / -.0075**), while freezing Q
   and warm-starting a 5-20-epoch hindsight fit gave mean accuracy **+.0014 to +.0017** and
   return **+.015 to +.080** (fresh suites **+.0022 to +.0030 / +.097 to +.118**, positive on
   6-7 of 8 suites). A follow-up 13-suite check gave hindsight-only-5 mean **+.0022 / +.0019**
   accuracy and **+.042 / +.036** return with 10/13 and 9/13 positive suites. The original 24-task
   rollback suite was the outlier (return **-.17 / -.18** on both updates).
3. **Probation noise:** four independent 24-task rollback blocks (seeds `8.71M-8.74M`) gave the
   same hindsight-only candidate mostly non-negative deltas; the original single 24-task block
   was an unlucky draw. `build_rollback_suite` now returns **96 tasks (4 blocks of 24)** with the
   same `.01` accuracy / `.05` return tolerances, cutting probation sampling noise while adding
   only seconds per promotion.

Changes (`scripts/live_loop.py`, `scripts/live_stress.py`, `nme/live.py`):

- `live_loop.py`: `build_rollback_suite(cfg, blocks=4)` = 96 probation tasks; default
  `--replay-grad-steps 0` (Q frozen, hindsight-only candidate; `--replay-grad-steps 100` restores
  the old Q-update recipe).
- `live_stress.py`: `hardened_config` now uses `replay_grad_steps=0`, `memory_dedup_mse=0.0`,
  `hindsight_epochs=20`; `--replay-grad-steps` is exposed; rollback suite uses the 96-task
  builder.
- `nme/live.py`: candidate construction extracted into `_build_candidate`; zero replay steps
  leave the active Q snapshot unchanged while hindsight still updates (covered by
  `test_live_engine_zero_grad_steps_freezes_q_and_updates_hindsight_only`). Candidate selection on
  a dev split was prototyped and dropped from this milestone because random Q seeds alone did not
  help.

**Main repeated-prototype stream (50 requests, 10 prototypes; `results/live_quality/`, 76 s;
SQLite parity `results/live_sqlite_quality/`, 76 s, identical):**

| Metric | Frozen blend | §5.42 Q-update (historical) | §5.50 hindsight-only (new default) |
|---|---:|---:|---:|
| Stream test accuracy | .9566 | .9569 | **.9570** |
| Stream val accuracy | .9544 | **.9550** | .9548 |
| Stream return / cost | 4.121 / .52 | 4.063 / .52 | 4.064 / .52 |
| Held-out gate val | .9067 | **.9084** | .9058 |
| Held-out gate return | 1.983 | **2.119** | 2.013 |
| Promotions / rollbacks / active | — | **1 / 0 / v1** | **1 / 0 / v1** |

- The new default still keeps one parametric survivor (update 5 promoted; 1 probation check,
  0 rollbacks) with stream test/val essentially tied with the §5.42 run and slightly above frozen,
  while held-out gate val/return (**`.9058 / 2.013`**) is slightly below §5.42 (`.9084 / 2.119`)
  but still above frozen return (`1.983`). SQLite reproduces JSONL exactly.
- **Stress (`results/live_stress_quality/`, 3 seeds, 184 s on 2 workers):**

| Condition | Frozen test / val / return | §5.42 live test / val / return | §5.50 live test / val / return | §5.42 prom/rollback/final gate | §5.50 prom/rollback/final gate |
|---|---:|---:|---:|---:|---:|
| unseen_mix | .9637 / .9640 / 4.323 | .9620 / .9635 / 4.175 | **.9636 / .9645 / 4.326** | 2 / 2 / .9041 / 1.998 | **3 / 0** / .9038 / 1.938 |
| hard_unseen | .6660 / .6879 / -1.582 | same | same | 0 / 0 / .9067 / 1.983 | 0 / 0 / .9067 / ~1.983 |

- **Surviving snapshots on unseen families:** unseen_mix now ends with **3 promotions, 0
  rollbacks**, active v1 on seed 1 (one promotion) and active v2 on seed 2 (two promotions), and
  active v0 on seed 0 (0 promotions); all 3 probation checks passed. Verified episodes rise to
  **137/144** (from 135), final memory is 48 episodes / 249 transitions across seeds, compaction
  evicts 89 episodes by capacity (0 duplicates), and poisoning still rejects 21/21 per condition.
- **Stream metrics now match frozen:** overall delta live-frozen is test **-.0001**, val **+.0005**,
  return **+.0025**, cost +.001; per-seed live stream test/val/return is .9646/.9614/4.089 vs
  frozen .9636/.9590/4.019 (seed 0, active v0 with retention), .9602/.9609/4.345 vs
  .9613/.9618/4.307 (seed 1, v1) and .9661/.9711/4.542 vs .9664/.9711/4.643 (seed 2, v2).
- **Hard unseen still stalls:** only 1/72 episodes verifies and nothing is promoted; active stays
  v0 (final gate unchanged `.9067 / ~1.983`, the tiny return difference from one retained
  episode's retrieval).
- **Honest read:** candidates are now selected/checked by the same strict gate + confirmation +
  combined + serving checks, and the survivors pass probation on a larger 96-task suite. Stream
  quality now matches frozen (improving from §5.42's -.0017 test / -.148 return deficit), but the
  aggregate final live gate (`.9038 / 1.938`) is slightly below frozen (`.9067 / 1.983`) and
  §5.42 (`.9041 / 1.998`), because serving uses retained memory retrieval and promoted snapshots
  are gate-non-inferior rather than clearly better; seed 2's two promotions also do not translate
  into higher final gate return. Hard unseen verification is still the main barrier. Next:
  multi-seed nested recipe validation, candidate selection among hindsight fits, retrieval-bias
  recalibration for larger memory, and stronger verification/curriculum for spiral/rings/checker.

---

### 5.51 Multi-seed check of NME-trajectory interaction policy: single-seed 57.8% was optimistic; mean 53.6% / reward .199 / test .842

§5.48 reported one training seed (`700000`) at 57.8% success / reward .205 / test accuracy .858.
Re-running the exact script with two additional training seeds (`701000`, `702000`; same locked
64-task evaluation seed `940000`, 70.9 s and 72.2 s) shows large policy variance:

| NME-trajectory FQI training seed | Success | Mean reward | Test acc | Questions | Hints | Cost |
|---|---:|---:|---:|---:|---:|---:|
| 700000 (§5.48) | **57.8%** (37/64) | .205 | **.858** | 1.45 | 1.14 | .373 |
| 701000 | 48.4% (31/64) | **.217** | .816 | 0.55 | 0.73 | .267 |
| 702000 | 54.7% (35/64) | .176 | .851 | 1.09 | 1.27 | .371 |
| **Mean ± std (3 seeds)** | **53.6% ± 4.8** | **.199 ± .021** | **.842 ± .023** | 1.03 | 1.05 | .337 |
| Transferred MLP-trained policy on NME learners | 56.2% | .185 | .850 | 1.13 | 1.31 | .377 |
| Fixed `ask_first` / `hint_first` | 54.7% | .147 / .137 | .856 / .861 | 1.56 / 1.09 | 1.22 / 1.50 | .400 / .409 |

- **What varied:** seed 701000 learned a low-engagement policy (only .55 questions / .73 hints
  per task) that stops/retries more, earning the highest mean reward `.217` but dropping to 48.4%
  success / .816 test accuracy; seed 700000 learned the high-engagement policy (1.45 questions /
  1.14 hints) and got 57.8% / .858. Seed 702000 sits between them. So the single-seed win over
  the transferred MLP policy did **not** replicate on average: 3-seed mean success is 2.6 points
  lower (53.6% vs 56.2%) and test accuracy .8 points lower (.842 vs .850), while mean reward is
  higher (.199 vs .185) and cost lower (.337 vs .377). Mean reward exceeds the fixed ask-first /
  hint-first heuristics by ~.05-.06.
- **Honest read:** NME-trajectory FQI is viable and reward-efficient, but the interaction policy
  has high seed variance; §5.48's single-seed comparison overclaimed the success/test gain.
  Aggregate evidence lives in `results/interactive_nme_policy_multiseed/summary.json`; per-seed
  artifacts are in `results/interactive_nme_policy_trained/`,
  `results/interactive_nme_policy_trained_seed701000/`, and
  `results/interactive_nme_policy_trained_seed702000/`.
- **Next:** reduce interaction-policy variance with a cost-conditioned or low-engagement-tolerant
  objective, more training trajectories, seed-ensemble/model selection on a dev suite (never the
  locked 64-task suite), and held-out transfer with non-leaking verifier feedback.

---

### 5.52 Q-average ensemble of the three NME-trajectory interaction policies: 56.2% success / test .860 / reward .183

`scripts/eval_interactive_nme_ensemble.py` evaluates an ensemble of the three §5.51 policies
(`700000`, `701000`, `702000`) on the same locked 64-task held-out suite (`seed=940000`,
6.0 s incl. base-learner fit) without touching the locked suite for selection:

| Policy | Success | Mean reward | Test acc | Questions | Hints | Cost |
|---|---:|---:|---:|---:|---:|---:|
| **Q-average ensemble** (mean Q-values, argmax) | **56.2%** (36/64) | .183 | **.860** | 1.09 | 1.34 | .380 |
| Majority-vote ensemble | 45.3% (29/64) | .118 | .824 | 1.34 | 1.00 | .335 |
| Single-seed mean (§5.51) | 53.6% ± 4.8 | .199 ± .021 | .842 ± .023 | 1.03 | 1.05 | .337 |
| Transferred MLP-trained policy on NME learners | 56.2% | .185 | .850 | 1.13 | 1.31 | .377 |

- **Q-averaging stabilizes the success/test trade-off:** it recovers the single-seed best
  success rate (56.2%, equal to the transferred MLP policy), reaches the highest test accuracy
  so far (**`.860`**, +.010 over the MLP policy and +.018 over the 3-seed mean), and beats fixed
  ask-first/hint-first (54.7% / `.856` / `.861` test) on success. Mean reward `.183` is slightly
  below the single-seed mean `.199` and the MLP policy `.185` — the ensemble behaves like the
  moderate-engagement policy (1.09 questions / 1.34 hints), not the cost-saving seed 701000.
- **Majority voting fails:** discrete action voting (45.3%) discards Q-value confidence and is
  clearly worse than averaging Q-values; keep Q-average.
- **Honest read:** this is a single locked-suite evaluation of a 3-model average on policies
  trained on different task seeds; it is not a new training run and no dev-time ensemble
  selection was tuned. It mitigates — but does not eliminate — the interaction-policy variance
  from §5.51. Next: ensemble weights / dev selection, cost-conditioned Q targets, and more
  training data.

---

### 5.53 Proximity-gated retrieval prior: closes the stale-memory final-gate gap and adds a survivor on all stress seeds

§5.50's larger retained memory improved stream adaptation but slightly hurt the unseen gate suite
because `LiveServingPolicy` applied the top-k retrieval prior at **full strength regardless of
distance** (`w = exp(-dist/temp)` is normalized by the selected neighbors' total weight, so even a
far-away neighbor set produces a full-magnitude prior). Offline diagnostics on the saved §5.50
memory confirmed this: nearest-neighbor normalized distance `d_min` has median `0.18` on gate
tasks (90th percentile `16.2`) vs `0.056` on repeated stream prototypes, yet both got a full
prior. Multiplying the prior by the nearest-neighbor kernel weight `exp(-d_min / temp)` — a
standard distance-attenuated kernel estimate — keeps the full bias on familiar repeated requests
(`d_min ≈ 0`) and fades it on unfamiliar states.

**Change:** `LiveConfig.retrieve_distance_gate = True` (default); `retrieval_q_from_arrays` /
both memory backends accept `distance_gate`; `LiveServingPolicy` passes the config flag:
`q_prior = exp(-d_min / temp) * weighted_action_reward`. Both scripts expose
`--no-retrieve-distance-gate` to restore the old full-strength prior; §5.50 results remain
historical pre-gate artifacts reproducible with that flag.

**Main repeated-prototype stream (`results/live_calibrated/`, 68 s; SQLite parity
`results/live_sqlite_calibrated/`, 61 s, identical):**

| Metric | Frozen blend | §5.50 full prior | §5.53 proximity gate |
|---|---:|---:|---:|
| Stream test accuracy | **.9566** | **.9570** | .9557 |
| Stream val accuracy | .9544 | .9548 | .9544 |
| Stream return / cost | 4.121 / .52 | 4.064 / .52 | 4.048 / .50 |
| Held-out gate val | .9067 | .9058 | **.9076** |
| Held-out gate return | 1.983 | 2.013 | **2.067** |
| Promotions / rollbacks / active | — | 1 / 0 / v1 | **1 / 0 / v1** |

- The held-out gate now beats frozen on **both** accuracy (`.9076` vs `.9067`) and return
  (`2.067` vs `1.983`), improving over §5.50 (`.9058 / 2.013`); stream test/return are slightly
  below frozen (`.9557` vs `.9566`, return `4.048` vs `4.121`, cost `.50` vs `.52`) and below the
  full-prior §5.50 stream (`.9570 / 4.064`), a deliberate trade for safer unseen-state retrieval.
  SQLite reproduces JSONL exactly.

**Stress (`results/live_stress_calibrated/`, 3 seeds, 167 s on 2 workers):**

| Condition | Frozen test / val / return | §5.50 live test / val / return | §5.53 live test / val / return | §5.50 prom/rollback/final gate | §5.53 prom/rollback/final gate |
|---|---:|---:|---:|---:|---:|
| unseen_mix | .9637 / .9640 / 4.323 | .9636 / .9645 / 4.326 | .9635 / .9643 / 4.313 | 3 / 0 / .9038 / 1.938 | **4 / 0** / **.9073 / 1.990** |
| hard_unseen | .6660 / .6879 / -1.582 | same | same | 0 / 0 / .9067 / 1.983 | 0 / 0 / .9067 / 1.983 |

- **All three unseen_mix seeds now end with a surviving snapshot:** seed 0 active v1 (new
  promotion), seed 1 active v1, seed 2 active v2 — **4 promotions, 0 rollbacks**, all 4 probation
  checks passed, preserving 48 episodes / 245 transitions across seeds and rejecting 21/21 poison
  records per condition.
- **Aggregate final gate now beats frozen:** live `.9073 / 1.990` vs frozen `.9067 / 1.983`
  (and §5.50 `.9038 / 1.938`); per seed gate is `.9054/1.955` (v1), `.9102/2.055` (v1), and
  `.9062/1.960` (v2) vs frozen `.9067/1.983`. Stream metrics remain essentially tied with frozen
  (test `-.0002`, val `+.0004`, return `-.010`; per-seed test .9641/.9602/.9661 vs
  .9636/.9613/.9664).
- **Honest limits:** hard_unseen is still unchanged (`1/72` verified, 0 promotions, final gate
  equal to frozen); the proximity gate trades a small amount of repeated-stream test/return for
  unseen-state safety; one config threshold (`temp=0.5` kernel weight, default `beta=0.2`) was
  chosen from an offline diagnostic on the saved §5.50 memory, not a multi-seed locked sweep.

---

### 5.54 Curriculum verification for hard unseen families: 16/72 (dev) and 22/72 (validation) verified, 5 promotions / 0 rollbacks across 6 seeds

`hard_unseen` (spiral/rings/checker) was the last live-loop gap: episodes hit the default 8-edit
horizon with 0 verified in 24 prototypes, and only 1/72 requests verified across seeds 0-2. A
capacity diagnostic showed spiral tasks can reach `.9` validation with a larger inner budget and
random restarts (4-6/9 prototypes at horizon 16 / width 16 / 60 train steps), while rings and
checker are bounded by the 64-sample training split itself (a width-64/800-step PyTorch MLP
reached only ~.64 rings and ~.78 checker validation on the same tasks, so raising the verification
threshold alone cannot admit them).

**Changes:**

- **Verification-driven curriculum escalation** in `nme/live.py`: `LiveConfig` adds
  `curriculum_retry_attempts`, `curriculum_retry_min_val_acc` (default `.5`),
  `curriculum_retry_horizon=16` (lowered to `5` with richer features in §5.55),
  `curriculum_retry_max_width=16`, `curriculum_retry_train_steps=60`,
  `curriculum_retry_lr=.04`. When the initial serving episode
  fails `verify_val_acc` but is at least `min_val_acc`, `LiveEngine.serve_request` retries with the
  wider/longer `LoopConfig` (deterministic per-request seeds), keeps the best validation result,
  logs `initial_val_acc` / `curriculum_attempts`, and stores only verified episodes.
- **Immediate consolidation on curriculum-verified experience** in `scripts/live_stress.py`:
  a verified episode with `curriculum_attempts > 0` triggers a background update in addition to
  the periodic schedule (with `--update-every 4` for hard streams, 6 periodic + verification-
  triggered updates).
- **Candidate selection** (`LiveConfig.candidate_count`, `LiveEngine(selection_suite=...)`):
  trains `N` hindsight candidates from different task/fit seeds (Q stays frozen with
  `replay_grad_steps=0`), evaluates each on an independent 24-task selection suite
  (`build_selection_suite`, seeds `8.8M/6.8M`, base+moons+spiral), and advances the best
  `val_acc + 0.05 * return` candidate to the usual gate/confirmation/serving/probation checks.
  `candidate_count > 1` requires a selection suite; the candidate pool is recorded in each update.
  Both scripts expose `--curriculum-attempts`, `--curriculum-min-val-acc`, and `--candidate-count`;
  `live_stress.py` also takes `--conditions`. Defaults stay `--curriculum-attempts 0` /
  `--candidate-count 1` so §5.50/§5.53 reproduction is unchanged.

**Results — `hard_unseen`, development seeds 0-2 (`results/live_stress_hard_curriculum/summary.json`,
263 s on 2 workers; flags `--curriculum-attempts 3 --update-every 4 --candidate-count 5`):**

| Metric | Frozen / §5.53 baseline | §5.54 curriculum + selection |
|---|---:|---:|
| Verified episodes | 1 / 72 | **16 / 72** (5 / 4 / 7 per seed) |
| Final memory | 1 episode / 8 transitions | **16 episodes / 175 transitions** |
| Promotions / rollbacks / active | 0 / 0 / v0 | **2 / 0** / v1 on seeds 0 & 2, v0 seed 1 |
| Stream test accuracy | .6660 | **.7533** (+.0873) |
| Stream val accuracy | .6879 | **.7820** (+.0940) |
| Stream return / cost | -1.582 / 1.071 | -2.597 / 1.684 |
| Final gate live val / return | .9067 / 1.983 | .9048 / 1.992 |

- Promoted updates 2 (seed 0 gate `+.0017 / +.034`; seed 2 gate `+.0004 / +.072`) passed gate,
  confirmation, combined, serving and the 96-task probation check (0 rollbacks);
  `curriculum_triggered_updates` = 14, 2 promotions, 0 rollbacks.
- **New-seed validation (seeds 3-5, not used to choose the flags;
  `results/live_stress_hard_curriculum/validation_seeds3_5.json`, 272 s):** verified rises
  **8/72 → 22/72** (4/9/9; baseline `baseline_seeds3_5.json` 55 s), memory 8 → 22 episodes / 198
  transitions, **3 promotions / 0 rollbacks** (active v1 on all 3 seeds), stream test `.7634` vs
  frozen `.6793` (+.0841) / val `.8043` vs `.7176` (+.0867) / return `-2.466` vs `-1.160`, and
  final gate live `.9064 / 2.018` vs frozen `.9067 / 1.983` (baseline `.9047 / 1.973`).
  Across all 6 seeds: **38/72 verified vs 9/72 baseline, 5 promotions / 0 rollbacks**.
- **Ablations:** attempts=2, c1: 12/72 verified, 0 promotions, final gate `.9057/1.988` (76 s);
  attempts=3, c1: 16/72 verified, 0 promotions; attempts=3, update_every=4, c1: 15/72 verified,
  3 promotions / 0 rollbacks, final gate `.9042/1.981` (144 s); c5 + u4: 2 promotions / 0 rollbacks
  and `.9048/1.992` (263 s). The 3 promotions in the u4 c1 run and 2 in c5 show promotions are
  not tied to one candidate-count setting, while candidate selection improves gate return.
- **Honest limits:** all verified hard episodes are spiral tasks — rings and checker still verify
  **0** times because 64 training samples cannot identify four radial bands/checker parity at
  `.9` validation even with much wider networks. Escalation increases compute cost and worsens
  hard-stream shaped return (`-2.60` vs `-1.58` dev; `-2.47` vs `-1.16` validation) while raising
  test/val accuracy by ~8-9 points. Promotion/gate outcomes are non-inferiority wins, not uniform
  per-seed gains (seed 0 final gate is `.9019/1.925` with active v1 vs frozen `.9067/1.983`).
  Flags were chosen on dev seeds 0-2 and confirmed on seeds 3-5, but rings/checker and the
  cost/return trade-off remain open. Next: verification-aware cost budgeting (skip escalation on
  non-improving families), curriculum for checker/rings with richer features or more training
  samples, and multi-seed nested recipe selection.

---

### 5.55 Generic radial-polynomial features + budgeted escalation: rings verify, hard-stream return turns positive (+3.12), 45/72 and 43/72 verified across dev/validation seeds

§5.54 lifted spiral verification but rings/checker still verified 0 times and the horizon-16
escalation cost drove hard-stream shaped return down. Two fixes close that gap:

**1. Generic richer input basis (`nme/task_features.py`).** An escalated retry can transform the
task inputs with a label-free basis fit on the training bounding-box center `c`:
`[x-cx, y-cy, r², r⁴, r]` (`mode="radial_poly"`; also `identity`, `radial_center`). NME's
`GrowingMLP` now receives `input_dim = task.X_train.shape[1]` in `run_episode` so expanded tasks
work unchanged; controller state features stay 18-D and task-agnostic. This is not task- or
kind-specific: the same deterministic map is applied only to failed serving episodes selected for
curriculum retry, and validation/test inputs use the training center unchanged.

`LiveConfig.curriculum_feature_mode="radial_poly"` (also `identity`, `radial_center`) selects
the retained feature basis; both live scripts expose `--curriculum-feature-mode`. The default
escalation horizon is lowered from 16 to 5.

**2. Verification-aware cost budgeting.** Offline horizon sweep on the 24 hard-unseen prototypes
with `radial_poly`:

| Escalation horizon / width / train steps | Verified (spiral / rings / checker) | Mean return | Mean cost |
|---|---:|---:|---:|
| h3 / w16 / s60 | 11/24 (9 / 2 / 0) | +2.79 | .61 |
| h4 / w16 / s60 | 13/24 (9 / 4 / 0) | +2.94 | .75 |
| **h5 / w16 / s60** | **14/24 (8 / 6 / 0)** | **+2.88** | **.84** |
| h6 / w16 / s60 | 14/24 (8 / 6 / 0) | +2.65 | .93 |
| h16 / w16 / s60 (old default) | 14/24 (8 / 6 / 0) | +1.31 | 1.43 |

The old 16-step budget mostly paid for unsolved checker episodes (`checker` return `-5.66` at
h16 vs `-0.96` at h5) without adding verifications, so the default escalation horizon is now
**h5**. In `live_stress.py`, curriculum-verified episodes still trigger immediate consolidation,
but at most once per `update_every // 2` requests (preventing a verification burst from running a
background update after every request).

**Results — `hard_unseen`, development seeds 0–2** (`results/live_stress_hard_features/summary.json`,
165 s on 2 workers; `--curriculum-attempts 1 --curriculum-feature-mode radial_poly
--candidate-count 5 --update-every 8`):

| Metric | Frozen / baseline | §5.55 radial-poly h5 |
|---|---:|---:|
| Verified episodes | 1 / 72 | **45 / 72** (16 / 14 / 15) |
| Final memory | 1 ep / 8 tr | **45 ep / 219 tr** |
| Promotions / rollbacks / active | 0 / 0 / v0 | **4 / 0** (v2, v1, v1 on seeds 0, 1, 2) |
| Stream test accuracy | .6660 | **.8792** (+.2132) |
| Stream val accuracy | .6879 | **.8877** (+.1998) |
| Stream return / cost | -1.582 / 1.071 | **+3.122 / .838** (+4.704 / −.233) |
| Final gate live val / return | .9067 / 1.983 | **.9084 / 2.074** |

**Held-out seed validation 3–5** (`validation_seeds3_5.json`, 152 s; same flags; baseline
`baseline_seeds3_5.json` from §5.54):

| Metric | Baseline seeds 3–5 | §5.55 radial-poly h5 |
|---|---:|---:|
| Verified episodes | 8 / 72 | **43 / 72** (15 / 14 / 14) |
| Final memory | 8 ep / 64 tr | **43 ep / 229 tr** |
| Promotions / rollbacks / active | 0 / 0 / v0 | **3 / 1** (v1 on seeds 3, 4; seed 5 rolled back to v0) |
| Stream test / val | .6803 / .7183 | **.8615 / .8763** |
| Stream return / cost | -1.176 / 1.061 | **+2.814 / .835** |
| Final gate live val / return | .9047 / 1.973 | **.9076 / 2.001** |

- Across all 6 seeds: **88/144 verified (61.1%) vs 9/144 baseline (6.25%)**, **7 promotions /
  1 rollback**, with 5/6 seeds ending on active v1/v2. Hard-stream return is now strongly positive
  (`+3.12` dev / `+2.81` validation) and cost is **lower** than frozen (`−.233 / −.225`),
  reversing both §5.54 regressions; final gate beats frozen on both accuracy and return for both
  dev and validation aggregates.
- **What verifies:** spiral and rings are now routinely verified (`radial_poly` offline: 8/9
  spiral, 6/9 rings at h5). Checker still did not verify in the offline h5 diagnostic (0/6) and
  remains the hard residual; two checker restarts at h16/radial_center reach 1-2/6 but cost much
  more, so they are left for a future feature/curriculum step.
- **Honest limits:** per-seed gate varies (seed 1 `.9045/1.915`, seed 2 `.9058/1.863` below
  frozen `.9067/1.983`; seed 0 `.9149/2.443` lifts the aggregate), and seed 5's v1 was rolled
  back by the 96-task probation. Hyperparameters (`radial_poly`, h5, one retry, 5 candidates,
  trigger budget) were chosen on dev seeds 0–2 and confirmed on seeds 3–5; checker needs a
  different basis (e.g., periodic features) or more training samples.

---

### 5.56 Fourier fallback basis for checker: first stream verifications on dev seeds (48/72 total, 5 checker) but validation checker still 0; hold radial_poly as default

§5.55 left checker at 0 verified with the radial-polynomial basis. A dense task-agnostic Fourier
bank (8 directions × 11 frequencies `2.0–8.0` rad/unit, sin/cos = 176 features; top 16 selected by
absolute correlation with centered **training** labels, then the same fixed transform applied to
validation/test) was added as `mode="fourier"` in `nme/task_features.py`. Feature-mode specs can
now be a sequence (`--curriculum-feature-mode radial_poly,fourier`): attempt 1 uses radial_poly,
attempt 2 falls back to Fourier for episodes still below the verify threshold.

Offline hard-prototype diagnostic (24 prototypes; h5 / w16 / s60): radial_poly alone verified
14/24 (spiral 8/9, rings 6/9, checker 0/6, return `+2.88`); radial_poly→fourier verified
16/24 (spiral 9/9, rings 6/9, **checker 1/6**, return `+2.61`); radial_poly→fourier with
train_steps=100/lr=.05 verified 17/24 with **checker 2/6** but return fell to `+1.82`; pure
fourier verified 2/6 checker but only 6/24 overall. The Fourier fallback therefore enables
checker verification but partially trades off cost/return.

**Dev seeds 0–2 with Fourier fallback** (`results/live_stress_hard_checker/summary.json`, 169 s;
`--curriculum-attempts 2 --curriculum-feature-mode radial_poly,fourier --candidate-count 5`):

| Metric | Frozen | §5.55 radial_poly | §5.56 radial_poly→fourier |
|---|---:|---:|---:|
| Verified episodes | — | 45/72 (checker 0) | **48/72 (spiral 27, rings 16, checker 5)** |
| Promotions / rollbacks / active | — | 4 / 0 / v2,v1,v1 | 2 / 0 / v0,v1,v1 |
| Stream test / val | .6660 / .6879 | .8792 / .8877 | **.8962 / .9023** |
| Stream return / cost | -1.582 / 1.071 | **+3.122 / .838** | +2.612 / .919 |
| Final gate val / return | .9067 / 1.983 | **.9084 / 2.074** | .9057 / 1.906 |

- Checker verifies in the live stream for the first time: **5/72 checker requests** (4 on seed 0,
  1 on seed 2), pushing total verified to 48/72 and stream test/val up by another ~1.7/1.5 points.
- **Validation seeds 3–5** (`validation_seeds3_5.json`, 155 s, same flags): verified **44/72**
  (spiral 27, rings 17, **checker 0**), 3 promotions / 1 rollback (same seed-5 rollback),
  stream test/val `.8768 / .8903` vs frozen `.6793 / .7176` and §5.55 `.8615 / .8763`, return
  `+2.396` (vs §5.55 `+2.814`), cost `1.007` (vs `.835`), final gate `.9071 / 2.002` vs frozen
  `.9067 / 1.983`.
- **Read:** the Fourier fallback is a real checker-coverage step on dev seeds (5/72 checker) and
  raises verified/test/val slightly on validation seeds, but checker does **not** generalize to
  validation seeds (0/72), and the extra attempt adds cost while lowering stream return and dev
  gate/promotion count. `radial_poly` therefore remains the default (`LiveConfig` and scripts);
  `radial_poly,fourier` is opt-in for checker coverage. Across all 6 seeds this recipe verifies
  **92/144** (48 dev + 44 validation) vs 9/144 baseline, with **5 promotions / 1 rollback**
  (dev 2/0 + validation 3/1). Next: a learned/estimated grid
  (period & orientation from training labels) or semi-supervised/more training samples for
  checker, and cost budgeting that retries Fourier only on checker-like trajectories.

---

### 5.57 Generic grid/periodicity feature basis + cost-budgeted fallback: checker generalizes (25/36 requests), 111/144 hard requests verified

§5.56's Fourier fallback verified checker on dev seeds only (0 on validation) and degraded
return/cost. Two changes fix that:

1. **Grid/periodicity feature basis (`grid` mode in `nme/task_features.py`):** fit a separable
   square-wave grid model to the **training split only** — search orientation `theta`, cell
   period `c`, and phases `(a, b)` by coarse grid search (24 angles x 25 cells in `.75-1.65` x
   12 phases) followed by coordinate refinement maximizing training-label agreement. Expand
   inputs to 5 features: centered `(x', y')`, rotated `(u, v)`, and the grid gate
   `sin(pi*(u-a)/c) * sin(pi*(v-b)/c)`. The fitted grid model alone reaches `.939` mean / `.979`
   max validation on the checker prototypes (5/6 at `>=.9`), and the closed-form 5-D features let
   NME's MLP grow/stop learner solve them cheaply. No task kind/parameters, validation labels, or
   test labels are used — only training-split `X_train, y_train`.
2. **Cost-budgeted fallback margin (`LiveConfig.curriculum_fallback_margin=.05`):** a later
   feature-basis attempt (e.g., `grid`) runs only when the previous attempt is stalled well below
   verification (`val_acc < verify_val_acc - margin`), not when it is merely near the threshold.
   Checker-like trajectories (radial_poly val `.52-.82`, no tune actions) trigger the fallback;
   near-threshold unresolved rings/spirals (`.854-.875`) do not pay for it. Feature mode specs
   accept sequences (`--curriculum-feature-mode radial_poly,grid`), and both live scripts expose
   `--curriculum-fallback-margin`.

Offline hard-prototype diagnostic with `radial_poly->grid` at h5/w16/s60: **20/24 verified**
(spiral 8/9, rings 6/9, **checker 6/6**), test `.9339`, return `+3.88`, cost `.68` — better than
radial_poly alone (14/24, `+2.88` / `.84`) and Fourier fallback (16/24, `+2.61` / `.99`).

**Dev seeds 0–2** (`results/live_stress_hard_grid/summary.json`, 160 s;
`--curriculum-attempts 2 --curriculum-feature-mode radial_poly,grid --candidate-count 5`):

| Metric | Frozen | §5.55 radial_poly | §5.56 Fourier | §5.57 grid fallback |
|---|---:|---:|---:|---:|
| Verified episodes | — | 45/72 (checker 0) | 48/72 (checker 5) | **58/72 (checker 14)** |
| By kind (spiral / rings / checker) | — | — | — | **27 / 17 / 14** |
| Promotions / rollbacks | — | 4 / 0 | 2 / 0 | 2 / 0 |
| Stream test / val | .6660 / .6879 | .8792 / .8877 | .8962 / .9023 | **.9127 / .9170** |
| Stream return / cost | -1.582 / 1.071 | +3.122 / .838 | +2.612 / .919 | **+3.336 / .743** |
| Final gate val / return | .9067 / 1.983 | **.9084 / 2.074** | .9057 / 1.906 | .9041 / 1.979 |

**Fresh validation seeds 3–5** (`validation_seeds3_5.json`, 167 s, same flags):

| Metric | Frozen | §5.55 radial_poly | §5.57 grid fallback |
|---|---:|---:|---:|
| Verified episodes | — | 43/72 (checker 0) | **53/72 (checker 11)** |
| By kind (spiral / rings / checker) | — | — | **26 / 16 / 11** |
| Promotions / rollbacks / final active | — | 3 / 1 / v1,v1,v0 | 4 / 2 / v1,v2,v0 |
| Stream test / val | .6793 / .7176 | .8615 / .8763 | **.9036 / .9174** |
| Stream return / cost | -1.160 / 1.060 | +2.814 / .835 | **+3.212 / .749** |
| Final gate val / return | .9067 / 1.983 | .9076 / 2.001 | .9058 / **2.000** |

- **Checker generalizes:** across all 6 seeds checker verifies **25/36 (69.4%)** vs 0 baseline,
  with spiral **53/54 (98.1%)** and rings **33/54 (61.1%)**; total verified is **111/144
  (77.1%)** vs 9/144 baseline. Stream test rises to `.913/.904` and val to `.917/.917`, return
  is strongly positive (`+3.34 / +3.21` vs frozen `-1.58 / -1.16`) at lower cost
  (`.74 / .75` vs `1.07 / 1.06`).
- **Honest limits:** the grid basis is a supervised feature model fit on training labels (with no
  validation/test/kind/parameter access); its checker success is real on fresh seeds, but it
  relies on the grid inductive bias, not a generic label-free representation. Final gate
  accuracy is slightly below frozen on both dev (`.9041` vs `.9067`) and validation (`.9058` vs
  `.9067`), though return is higher/equal; validation had 2 probation rollbacks (seed 4 second
  promotion, seed 5 first promotion), so candidate stability still needs work. Hyperparameters
  (`radial_poly,grid`, margin `.05`, h5, one fallback, 5 candidates) were chosen on dev seeds
  0–2 and verified on seeds 3–5.

---

### 5.58 Multi-seed cost/budget-conditioned NME-trajectory FQI with dev-suite selection: mixed locked result (selected .208 reward vs .113 unconditioned; cost-MLP baseline .229)

§5.51/§5.52 showed unconditioned NME-trajectory FQI is reward-efficient but variance-prone.
`scripts/train_interactive_nme_cost_policy.py` extends it to the 18-D cost/budget-conditioned
environment (12-D interaction features + 6 cost/budget context features) across four regimes from
`nme.interactive_general.default_cost_regimes`: `default`, `cheap_hints`, `expensive_hints`, and
`tight_budget`.

**Protocol:**

- **Multi-seed training:** 3 training seeds (`700000`, `701000`, `702000`), each on its own
  disjoint 64-task suite (3 rounds x 400 env steps = 1,200 NME trajectories, FQI from scratch on
  18-D transitions, behavior data collected by the existing 12-D MLP policy via its first 12
  state features).
- **Dev selection (never used for FQI):** seed `930000`, 64 tasks, balanced mixed-cost stream
  (task `i` under `regimes[i % 4]`, 16 pairs/regime). Selection key is lexicographic:
  `mean_reward` -> `success_rate` -> `mean_test_accuracy` -> lower `mean_cost`.
- **Locked evaluation (never used for selection):** seed `940000`, 64 tasks, same balanced
  mixed-cost pairing; compared against fixed heuristics, unconditioned NME FQI (12-D), and the
  cost-conditioned FQI policy trained on fixed-MLP trajectories (18-D).
- Full run **135.4 s** on one CPU thread (including dev/locked NME base-learner fits and all
  locked policy evaluations).

**Dev results and selection:**

| Training seed | Dev success | Dev reward | Dev test acc | Dev cost |
|---|---:|---:|---:|---:|
| 700000 | 46.9% | .202 | .796 | .267 |
| **701000 (selected)** | **50.0%** | **.308** | .785 | .192 |
| 702000 | 45.3% | .203 | .792 | .250 |
| Q-average ensemble (dev reference) | 46.9% | .248 | .785 | .221 |

**Locked 64-task mixed-cost evaluation (`results/interactive_nme_cost_policy_trained/summary.json`):**

| Policy | Success | Mean reward | Test acc | Attempts | Questions | Hints | Cost |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Selected NME cost-FQI (seed 701000)** | 42.2% | .208 | .811 | 2.56 | 0.48 | 0.83 | .214 |
| NME cost-FQI seed 700000 | 43.8% | .125 | .832 | 3.02 | 1.14 | 0.88 | .313 |
| NME cost-FQI seed 702000 | **48.4%** | **.252** | .823 | 2.50 | 0.61 | 0.89 | .232 |
| Q-average ensemble (3 seeds) | 37.5% | .120 | .804 | 2.91 | 1.20 | 0.69 | .255 |
| Unconditioned NME FQI (12-D) | **50.0%** | .113 | **.838** | 3.27 | 1.27 | 1.00 | .387 |
| Cost-MLP FQI trained on MLP trajectories, on NME | 46.9% | .229 | .813 | 2.64 | 0.66 | 0.88 | .240 |
| Fixed `ask_first` / `hint_first` | 50.0% | .083 / .077 | .843 / .849 | 3.44 / 3.28 | 1.36 / 0.97 | 1.08 / 1.31 | .417 / .423 |
| Fixed `stop` | 17.2% | .172 | .748 | 1.00 | 0.00 | 0.00 | .000 |

- **Cost conditioning is real and pays in reward over heuristics/unconditioned NME:** the
  selected policy reaches `.208` reward vs `.172` best fixed heuristic (reward-selected fixed
  `stop`) and `.113` for unconditioned NME FQI (`+.095` reward, `−.173` cost), at `42.2%` success
  (`+25.0` pts over fixed stop, but `−7.8` pts and `−2.8` test pts vs unconditioned NME). It
  actively conditions on cost context: hints `1.38` in `default`/`cheap_hints` collapse to
  `0.12` in `expensive_hints`, and per-regime locked rewards are `.428` (`cheap_hints`), `.294`
  (`expensive_hints`), `.116` (`default`), `−.005` (`tight_budget`).
- **Dev selection did not pick the locked-best seed:** seed 701000 had the best dev reward
  (`.308` vs `.203`) but seed 702000 achieved the best locked results (`.252` reward / `48.4%`
  success / `.823` test) and actually edges the cost-MLP baseline (`.229` / `46.9%` / `.813`).
  The selected seed 701000 is slightly below that baseline (reward `−.021`, success `−4.7` pts,
  cost `−.026`); this is an honest mixed result showing dev/locked suite variance, not a clean
  win. Q-averaging cost-conditioned seeds also failed here (`.120` reward).
- **Honest limits:** one dev suite and one locked suite; only 3 training seeds; behavior data uses
  the existing 12-D MLP policy prefix rather than a cost-conditioned behavior collector; the
  dev-selection metric (mean reward) did not track locked reward ordering. Next: larger dev
  suites / more seeds, per-regime dev weighting, cost-conditioned behavior coverage, and
  selection-aware ensembles (e.g., choose between best-seed and per-regime checkpoints on dev).

---

### 5.59 Larger all-regime dev selection + per-regime routing + cost-MLP behavior data: selected `.221` reward at `.154` cost, routing beats global seed

§5.58's 64-task mixed-pair dev suite picked a seed whose locked reward was below the locked-best
seed. `scripts/train_interactive_nme_cost_policy.py` now supports a larger dev suite evaluated
across **all** regimes, per-regime dev selection with a cost-context router, and cost-conditioned
behavior data:

- **Larger full-cross dev selection:** `--dev-per-kind` default 32 -> **128 dev tasks x 4
  regimes = 512 dev pairs** per policy (up from 64 mixed pairs). Each seed is scored on every
  regime; per-regime selection picks the best seed per regime using the same
  `mean_reward -> success_rate -> mean_test_accuracy -> lower mean_cost` order. Locked suite
  (`seed=940000`, 64 tasks, balanced mixed pairs) is never used for selection.
- **Per-regime routing policy:** `regime_router_policy(models_by_regime, regimes)` reads only the
  observed last 6 cost/budget state features, finds the nearest configured regime context, and
  dispatches to that regime's dev-selected seed Q-network — no hidden regime label is passed.
  Selected mapping: `default -> 700000`, `cheap_hints/expensive_hints/tight_budget -> 701000`;
  global dev-selected seed also `701000`. `policy_model.pt` stores the per-regime model dict +
  router (`policy_model_global.pt` and per-seed models are saved separately).
- **Cost-conditioned behavior data:** default behavior collector for trajectories is now the
  18-D cost-MLP FQI policy (`--behavior-policy cost_mlp_policy`, loaded from
  `results/interactive_cost_policy/policy_model.pt`) mixed with 20% random exploration
  (`--mlp-behavior-random-prob 0.2`), replacing the 12-D unconditioned MLP collector. FQI itself
  is still fit from scratch on the 18-D NME transitions.
- Full run **156.7 s** on one CPU thread (3 training seeds x 64 tasks, 128 dev tasks / 512 dev
  pairs, 64 locked tasks, 11 locked policies).

**Dev results (128 tasks, all regimes; overall / by-regime reward):**

| Training seed | Dev success | Dev reward | Dev test | Default | Cheap hints | Expensive hints | Tight budget |
|---|---:|---:|---:|---:|---:|---:|---:|
| 700000 (selected `default`) | 42.6% | .234 | .797 | **.228** | .379 | .163 | .166 |
| 701000 (selected other 3) | 41.4% | **.258** | .796 | .226 | **.405** | **.219** | **.181** |
| 702000 | 38.3% | .171 | .794 | .114 | .300 | .123 | .146 |
| Q-average ensemble | 39.6% | .234 | .789 | — | — | — | — |

**Locked 64-task mixed-cost evaluation (`results/interactive_nme_cost_policy_regime/summary.json`):**

| Policy | Success | Mean reward | Test acc | Attempts | Questions | Hints | Cost |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Selected per-regime routed** | 37.5% | **.221** | .789 | 2.31 | 0.59 | 0.52 | **.154** |
| Dev global seed 701000 | 37.5% | .205 | .787 | 2.56 | 0.77 | 0.48 | .170 |
| Seed 700000 | 39.1% | .204 | **.807** | 2.28 | 0.44 | 0.70 | .187 |
| Seed 701000 | 37.5% | .205 | .787 | 2.56 | 0.77 | 0.48 | .170 |
| Seed 702000 | 35.9% | .149 | .797 | 3.06 | 0.94 | 0.44 | .210 |
| Q-average ensemble | 39.1% | .220 | .791 | 2.59 | 0.67 | 0.45 | .171 |
| Cost-MLP FQI on NME learners (18-D) | **46.9%** | **.229** | **.813** | 2.64 | 0.66 | 0.88 | .240 |
| Unconditioned NME FQI (12-D) | **50.0%** | .113 | **.838** | 3.27 | 1.27 | 1.00 | .387 |
| Fixed `ask_first` / `hint_first` | 50.0% | .083 / .077 | .843 / .849 | 3.44 / 3.28 | 1.36 / 0.97 | 1.08 / 1.31 | .417 / .423 |
| Fixed `stop` | 17.2% | .172 | .748 | 1.00 | 0.00 | 0.00 | .000 |

- **Per-regime routing works on locked:** routed policy beats the dev global-selected seed by
  **+.0159 reward, −.0159 cost, +.0021 test** at equal 37.5% success (and beats all individual
  seeds on locked reward). It also beats the best fixed heuristic by `+.049` reward and `+20.3`
  success points, and unconditioned NME FQI by `+.108` reward / `−.233` cost (at `−12.5` success
  points and `−4.9` test points).
- **Cost sensitivity by regime (selected routed):** reward `.394` in `cheap_hints` (1.13 q /
  1.13 h), `.259` in `default` (.44 q / .94 h), `.206` in `expensive_hints` (.38 q / **0** h,
  cost `.044`), `.025` in `tight_budget`; hints drop to zero in expensive/tight regimes.
- **Cost-MLP behavior data trades success for cheaper engagement:** selected policy cost falls to
  `.154` (from §5.58 `.214`) and reward rises to `.221` (from `.208`), while success drops
  `42.2% -> 37.5%` and test `.811 -> .789`. Versus the cost-MLP trajectory teacher on NME
  learners, selected is nearly tied on reward (`−.0075`, `.221` vs `.229`), lower cost
  (`−.086`), but lower success (`−9.4` pts) and test (`−2.4` pts).
- **Dev/locked ordering improved:** global dev-selected seed 701000 (`.205` locked) is within
  `.001` reward of locked-best single seed 700000 (`.204`), unlike §5.58's `.208` vs `.252` gap;
  routing then lifts locked reward to `.221`.
- **Honest limits:** one larger dev suite / one locked suite / 3 seeds; selected still trails the
  cost-MLP baseline slightly on reward and strongly on success; q-average ensemble ties reward
  (`.220`) with slightly higher success (39.1%) but costs more; cost-conditioned behavior and
  per-regime routing were evaluated in one run, not multi-seed nested validation. Next: tune the
  reward/success trade-off (e.g., success-aware selection or cost-weight curriculum), validate
  routing on a second held-out suite/seeds, and add verifier-backed transfer.

---

### 5.60 Success-aware 5-seed selection on a second locked suite: success rises on both suites; average reward beats cost-MLP teacher

§5.59's reward-only dev selection produced a low-engagement policy (`.221` reward / `37.5%`
success) that still trailed the cost-MLP teacher on reward and success. Two changes address the
reward/success trade-off and cross-suite validation:

- **Success-aware selection metric:** `--selection-metric success_aware --success-weight 0.5`
  ranks dev summaries by `mean_reward + 0.5 * success_rate` first (then success, test accuracy,
  lower cost), replacing pure-reward ordering. With per-regime selection this picks
  `default -> 703000`, `cheap_hints -> 701000`, `expensive_hints -> 703000`,
  `tight_budget -> 704000` (global dev seed `703000`). The reward-only reference selection on the
  same seeds picks `default 703000`, `cheap 701000`, `expensive 701000`, `tight 703000` and is
  evaluated on both locked suites for a controlled comparison.
- **Additional training seeds + second locked suite:** train seeds
  `700000,701000,702000,703000,704000` (two new seeds), same 128-task all-regime dev suite
  (`seed=930000`, 512 dev pairs), plus a second held-out mixed-cost suite
  (`--second-eval-seed 950000`) in addition to the first (`seed=940000`). Both locked suites are
  never used for fitting or selection.
- Full run **259.2 s** on one CPU thread.

**Dev results (128 tasks, all regimes; overall success / reward):**

| Training seed | Dev success | Dev reward | Dev test | Dev cost | Selected regimes (success-aware) |
|---|---:|---:|---:|---:|---|
| 700000 | 42.6% | .234 | .797 | .192 | — |
| 701000 | 41.4% | .258 | .796 | .156 | `cheap_hints` |
| 702000 | 38.3% | .171 | .794 | .212 | — |
| 703000 | 44.9% | **.271** | .796 | .178 | `default`, `expensive_hints` |
| 704000 | **44.0%** | .263 | **.800** | .177 | `tight_budget` |
| Q-average ensemble | 44.9% | **.280** | — | — | — |

**Locked suite 1 — seed 940000 (64 mixed-cost tasks):**

| Policy | Success | Reward | Test | Attempts | Questions | Hints | Cost |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Selected success-aware per-regime** | 40.6% | .214 | .792 | 2.28 | 0.59 | 0.62 | .192 |
| Reward-selected reference (same seeds) | 35.9% | .217 | .782 | 2.14 | 0.58 | 0.48 | .142 |
| Success-aware global seed 703000 | 37.5% | **.223** | .782 | 2.12 | 0.56 | 0.53 | .152 |
| Q-average ensemble (5 seeds) | 40.6% | **.231** | .791 | 2.39 | 0.77 | 0.53 | .175 |
| Cost-MLP FQI teacher on NME | **46.9%** | .229 | **.813** | 2.64 | 0.66 | 0.88 | .240 |
| Unconditioned NME FQI (12-D) | **50.0%** | .113 | **.838** | 3.27 | 1.27 | 1.00 | .387 |
| Fixed `stop` / `ask_first` / `hint_first` | 17.2% / 50.0% / 50.0% | .172 / .083 / .077 | .748 / .843 / .849 | — | — | — | .000 / .417 / .423 |

**Second locked suite — seed 950000 (fresh 64 mixed-cost tasks):**

| Policy | Success | Reward | Test | Attempts | Questions | Hints | Cost |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Selected success-aware per-regime** | 51.6% | **.308** | .803 | 2.42 | 0.72 | 0.66 | .208 |
| Reward-selected reference (same seeds) | 42.2% | .286 | .790 | 2.23 | 0.70 | 0.44 | .136 |
| Success-aware global seed 703000 | 43.8% | .264 | .791 | 2.23 | 0.62 | 0.59 | .173 |
| Q-average ensemble (5 seeds) | 31.2% | .160 | .781 | 2.58 | 0.80 | 0.42 | .152 |
| Cost-MLP FQI teacher on NME | **53.1%** | .254 | **.822** | 2.80 | 0.72 | 0.95 | .277 |
| Unconditioned NME FQI (12-D) | **54.7%** | .137 | **.852** | 3.41 | 1.34 | 1.06 | .410 |
| Fixed `stop` / `ask_first` / `hint_first` | 12.5% / **56.2%** / 54.7% | .125 / .143 / .113 | .753 / .860 / .861 | — | — | — | .000 / .419 / .434 |

- **Success-aware selection trades tiny reward for real success gains on both locked suites:**
  vs reward-only reference on the same 5 seeds: suite 940000 `+4.7` success pts for `−.003`
  reward (`+4.9` cost), suite 950000 `+9.4` success pts and `+.021` reward (`+.072` cost).
  Per-regime routing also beats the success-aware global seed on both suites (`+3.1/+.078`
  success; `−.008/+.043` reward).
- **Additional seeds help:** 703000/704000 are the strongest dev seeds (`.271/.263` reward,
  `44.9/44.0%` success) and populate the selected per-regime mapping; suite-950000 selected
  policy reaches `.308` reward at `.208` cost.
- **Average across both locked suites:** selected success-aware policy `46.1%` success / `.261`
  reward / `.798` test / `.200` cost vs cost-MLP teacher `50.0%` / `.242` / `.818` / `.259`
  (reward **+.0195**, cost **−.059**, but success **−3.9** pts and test **−.020**) and vs
  unconditioned NME `52.4%` / `.125` / `.845` / `.399` (reward **+.136**, cost **−.199**, success
  **−6.3** pts). Fixed ask-first/hint-first average `53.1%` success but only `.113` reward at
  `.418` cost.
- **Honest limits:** two locked suites and five seeds, one dev suite (930000) and one
  `success_weight=.5` setting chosen as a mild reweight before this run; the same behavior
  config (cost-MLP + 20% exploration) is reused. Selected policy still trails the cost-MLP
  teacher on success (`−3.9` pts average) and test accuracy (`−.020`), Q-average ensembling is
  inconsistent (strong on 940000 `.231`, poor on 950000 `.160`), and fixed ask-first/hint-first
  retain higher raw success at much higher cost. Per-regime locked reward dips negative in
  `tight_budget` on suite 940000 (`−.068`). Next: tune success weight/selection objective across
  multiple dev suites, improve tight-budget/low-cost regime handling, and evaluate on a
  verifier-backed transfer benchmark.

---

### 5.61 RNG-state restoration + 3-dev-suite selection validation: selected beats cost-MLP on average success/reward/cost across two locked suites

Two fixes/validations were added after §5.60:

1. **Order-independence bug fix (`nme/interactive_nme.py`):** `NMEInteractiveLearner.state_dict`
   / `load_state_dict` now persist and restore the birth/action/split RNG states and counters
   (`action_counts`, edits, stops, cost, sessions). Before this, `GeneralControlledInteractionEnv`
   restored only the network per episode, so RNG state carried over across episodes and outcomes
   depended on evaluation order (a tight-budget policy scored differently alone vs after other
   regimes — the source of the negative `tight_budget` value in §5.60). Evaluation is now identical
   in full mixed order, tight-only, and reversed order.
2. **Multi-dev-suite selection + dev-side weight sweep:** `--dev-seeds 930000,931000,932000`
   (3 x 64 tasks = **192 dev tasks, 768 dev pairs** with `--dev-per-kind 16`) aggregates dev
   metrics episode-weighted across suites. The dev weight sweep over `{0, .25, .5, 1.0}` was
   computed on these suites without touching locked suites: weight 0 (pure reward) selects global
   seed 704000 and maps `cheap/expensive/tight -> 704000`; weights `.25/.5/1.0` all select global
   `700000` with stable per-regime choices (`default 700000`, `cheap_hints 701000`,
   `expensive_hints 702000`; `tight_budget` is `704000` at `.25` and `702000` at `.5/1.0`).
   At weight `.5` the dev selected-regime score rises to `.492` vs `.260` at weight 0, while dev
   overall success is `47.8%` vs `40.1%`.
- Full official run **280.7 s** on one CPU thread: 5 training seeds, 3 dev suites, 2 locked suites
  (`940000`, `950000`), cost-MLP behavior with 20% exploration.

**Dev aggregate (3 suites, 192 tasks / 768 pairs, success-aware weight .5):**

| Seed | Dev success | Dev reward | Dev test | Dev cost | Selected regimes |
|---|---:|---:|---:|---:|---|
| 700000 | **47.8%** | .253 | **.805** | .225 | `default` |
| 701000 | 46.0% | .246 | .798 | .214 | `cheap_hints` |
| 702000 | 46.5% | .255 | .795 | **.210** | `expensive_hints`, `tight_budget` |
| 703000 | 39.3% | .205 | .787 | .188 | — |
| 704000 | 40.1% | **.260** | .788 | **.141** | — |
| Q-average ensemble | 45.3% | .277 | .793 | .176 | — |

**Locked suite 940000 (64 mixed-cost tasks):**

| Policy | Success | Reward | Test | Attempts | Questions | Hints | Cost |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Selected success-aware per-regime** | 45.3% | **.213** | .813 | 2.66 | 0.78 | 0.81 | .240 |
| Success-aware global seed 700000 | 42.2% | .188 | **.816** | 2.67 | 0.70 | 0.88 | .234 |
| Reward-selected reference (same seeds) | 37.5% | .196 | .799 | 2.25 | 0.45 | 0.80 | .179 |
| Q-average ensemble (5 seeds) | 35.9% | .168 | .805 | 2.41 | 0.62 | 0.75 | .191 |
| Cost-MLP FQI teacher on NME | 40.6% | .160 | .812 | 2.69 | 0.73 | 0.84 | .247 |
| Unconditioned NME FQI (12-D) | **48.4%** | .089 | **.845** | 3.27 | 1.25 | 1.02 | .396 |
| Fixed `ask_first` / `hint_first` | 48.4% / 48.4% | .057 / .058 | .846 / .854 | 3.47 / 3.30 | 1.38 / 0.98 | 1.09 / 1.31 | .428 / .427 |

**Second locked suite 950000 (fresh 64 mixed-cost tasks):**

| Policy | Success | Reward | Test | Attempts | Questions | Hints | Cost |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Selected success-aware per-regime** | 53.1% | **.283** | .824 | 2.69 | 0.84 | 0.83 | **.248** |
| Success-aware global seed 700000 | 45.3% | .208 | .807 | 2.64 | 0.69 | 0.89 | .245 |
| Reward-selected reference (same seeds) | 35.9% | .179 | .797 | 2.38 | 0.58 | 0.77 | .180 |
| Q-average ensemble (5 seeds) | 40.6% | .233 | .791 | 2.39 | 0.63 | 0.66 | .173 |
| Cost-MLP FQI teacher on NME | **54.7%** | .272 | **.825** | 2.81 | 0.72 | 0.97 | .275 |
| Unconditioned NME FQI (12-D) | **56.2%** | .170 | **.855** | 3.34 | 1.28 | 1.06 | .393 |
| Fixed `ask_first` / `hint_first` | **60.9%** / 53.1% | .188 / .099 | .863 / .852 | 3.59 / 3.33 | 1.47 / 0.94 | 1.12 / 1.39 | .421 / .433 |

- **Selected policy now beats the cost-MLP teacher on average across both locked suites:**
  success `49.2%` vs `47.7%`, reward `.248` vs `.216`, cost `.244` vs `.261`, test `.818` vs
  `.818` (suite 940000: `+4.7` success pts, `+.054` reward, `−.007` cost; suite 950000: `−1.6`
  pts success, `+.011` reward, `−.027` cost). It also beats unconditioned NME on reward
  (`+.119`) and cost (`−.150`) with `−3.1` success pts, and fixed heuristics by `+.115` reward
  at `−.180` cost.
- **Success-aware selection beats reward-selected reference on both suites:** suite 940000
  `+.078` success / `+.017` reward / `+.014` test, suite 950000 `+.172` success /
  `+.104` reward / `+.027` test; costs are higher (`+.061/+ .068`) because it asks/hints more.
- **Per-regime routing beats the success-aware global seed on both suites:** `+3.1/+7.8`
  success pts, `+.026/+ .075` reward, at essentially equal cost (`+.006/+ .003`).
- **Tight-budget regime fixed:** after RNG restoration and multi-dev selection, selected
  `tight_budget` rewards are positive on both locked suites (`+.0275` / `+.105`, `.250` / `.313`
  success) instead of §5.60's `−.068` on suite 940000; per-regime locked reward is `.538`
  (`cheap_hints`), `.331` (`expensive_hints`), `.263` (`default`), `.105` (`tight_budget`) on 950000.
- **Honest limits:** fixed ask-first/hint-first and unconditioned NME still have higher raw
  success/test (`54.7/52.3%` success vs `49.2%`, `.855/.845` test vs `.818`) at much higher cost;
  cost-MLP still edges success on suite 950000 (`54.7%` vs `53.1%`); Q-average ensembling remains
  inconsistent (`.168` on 940000 vs `.233` on 950000); only one behavior configuration and two
  locked suites, and the dev weight sweep was computed on training-side dev suites only. Next:
  tune per-regime selection weight/objective further (especially tight_budget), add a third
  verifier-backed transfer benchmark, then proceed to public-server IAM/KMS/TLS and remote-storage
  hardening.

---

### 5.62 Verifier-backed code-repair transfer: hidden-test pass .887, source .934 vs shifted target .840, mixed-cost success .625

`nme/verifier_transfer.py` + `scripts/eval_interactive_nme_verifier_transfer.py` evaluate the
selected cost-conditioned NME interaction policy on an **executable verifier-backed** task suite:

- **Verifier-backed tasks:** 24 tasks (12 source `(+, -), const 1–3` + 12 shifted target
  `(*, -), const 3–7`) from `nme.code_repair`, using 32-D visible-test features, 256 support /
  32 query / 32 hint / 128 test instances. Query/hint/test labels are generated only by
  executing hidden unit tests (`verify_patch`); hidden tests are never present in features.
  Final test accuracy is measured by executing the chosen candidate patch (`0 if p>=.5 else 1`)
  on the hidden tests (`verifier_pass_rate`).
- **Evaluation:** loads the selected per-regime router from
  `results/interactive_nme_cost_policy_multidev/`, plus references (selected global, reward
  reference, 5-seed Q-average ensemble, cost-MLP teacher, unconditioned NME FQI, fixed
  heuristics) and evaluates under `default_cost` (all tasks under `default`) and `mixed_cost`
  (task `i` under regime `i % 4`). Full suite fit + evaluation **7.0 s** on one CPU thread.
- Support size 256 was chosen after diagnosing that 64-support NME learners start at query
  accuracy `.727` mean (max `.938`, only 1/8 cross `.9`), making the `.9` pass threshold
  unattainable; 256 support starts at `.875` mean (max `.938`), so interactions can matter.

**Default cost regime (24 verifier-backed tasks):**

| Policy | Success | Reward | Verifier pass | Attempts | Questions | Hints | Cost |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Selected success-aware per-regime** | 54.2% | .275 | .884 | 2.75 | 0.83 | 0.92 | .267 |
| Q-average ensemble (5 seeds) | 58.3% | .327 | **.887** | 2.75 | 0.88 | 0.83 | .256 |
| Cost-MLP FQI teacher on NME | 58.3% | .312 | **.887** | 2.79 | 0.88 | 0.92 | .271 |
| Unconditioned NME FQI (12-D) | **62.5%** | .400 | .886 | 2.62 | 1.00 | 0.62 | .225 |
| Fixed `stop` | 45.8% | **.458** | .857 | 1.00 | 0.00 | 0.00 | .000 |
| Fixed `ask_first` / `hint_first` | **62.5%** / 58.3% | .358 / .300 | .887 / .884 | 2.83 / 2.83 | 1.00 / 0.83 | 0.83 / 1.00 | .267 / .283 |

**Mixed cost regimes (task `i` under regime `i % 4`):**

| Policy | Success | Reward | Verifier pass | Attempts | Questions | Hints | Cost |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Selected success-aware per-regime** | **62.5%** | .365 | **.887** | 2.54 | 0.75 | 0.75 | .260 |
| Cost-MLP FQI teacher on NME | 54.2% | .292 | .883 | 2.67 | 0.79 | 0.71 | .249 |
| Unconditioned NME FQI (12-D) | **62.5%** | .362 | .885 | 2.58 | 0.96 | 0.62 | .263 |
| Reward-selected reference | 58.3% | **.446** | .880 | 2.04 | 0.58 | 0.46 | **.137** |
| Q-average ensemble | 58.3% | .420 | .882 | 2.25 | 0.67 | 0.54 | .164 |
| Fixed `stop` / `ask_first` / `hint_first` | 45.8% / **62.5%** / 58.3% | **.458** / .308 / .259 | .857 / .887 / .884 | — | — | — | .000 / .317 / .324 |

- **Verifier transfer succeeds at moderate pass rates:** selected policy reaches **`.887`
  hidden-test pass** and **62.5% success** under mixed regimes (versus cost-MLP `.883` pass /
  54.2% success / `.292` reward: **+8.3 success pts, +.072 reward, +.0036 pass**; unconditioned
  NME is tied on success but lower reward/pass; fixed ask-first ties success but costs `+.056`
  with lower reward `.308` vs `.365`).
- **Transfer gap is the shifted target domain:** selected policy scores `.936` hidden-test pass
  / 75% success / `.592` reward on **source** repair tasks in default (`.934` / 91.7% / `.775`
  mixed), but only `.833` / 33.3% / `−.042` default (`.840` / 33.3% / `−.046` mixed) on the
  shifted **target** `(*, -), const 3–7` distribution. The cost-conditioned policy does not
  close the distribution shift by itself.
- **Honest read:** under default cost the selected policy is **not** best on reward — many
  episodes miss the `.9` threshold and unspent-stop (`.458`) or lower-engagement policies score
  higher; selected has higher success than fixed stop (+8.3 pts) and pass (+2.7 pts) but pays
  more cost (`−.183` reward). Under mixed regimes, selected is competitive on success/reward
  though reward reference and Q-ensemble earn higher reward at lower cost (shorter episodes),
  and fixed `stop` still has highest reward due to the many failed-threshold tasks.
- **Limits:** 24 tasks, one verifier seed (960000), NME base support 256 chosen after capacity
  diagnosis, Python-expression unit-test verifier only (no independent external verifier),
  and target-domain transfer remains weak. Next: verifier-backed physics transfer, more tasks
  and seeds, and threshold/cost calibration for verifier suites.

---

### 5.63 Public-server tenant hardening layer: TLS gate, identity-provider sessions, envelope KMS keys, tenant-scoped S3-style store, encrypted backup

`nme/server_security.py` adds the first server-deployment hardening layer on top of §5.49's
local scoped boundary, with a runnable 5-check verifier (`scripts/server_hardening_check.py`,
`results/server_hardening/summary.json`, **5/5 passed in 0.06 s**) and 5 unit tests:

- **TLS 1.2+ context + request gate:** `build_server_ssl_context(cert, key, min_version)` rejects
  TLS < 1.2, disables compression, restricts to AEAD suites, and completes a real in-memory
  handshake (TLS 1.3 negotiated in the check). `ServerAuthGateway.authorize_request` rejects
  non-TLS requests, TLS < 1.2, missing/malformed bearer tokens, forged tokens, and client
  `claimed_tenant_id`/`claimed_conversation_id` values that differ from the session.
- **Server-issued auth via identity provider:** `ServerAuthGateway.issue_session(credential)`
  resolves the tenant id from a server-owned `IdentityProvider` (credentials are never a client
  owner id), generates a server-owned `conv_...` conversation namespace when absent, and issues an
  opaque `TenantAuth` token stored only as a hash. Clients cannot choose their tenant owner.
- **KMS-style envelope keys:** `EnvelopeKMSKeyManager` asks an injected KMS client (`generate_data_key`
  / `decrypt` with `EncryptionContext` binding `tenant_id`/`conversation_id`) for a 32-byte data
  key per scope, persists only wrapped ciphertext under the scope key directory (`0600`), never
  writes plaintext keys, and rejects cross-scope/cross-context unwrap. `LocalAesKmsClient` is a
  local AES-GCM reference adapter for tests/checks; production injects a real KMS/HSM client.
- **Tenant-scoped remote object storage:** `TenantScopedObjectStore` wraps an object backend
  (`InMemoryObjectStoreBackend` or `S3StyleObjectStoreBackend` using a duck-typed boto3-like
  client with `put_object`/`get_object`/pagination `list_objects_v2`/`delete_object`). All keys
  are forced under `tenants/<tenant>/<conversation>/`, relative paths traversal is rejected,
  metadata owner must match the requested scope on read, and deletes are prefix-scoped
  (`delete_scope` / `delete_tenant`).
- **Encrypted engine backup:** `backup_encrypted_export` / `restore_encrypted_export` serialize a
  live engine export, encrypt it with the KMS-provided scope key via AES-GCM (AAD binds scope +
  object key), store the ciphertext in the tenant-scoped object store, and reject wrong scope keys
  or altered AAD. Plaintext episode secrets are absent from stored bytes.
- **Unit tests:** `tests/test_server_hardening.py` (5 tests) cover TLS context/handshake and
  request rejection, identity-provider session ownership, KMS wrap/unwrap/context binding,
  S3-style isolation/metadata spoof rejection/traversal/deletion, and encrypted backup roundtrip.

**Still required for production public-server deployment:** inject real OIDC/IAM identity
providers instead of `StaticIdentityProvider`, a cloud KMS/HSM instead of `LocalAesKmsClient`,
managed TLS certificates/termination, actual S3/Redis/Postgres remote services and a tenant-aware
live memory backend (SQLite/JSONL remain the local serving store; the remote object store currently
handles encrypted exports/snapshots), retention/audit policy operations, and an independent security
review/pen-test.

---

### 5.64 Verifier-backed visible-candidate feature curriculum: closes target gap (.816 → .997 pass) on two seeds, but saturates the interaction benchmark

To test whether §5.62's shifted target-domain gap (`target .840` pass / 33.3% success vs `source
.934` / 91.7%) was a feature-representation bottleneck, `nme/verifier_transfer.py` now supports
`feature_mode="visible_candidate"` (script flag `--feature-mode`). It appends **17 deterministic
features computed only by evaluating both candidate patches on the visible unit tests**:
normalized candidate outputs (6), per-visible-test match bits (6), match fractions (2),
exact-match flags for candidate 0/1 (2), and the match-fraction difference (1) — 32 → **49-D**.
Hidden tests and hidden labels are never used to build features; final accuracy still executes
`verify_patch` on hidden tests.

**Fresh-seed base check (seed 961000, 32-D base features;**
`results/interactive_nme_verifier_transfer/summary_seed961000.json`, 5.7 s):

| Condition | Selected success | Reward | Verifier pass | Cost | Source success / pass | Target success / pass |
|---|---:|---:|---:|---:|---:|---:|
| default | 62.5% | .448 | .876 | .177 | 91.7% / .936 | **33.3% / .816** |
| mixed | 62.5% | .527 | .878 | .098 | 91.7% / .936 | **33.3% / .820** |

The target-domain gap replicates on a second verifier seed.

**Visible-candidate curriculum (seeds 960000 and 961000; 24 tasks per seed, 48 total):**

| Seed / condition | Selected success | Reward | Verifier pass | Attempts | Questions | Hints | Cost |
|---|---:|---:|---:|---:|---:|---:|---:|
| 960000 default | **100%** | **1.000** | **.998** | 1.00 | 0.00 | 0.00 | .000 |
| 960000 mixed | **100%** | **1.000** | **.998** | 1.00 | 0.00 | 0.00 | .000 |
| 961000 default | **100%** | **1.000** | **.997** | 1.00 | 0.00 | 0.00 | .000 |
| 961000 mixed | **100%** | **1.000** | **.997** | 1.00 | 0.00 | 0.00 | .000 |

- **Target gap closed:** target hidden-test pass rises `.816-.840 → .996-.997` and target success
  33.3% → **100%**; source stays `.999`. NME base learners are smaller (mean width ~2.75 vs 7.08)
  because the visible-candidate evidence is easy to learn.
- **Why it is saturated:** every episode succeeds on the initial attempt (`attempts=1.0`,
  questions/hints `0.00`, cost `0`), so **every policy produces identical scores** and the
  interaction controller is no longer exercised. This is a feature-representation ceiling, not a
  transfer win for the interaction policy.
- **Decision:** keep the 32-D `base` verifier benchmark as the meaningful interaction-policy
  transfer test; `visible_candidate` is an opt-in diagnostic/feature-ceiling mode
  (`--feature-mode visible_candidate`). Next: harder verifier tasks with partial or ambiguous
  visible evidence, or a target-distribution adapter, so target success improves without making
  the initial attempt trivial.

---

### 5.65 Partially-observable verifier features (`visible_partial`): non-saturated but mixed transfer (target +8.3 pts on 2/3 seeds, source/overall worse)

To avoid §5.64's saturation without dropping back to the 32-D target gap, `nme/verifier_transfer.py`
now supports `feature_mode="visible_partial"` (35-D): append an availability bit (parity mask on
the first visible input `(x0 + y0) % 2 == 0`, about half of instances) and the candidate-0/1
match bits on that first visible test only when available (zero otherwise). No hidden tests or
labels are used. A base NME diagnostic on seed 960000 (16 tasks) showed this is genuinely
non-saturated: source query accuracy `.879` (4/8 >=.9) vs base `.961` (8/8) and target `.824`
(2/8) vs base `.793` (2/8); the unmasked single-visible-test view was nearly saturated
(`.965/.973`, 15/16 verified) and exact match flags were fully saturated (`1.000/.996`, 16/16).

**Verifier transfer on three fresh seeds (24 tasks each, selected policy):**

| Seed | Mode | Mixed success | Reward | Verifier pass | Source success / pass | Target success / pass | Attempts / cost |
|---|---|---:|---:|---:|---:|---:|---:|
| 960000 | base §5.62 | **62.5%** | **.365** | **.887** | 91.7% / .934 | 33.3% / .840 | 2.54 / .260 |
| 960000 | `visible_partial` | 58.3% | .305 | .870 | 75.0% / .902 | **41.7% / .837** | 2.83 / .278 |
| 961000 | base §5.64 | 62.5% | .527 | .878 | 91.7% / .936 | 33.3% / .820 | — / .098 |
| 961000 | `visible_partial` | **66.7%** | .523 | .870 | 91.7% / .896 | **41.7% / .842** | 2.04 / .144 |
| 962000 | base | **66.7%** | **.476** | **.886** | 91.7% / .950 | 41.7% / .822 | 2.25 / .190 |
| 962000 | `visible_partial` | 45.8% | .191 | .871 | 50.0% / .903 | 41.7% / .839 | 2.79 / .267 |

- **Non-saturated:** interactions are used on every seed (mean attempts `2.04-3.13`, questions
  `.46-1.00`, hints `.50-1.17`; success `45.8-66.7%`, not the 100% initial pass of §5.64).
- **Target transfer improves modestly on 2/3 seeds:** target success `33.3% → 41.7%` on seeds
  960000/961000 with target hidden-test pass roughly flat (`.840→.837`, `.820→.842`); on seed
  962000 target success is unchanged `.417` and target pass edges `.822→.839`. It does not
  robustly close the target gap.
- **Source/overall regress:** masking dilutes the evidence for source tasks (source success
  `91.7% → 75.0%` on 960000, `91.7% → 50.0%` on 962000; overall mixed success/reward drop on two
  seeds, rise slightly on 961000). `visible_partial` is therefore **not** a win; the 32-D base
  benchmark remains the preferred meaningful transfer test, and `visible_partial` is an opt-in
  diagnostic showing partial candidate evidence trades source performance for a small target gain.
- **Next:** a target-domain adapter or task design with calibrated ambiguity (e.g., adaptive
  hint/query information gain) rather than uniform masking; verify on more seeds and physics
  verifier tasks.

---

### 5.66 Tenant-aware remote live-memory adapters: Redis-style and Postgres-style stores + LiveEngine injection (10/10 checks)

§5.63's server-hardening layer had no tenant-aware **remote live-memory** backend: live serving used
local JSONL/SQLite only. `nme/remote_memory.py` now adds two adapters behind the same scoped
episodic-memory interface as `EpisodicMemory` / `SqliteEpisodicMemory`:

- **`RedisEpisodicMemory`** over a `RedisLikeClient` protocol (`get` / `set` / `delete` /
  `scan_iter(match=...)`), with every key under
  `namespace:tenants:<tenant>:<conversation>:memory:episode:<id>`.
- **`PostgresEpisodicMemory`** over a `PostgresLikeClient` protocol (`query(sql, params)` returning
  dict rows, `execute`, `commit`), with a composite `(tenant_id, conversation_id, id)` key and
  mandatory scope predicates in every `SELECT` / `DELETE` / `UPDATE`.
- `InMemoryRedisClient` and `InMemoryPostgresClient` are **local reference/test doubles** for those
  protocol shapes; production injects a thin redis-py or psycopg wrapper implementing the same
  methods (connection TLS/auth, pooling and transactions belong to that driver layer).
- Shared `_RemoteMemoryBase` behavior: required validated `TenantScope(tenant_id,
  conversation_id)`; admission validation (`min_val_acc`, `max_abs_reward`); private/shared
  visibility and `shared_only` replay; nearest-state retrieval; retention pruning; export;
  compaction; scoped episode/scope deletion; malformed or poison records are rejected on load and
  removed without touching other scopes.
- **Per-scope AES-256-GCM at rest:** optional `FieldCipher` encryption of stored episode payloads,
  with associated data binding the backend, scope and key/episode id; plaintext task tags and state
  arrays are absent from stored bytes. A wrong key on a fully non-decryptable store raises
  `PermissionError` **without deleting ciphertext**; a mixed store with valid recoverable rows plus
  foreign/corrupt ciphertext quarantines only the bad rows.
- **`LiveEngine(..., memory_backend=...)` injection hook:** rejects an injected backend whose scope
  differs from the engine scope, serves/trains directly against it, and reports the actual backend
  name plus combined engine/backend encryption status in the audit log, `active.json` metadata and
  `export_data()`.

**Executable verification:** `scripts/remote_memory_check.py` runs 5 checks on each backend —
scope isolation, at-rest encryption/wrong key, retention, scoped deletion, and `LiveEngine`
serve → background replay → export metadata → scoped delete — and writes
`results/remote_memory/summary.json`: **10/10 checks passed in ~0.04 s** on one CPU thread.
`tests/test_remote_memory.py` adds **8 test cases** (4 parametrized over Redis/Postgres) covering
the same isolation, visibility/replay, encryption/wrong-key/cross-scope ciphertext quarantine,
retention/delete, `LiveEngine` injection/serve/export/delete, and admission rejection plus
malformed-record quarantine.

**Follow-up (§5.67):** the client-wrapper, scoped locking/transaction and key-rotation gaps noted
at §5.66 are addressed in §5.67 with validated TLS/auth redis-py/psycopg configs + lazy wrappers,
per-scope local/distributed locks, Postgres advisory-lock transactions and atomic key rotation.
Remaining deployment work: live-server integration tests with real installed `redis`/`psycopg`
drivers, pooling/reconnect/retry, managed OIDC/IAM/KMS/TLS, persisting key versions through
rotation hooks/dual-read rollout, and independent security review. Row/key metadata
(ids/visibility/timestamps/tenant ids) remains queryable as before; only episode payloads are
encrypted.

---

### 5.67 Production remote-memory wrappers, per-scope locking/transactions, and key rotation (7/7 checks, 185 tests)

Following §5.66's caveats, `nme/remote_memory.py` now adds thin production-driver wrappers, scoped
concurrency control and key-rotation hooks:

- **Validated connection configs + lazy driver wrappers.**
  - `RedisConnectionConfig` requires TLS (`tls=True`, `ssl_ca_certs`, optional cert/key pair), ACL
    `username`/`password`, and certificate verification (`ssl_cert_reqs` must be required); it
    emits redis-py kwargs using `ssl_cert_reqs=ssl.CERT_REQUIRED`, `decode_responses=False` and
    socket timeouts. Secrets are omitted from dataclass `repr`.
  - `PostgresConnectionConfig` requires `user`/`password`, `sslmode` in `verify-full`/`verify-ca`
    (normalized lowercase), `sslrootcert`, optional cert/key pair, positive `connect_timeout` and
    `application_name`; it emits libpq kwargs including `sslcert`/`sslkey` when provided, with
    password omitted from `repr`.
  - `RedisPyClientAdapter.from_config(config, client_factory=None)` lazily imports `redis.Redis`
    (or uses the injected factory), passes the validated TLS/auth kwargs and adapts
    `get`/`set`/`delete`/`scan_iter`/`lock`; `PsycopgClientAdapter.from_config(config,
    connection_factory=None)` lazily imports `psycopg.connect` (or injected factory) and adapts
    DB-API cursors to `query`/`execute`/`commit`/`rollback`/`transaction` (tuple rows mapped via
    `cursor.description` or dict rows). Missing driver packages raise `RuntimeError` with
    install-or-inject instructions; both adapters expose `close()`.
  - Both wrappers are dependency-free: `redis`/`psycopg` are not installed in this environment;
    production installs the driver packages or injects equivalents.
- **Per-scope write locking, transactions and fresh-state refresh.**
  - Every mutation (`add_episode`, `set_visibility`, `prune_expired`, `delete`, `delete_episode`,
    `compact`, `rotate_encryption_key`, and initial load) runs under a process-wide per-scope
    `RLock` keyed by backend + namespace + tenant + conversation; same-scope instances share it,
    different scopes do not block each other.
  - Redis also takes the client's distributed `lock("<prefix>write_lock", timeout=...,
    blocking_timeout=...)` when available (`use_distributed_lock`, `lock_timeout`,
    `lock_blocking_timeout`); failed acquisition raises `TimeoutError` before writes and the lock
    is released in `finally` even when storage raises. Episode scans match only `episode:*`, so
    the lock key is never mistaken for an episode.
  - Postgres wraps scope mutations in a DB transaction (`PsycopgClientAdapter.transaction`
    commits/rolls back; `InMemoryPostgresClient.transaction` snapshots/restores only that scope's
    rows) and takes `SELECT pg_advisory_xact_lock(hashtext(%s)::bigint)` on the scope key before
    refreshing/writing. Storage primitives no longer commit independently; the outer transaction
    owns commit/rollback.
  - Before each mutation the store reloads that scope from storage under the lock
    (`_sync_from_backend_locked`), so concurrent instances/workers do not reuse stale episode ids
    or overwrite each other. A 2-thread test on two instances over a deliberately slow Redis
    client now lands both episodes with ids 0 and 1 instead of losing one. Reads still use each
    instance's local snapshot; other instances' writes become visible on their next
    mutation/reload.
  - Redis `_replace_scope_storage` keeps raw per-scope backups and restores them on any failure,
    so compaction/rotation failures leave prior ciphertext intact.
- **Key-rotation hooks + missing-key hardening.**
  - `rotate_encryption_key(new_key, *, new_key_version=None, hook=None)` re-encrypts every episode
    in the scope under a fresh AES-256-GCM `FieldCipher` inside the scope transaction/lock.
    Constructors accept `key_version` and `rotation_hook`.
  - On success it returns `{backend, tenant_id, conversation_id, episodes_rotated,
    old_key_version, new_key_version}`, calls the hook (argument or stored `rotation_hook`) with a
    copy of that metadata inside the atomic section, sets `key_version`, and increments
    `rotation_count`. Unencrypted stores raise `ValueError` (no silent no-op/downgrade).
  - If storage or the hook fails, the transaction/backup restores prior ciphertext and the
    in-memory cipher/key_version stay on the old key; Postgres commits only on success.
  - **Missing-key safety change:** opening an encrypted store without a key now treats `NMEENC1`
    blobs as `encrypted_record_without_key` auth failures and raises `PermissionError` while
    preserving ciphertext (instead of misclassifying them as malformed JSON and deleting them).
    Mixed stores preserve encrypted rows when no key is supplied; wrong keys still preserve all
    rows; mixed key/corrupt stores quarantine bad ciphertext only when a cipher is present.
  - `key_version` is in-memory metadata only: persisting wrapped keys/versions is the rotation
    hook's job (e.g. a KMS metadata table), and zero-downtime multi-replica rotation still needs a
    key-ring/dual-read rollout process; this helper rewrites one scope under one key at a time.

**Executable verification:** `scripts/remote_memory_production_check.py` runs 7 checks against
local driver doubles (no live server) and writes `results/remote_memory_production/summary.json`:
**7/7 passed in ~0.05 s** — Redis/Postgres config TLS+auth validation and missing-driver errors;
redis-py wrapper kwargs/locks/release-on-error/encryption; Redis rotation + hook rollback;
psycopg wrapper TLS/kwargs/advisory transactions/encryption; Postgres rotation transaction
rollback + successful commit; shared per-scope locks and concurrent unique-id writes.
`tests/test_remote_memory_production.py` has 8 test functions / **9 test cases** (one parametrized
over both backends) covering the above plus Redis lock-acquire failure, hook-failure rollback on
both in-memory backends, and missing-key refusal. Full suite: **185 passed**. Re-running
`scripts/remote_memory_check.py` gives **10/10** after the refresh change (retention is now tested
on a dedicated scope so scoped deletion still removes a non-empty scope).

**Still deployment work:** install/verify real `redis`/`psycopg` packages and run integration tests
against live TLS Redis/Postgres servers with pooling/reconnect/retry; provision CA/client certs;
persist key versions through KMS hooks and support dual-read multi-replica rotation; add external
OIDC/IAM/KMS/TLS and independent security review. Store metadata (ids/visibility/timestamps/tenant
ids) remains queryable as before; only episode payloads are encrypted.

---

### 5.68 Verifier-backed physics hypothesis transfer: source gravity .942 hidden pass vs shifted drag .633; selected policy reaches 0% success on 36 target tasks

`nme/physics_verifier_transfer.py` and `scripts/eval_interactive_nme_physics_verifier_transfer.py`
extend the verifier-backed transfer methodology from code repair to **formal physics**:

- **Instances:** a hidden 2-D physics law (source `source_gravity`: rung 1 gravity with true `ay`
  in `[-1.5,-0.8]`; shifted target `target_drag`: rung 2 linear drag with true drag coefficient
  in `[.8,2.5]`) generates **3 visible state→next-state transitions**. Two candidate parameter
  hypotheses of the *same* law are proposed: one near the true parameter (bounded noise
  `±.004`), one shifted (`±.6-1.2` for gravity; `±.7-1.3` clipped `>=0` for drag). Candidate order
  is randomized ~50/50, and the generator retries until **exactly one** candidate passes the
  hidden verifier. The correct candidate always scores `1.0` hidden pass rate; the wrong gravity
  candidate scores `0.0`, and the wrong drag candidate max observed `.417`.
- **Features (32-D, visible-only):** 3 visible transitions × `(4 state + 4 next)/2` = 24 values,
  plus 2 candidates × `(parameter/2 + 3 one-hot law bits)` = 8 values. True parameters, hidden
  states and hidden verifier outputs never enter features.
- **Verifier labels/tests:** label = `1` iff candidate 0's predicted hidden states pass
  `verify_physics(rung, X_hidden, pred, true_params)["pass_rate"] >= .9` — the formal one-step
  equation residual + invariant verifier (gravity equations; drag damping equations + speed
  non-increase) on a 12-state hidden batch. Final test score executes the selected candidate
  (`0` if `p >= .5` else `1`) through `verify_physics` on its own hidden batch.
- **Generalized evaluator:** `nme.verifier_transfer.evaluate_verifier_policy` now accepts an
  optional `choice_pass_fn` (default `verifier_choice_pass`) and derives `by_domain` from
  observed domains while preserving `VERIFIER_DOMAINS` order; the existing code-repair benchmark
  and tests are unchanged.

**Base NME learners (seeds 970000, 971000, 972000; 12 tasks/domain/seed = 72 tasks):**

| Domain | Query accuracy | Verified tasks (>= .9) | Hidden-test pass |
|---|---:|---:|---:|
| source_gravity (rung 1) | **.955** | **33/36 (91.7%)** | **.942** |
| target_drag (rung 2) | **.629** | **0/36 (0%)** | **.633** |

The source→target gap replicates across all three seeds (target query accuracy is 32.5 points
lower; no target task reaches the verification threshold).

**Selected cost-conditioned NME policy (3-seed mean; 24 tasks/seed = 72 pairs per condition):**

| Condition / domain | Success | Reward | Hidden pass | Attempts | Questions | Hints | Cost |
|---|---:|---:|---:|---:|---:|---:|---:|
| default_cost (overall) | 48.6% | .314 | .793 | 2.01 | .31 | .71 | .172 |
| default_cost: source_gravity | **97.2%** | **.950** | **.945** | 1.17 | — | — | .022 |
| default_cost: target_drag | **0.0%** | **−.322** | .641 | 2.86 | — | — | .322 |
| mixed_cost (overall) | 48.6% | .379 | .787 | 1.88 | .39 | .40 | .107 |
| mixed_cost: source_gravity | **97.2%** | **.947** | **.945** | 1.17 | — | — | .026 |
| mixed_cost: target_drag | **0.0%** | **−.188** | .628 | 2.58 | — | — | .188 |

- **Selected policy helps on source, not shifted target:** source hidden pass `.945` vs base
  `.942`; target hidden pass `.641` default / `.628` mixed vs base `.633` (essentially flat), and
  **target success is 0/36 on every seed in both conditions** with negative target reward. The
  policy spends more interaction on target (attempts 2.86/2.58) than source (1.17) but does not
  close the physics law shift.
- **Mixed-cost references (3-seed mean):** selected reward `.379` beats cost-MLP FQI (`.319`),
  unconditioned NME FQI (`.202`), fixed ask-first (`.168`) and hint-first (`.165`), but trails
  reward-selected reference (`.395`), Q-average ensemble (`.411`) and **fixed stop (`.458`)**;
  default-cost selected `.314` trails Q-average (`.338`), fixed retry (`.382`) and fixed stop
  (`.458`) because failed target episodes accumulate cost. Hidden pass stays around `.787-.797`
  for every policy — interaction/retry changes success/reward, not the base learner's target
  generalization.
- **Honest limits:** two simple 4-D physics laws (gravity/drag), parameter-shift candidates,
  3 visible transitions, 12 hidden states, hand-crafted 12 tasks/domain/seed, and the
  cost-conditioned policy is transferred from generic interactive NME trajectories rather than
  trained on physics. The target gap may reflect both changed dynamics semantics and feature
  scale/rule-one-hot shift. Next: physics-specific representation/normalization, candidate
  visible-evidence features, physics-trained interaction policies, and harder two-body/rung-4
  transfer.

**Executable verification:** `scripts/eval_interactive_nme_physics_verifier_transfer.py` runs in
~15 s per seed on one CPU thread and writes
`results/interactive_nme_physics_verifier_transfer/summary_seed970000.json`,
`summary_seed971000.json`, `summary_seed972000.json` (plus default `summary.json` for 970000) and
run logs. `tests/test_physics_verifier_transfer.py` adds **5 test cases** covering labels derived
from `verify_physics`, hidden-state/param exclusion from features, exactly-one-candidate passing,
choice-pass execution, deterministic splits/shapes/validation, suite domain/rung layout, and
custom-domain summary hook; full suite **190 passed**.

---

### 5.69 Physics feature modes on fresh seeds: normalized kinematics narrows gravity→drag without saturating; candidate-visible evidence closes it but saturates

`nme/physics_verifier_transfer.py` now supports `feature_mode` (script flag `--feature-mode`)
alongside the default 32-D base features (kept unchanged as the meaningful benchmark):

- **`physics_normalized` (47-D):** base 32-D + for each of the 3 visible transitions, the
  normalized state delta `(Y_visible - X_visible)/2` (4) and the clipped speed-ratio change
  `||v_out||/||v_in|| - 1` (1) — 15 physics-kinematic features total. This exposes gravity's
  velocity change and drag's damping factor without touching hidden data.
- **`visible_evidence` (46-D):** base 32-D + per-candidate visible absolute-error summaries
  (4 output-coordinate MAEs, overall MAE, max absolute error = 6 each) + two candidate
  differences (MAE and max) = 14 features, computed only by evaluating both candidate
  hypotheses on the 3 visible transitions. Hidden states, true parameters and hidden verifier
  outputs never enter features in any mode.

**Fresh-seed validation (seeds 973000, 974000, 975000 — not used to design the features;
36 tasks per domain across 3 seeds, 12 tasks/domain/seed):**

| Mode | Domain | Dim | Base query acc | Verified tasks (>= .9) | Base hidden pass |
|---|---|---:|---:|---:|---:|
| base | source_gravity | 32 | .940 | 29/36 | .941 |
| base | target_drag | 32 | .628 | 0/36 | .638 |
| physics_normalized | source_gravity | 47 | .934 | 31/36 | .921 |
| physics_normalized | target_drag | 47 | **.810** | **14/36** | **.832** |
| visible_evidence | source_gravity | 46 | **1.000** | **36/36** | **1.000** |
| visible_evidence | target_drag | 46 | **1.000** | **36/36** | **1.000** |

**Selected cost-conditioned NME policy (3 fresh seeds; 72 pairs per condition):**

| Mode / condition | Success | Reward | Hidden pass | Attempts | Questions | Hints | Cost |
|---|---:|---:|---:|---:|---:|---:|---:|
| base / default | 47.2% | .247 | .805 | 2.39 | .53 | .86 | .225 |
| physics_normalized / default | **72.2%** | **.557** | **.898** | 2.08 | .51 | .57 | .165 |
| base / mixed | 43.1% | .287 | .796 | 2.11 | .44 | .51 | .144 |
| physics_normalized / mixed | **69.4%** | **.598** | **.883** | 1.82 | .40 | .32 | .096 |
| visible_evidence / default & mixed | **100%** | **1.000** | **1.000** | 1.00 | 0.00 | 0.00 | .000 |

**Selected policy by domain (fresh seeds):**

| Mode / condition | source success / reward / pass | target success / reward / pass |
|---|---|---|
| base / default | 91.7% / .828 / .954 | **2.8% / −.333 / .657** |
| physics_normalized / default | 88.9% / .814 / .937 | **55.6% / .300 / .860** |
| base / mixed | 86.1% / .786 / .944 | **0.0% / −.212 / .649** |
| physics_normalized / mixed | 86.1% / .817 / .924 | **52.8% / .379 / .842** |

- **Normalized kinematics narrows the gap substantially without saturating:** target base NME
  query accuracy rises `.628 → .810`, verified tasks `0/36 → 14/36`, hidden pass
  `.638 → .832`; selected target success rises `2.8% → 55.6%` (default) and `0% → 52.8%` (mixed)
  with target reward turning positive, while source stays comparable (`91.7% → 88.9%` default;
  `86.1% → 86.1%` mixed; hidden pass `.954 → .937`). It does **not** fully close the gap:
  target base accuracy remains 12.4 points below source, and target selected success is still
  ~53-56% with interactions actively used (attempts `1.82-2.08`, questions `.40-.51`, hints
  `.32-.57`; overall success `69.4-72.2%`).
- **Physics-normalized references (3 fresh seeds):** default selected reward `.557` ties
  cost-MLP FQI (`.557`) and beats unconditioned NME FQI (`.526`) and fixed ask/hint-first
  (`.526`), but trails Q-average ensemble (`.565`) and fixed stop (`.625`); cost-MLP has slightly
  higher success (`73.6%` vs `72.2%`). Mixed selected `.598` beats cost-MLP (`.588`) and
  unconditioned NME (`.532`) but trails Q-average (`.618`), reward-selected reference (`.631`)
  and fixed stop (`.625`); cost-MLP still edges success (`72.2%` vs `69.4%`). Selected beats
  fixed stop on success (`72.2%` vs `62.5%` default; `69.4%` vs `62.5%` mixed) while costing
  `.096-.165` reward below fixed stop's cost-free `.625`.
- **Candidate-visible evidence is a feature-representation ceiling:** it closes the source and
  target gap completely (36/36 verified, query 1.000 both domains) but every policy reaches
  `100%` success on the initial attempt with zero questions/hints/cost — the interaction
  controller is never exercised. Keep base 32-D as the meaningful transfer benchmark;
  `physics_normalized` is the first non-saturating feature mode that materially improves
  shifted target transfer; `visible_evidence` is an opt-in diagnostic only.

**Verification:** `tests/test_physics_verifier_transfer.py` now has 6 functions / **8 test cases**
covering expected 47-D normalized values (deltas + speed ratios), expected 46-D visible-evidence
values, hidden-field exclusion for all three modes, task/suite feature dimensions, and invalid
mode rejection. Fresh-seed summary/log files are in
`results/interactive_nme_physics_verifier_transfer_features/`; full suite **193 passed**.

---

### 5.70 Physics-specific interaction policy: modest locked reward win over transferred policies, but gravity→drag target gap remains

`scripts/train_interactive_nme_physics_policy.py` trains a physics-specific 18-D
cost/budget-conditioned ask/hint/retry/stop FQI policy from scratch on NME trajectories over
`physics_normalized` (47-D) gravity/drag suites and evaluates dev/locked metrics by executing
`verify_physics` on hidden states through `physics_choice_pass`:

- **Protocol:** train seeds `980000,981000,982000` (12 tasks/suite); dev suites `983000,984000`
  (12 tasks/suite, all tasks × all 4 cost regimes); locked suites `985000,986000` (12
  tasks/suite, never used for FQI or selection). Each train seed fits its NME base learners and
  collects 3 rounds × 300 env steps of 18-D transitions using the generic cost-MLP behavior
  policy + 20% random exploration (behavior only; FQI is fit from scratch: 30 iterations ×
  8 epochs, hidden 32). Per-regime selection over the two aggregated dev suites uses
  `mean_reward + .5 * success_rate` and routes on the observed 6-D cost context.
- **Base-learner context on locked seeds:** source gravity query accuracy `.901` (seed 985000)
  and `.911` (986000), verified `4/6` each; target drag query accuracy `.760` / `.714`,
  verified `1/6` / `0/6` (locked base mean source `.906` / 8/12 verified vs target `.737` /
  1/12 verified). Initial-success-only (`fixed_stop`) locked success is `37.5%` overall
  (`66.7%` source / `8.3%` target).
- **Training/dev behavior:** train seed `980000` collected 0% successful episodes across all
  three rounds (`89/94/91` episodes each) and its FQI policy collapsed to always-stop on dev
  (`45.8%` success = initial successes only, attempts `1.00`, cost `0`). Seeds `981000`/`982000`
  collected `53-57%` episode success and learned real interaction (`dev` success `.594`/`.583`,
  reward `.482`/`.494`, pass `.857`/`.862`, cost `.112`/`.089`). Dev selection routed
  `default → 981000`, `cheap_hints/expensive_hints/tight_budget → 982000`; physics Q-average
  dev ensemble: `58.3%` success / `.496` reward / `.858` pass / `.088` cost.

**Locked evaluation across both fresh locked seeds (24 tasks per condition):**

| Policy | Default succ | Default reward | Default pass | Default cost | Mixed succ | Mixed reward | Mixed pass | Mixed cost |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **physics_selected_per_regime** | 45.8% | **.290** | .842 | **.169** | 45.8% | **.348** | .847 | **.110** |
| physics_q_average_ensemble | 41.7% | .302 | .842 | .115 | 41.7% | .307 | .842 | .110 |
| transferred_selected_router (§5.61) | **50.0%** | .204 | **.861** | .296 | 45.8% | .270 | **.848** | .189 |
| cost_mlp_fqi_on_nme | 45.8% | .150 | .867 | .308 | 45.8% | .248 | .855 | .211 |
| unconditioned_nme_fqi | **50.0%** | .217 | .866 | .283 | **50.0%** | .218 | .864 | .282 |
| fixed_retry | 45.8% | .346 | .848 | .113 | 45.8% | .353 | .848 | .106 |
| fixed_stop | 37.5% | .375 | .834 | .000 | 37.5% | .375 | .834 | .000 |
| fixed_ask_first | 50.0% | .163 | .865 | .338 | 50.0% | .193 | .863 | .307 |

**Selected physics policy by domain:**

| Condition | source success / reward / pass / attempts | target success / reward / pass / attempts |
|---|---|---|
| default | 66.7% / .500 / .938 / 2.33 | **25.0% / .079 / .747 / 3.00** |
| mixed | 75.0% / .650 / .939 / 2.08 | **16.7% / .047 / .755 / 2.25** |

For comparison, the transferred generic selected router gets target `33.3% / −.058 / .788`
default and `25.0% / .039 / .760` mixed; fixed stop starts at target `8.3% / .083 / .738`.

- **Where physics training helps:** selected reward improves over the transferred generic
  selected router by **+.085 default / +.079 mixed** and over cost-MLP by **+.140 / +.101**
  while cutting cost (`.169` vs `.296`/`.308` default; `.110` vs `.189`/`.211` mixed); it also
  beats unconditioned NME FQI on reward. Target reward turns positive (`.079` default / `.047`
  mixed vs generic `−.058`/`.039`, cost-MLP `−.167`/`−.005`), and target success rises above
  initial-only `8.3%` to `25.0%`/`16.7%`.
- **Where it does not close the gap:** overall success remains `45.8%` (same as cost-MLP/fixed
  retry; below transferred/unconditioned `50.0%` default), and hidden-test pass is slightly
  lower than the transferred router (`.842` vs `.861` default; `.847` vs `.848` mixed). Target
  success `16.7-25.0%` and hidden pass `.747-.755` remain far below source `66.7-75.0%` /
  `.938-.939`. Fixed retry earns higher reward (`.346`/`.353`) and fixed stop `.375` because it
  pays zero cost; physics Q-average ensemble has slightly higher default reward `.302` at lower
  success `.417`. Interactions stay active (attempts `2.17-2.67`, questions `.33-.42`, hints
  `.25-.46`), so the policy is not saturating — it is limited by the target base learner
  (`~.71-.76` locked query accuracy) and sparse failed-trajectory training signal (one of three
  train seeds had zero successful behavior episodes).
- **Honest limits:** 3 train seeds, 2 dev suites, 2 locked suites, 12 tasks/suite, one behavior
  collector, small FQI, and the same hypothesis-selection physics domain (noisy/variance across
  seeds is visible in train seed 980000). Closing the gravity→drag gap needs stronger
  representation or label-efficient interaction training (e.g., partial visible evidence /
  feature ensembles / curriculum over failed tasks), not just another cost-policy fit.

**Executable verification:** `uv run python scripts/train_interactive_nme_physics_policy.py`
runs in ~93 s on one CPU thread and writes `results/interactive_nme_physics_policy/` (`summary.json`,
`selection.json`, `policy_model.pt`, per-seed policy weights, `run.log`). `tests/test_physics_policy.py`
adds 2 test cases for weighted verifier-summary aggregation/by-domain/by-regime merging and the
success-aware selection key; full suite **195 passed**.

---

### 5.71 Non-binary physics self-editing transfer with 64 tasks/domain and bootstrap CIs: gravity→drag transfers, static linear still wins smooth laws, bounce stays hard; infrastructure frozen

Review feedback flagged that the §5.68–§5.70 binary candidate-selection tasks mostly measured input-feature
engineering, that §5.70 lost to trivial fixed policies on an underpowered 24-task locked suite, and
that server-hardening/remote-memory milestones should be frozen until the ML core earns them. This
step responds directly:

- **Infrastructure freeze:** `nme/remote_memory.py`, `nme/server_security.py`, `nme/privacy.py` and
  their checks/tests are frozen; no server/memory work was done here. Prior results remain documented
  as reference-only, and further infra milestones are deferred until the self-editing core shows a
  clear, reproducible win over static baselines.
- **Non-binary self-editing task:** `nme/physics_self_edit_transfer.py` + `scripts/eval_physics_self_edit_transfer.py`
  evaluate NME's iterative `PhysicsMLP` edit loop instead of two pre-generated candidates:
  - The network starts at hidden width 1. The policy chooses `tune`, `neuron`, `neuron_2`, or
    `stop`; each edit trains weights on visible training transitions and is kept only if visible
    validation state-MSE improves (with explicit action/neuron/synapse cost).
  - Hidden evaluation executes formal `verify_physics` on held-out states; hidden states never
    influence edits or rewards. A task counts as solved only at hidden pass rate `>= .9`.
  - Domains: `source_gravity` (rung 1), `target_drag` (rung 2, smooth transfer), and
    `hard_bounce` (rung 3, nonsmooth non-saturating target). **64 tasks per domain** (192 total),
    with identical task/init/action seeds paired across policies.
- **Policies compared:** `nme_source_controller` = NME physics controller trained on source
  gravity (rung 1) and transferred unchanged; `nme_target_controller` = existing rung-trained drag
  or bounce controller as upper reference; `fixed_tune`, `fixed_neuron_2`, `hand_rule`, and a
  closed-form **static linear** affine `X→Y` fit on visible train transitions (zero edits/cost).
- **Bootstrap CIs:** every metric is a task-resampled 95% percentile interval (2000 samples);
  source-vs-baseline comparisons use paired bootstrap difference CIs over identical tasks.

**Full 64-task results (mean [95% CI]; 2000 bootstrap resamples):**

| Domain | Policy | Hidden pass | Success (>=.9) | Test MSE | Cost | Width |
|---|---|---|---:|---:|---:|---:|
| source_gravity | nme_source_controller | .958 [.914,.989] | .969 [.922,1.000] | .00233 | .363 | 4.09 |
| | fixed_tune | .001 [.000,.001] | .000 | .06607 | .160 | 1.00 |
| | fixed_neuron_2 | .986 [.982,.989] | 1.000 | .00005 | 1.520 | 10.66 |
| | hand_rule | .504 [.405,.607] | .391 [.281,.500] | .00714 | .354 | 3.97 |
| | static_linear | **1.000 [1.000,1.000]** | 1.000 | **.00000** | **.000** | 0.00 |
| target_drag | nme_source_controller | .981 [.977,.984] | 1.000 | .00011 | .451 | 4.92 |
| | fixed_tune | .000 | .000 | .14647 | .160 | 1.00 |
| | fixed_neuron_2 | .979 [.975,.983] | 1.000 | .00011 | 1.520 | 11.25 |
| | hand_rule | .893 [.854,.927] | .750 [.641,.844] | .00057 | .384 | 5.00 |
| | nme_target_controller | .951 [.904,.981] | .969 [.922,1.000] | .00165 | .361 | 3.95 |
| | static_linear | **1.000 [1.000,1.000]** | 1.000 | **.00000** | **.000** | 0.00 |
| hard_bounce | nme_source_controller | .264 [.215,.316] | .000 | .07523 | .638 | 4.92 |
| | fixed_tune | .000 | .000 | .51650 | .160 | 1.00 |
| | fixed_neuron_2 | **.433 [.372,.493]** | .000 | .07998 | 1.520 | 9.00 |
| | hand_rule | .411 [.351,.474] | .000 | .07951 | 1.326 | 8.62 |
| | nme_target_controller | .219 [.176,.264] | .000 | .07830 | .510 | 4.64 |
| | static_linear | .105 [.082,.132] | .000 | .07170 | .000 | 0.00 |

**Paired source-controller differences (95% CI):**
- **Gravity (source):** beats fixed tune on pass `+.957 [.913,.988]` and hand rule
  `+.454 [.336,.567]`; vs fixed neuron-2 pass difference `−.028 [−.073,.003]` (not
  distinguishable) while saving cost `−1.157 [−1.172,−1.141]` and width `−6.56 [−7.16,−5.98]`.
  It **loses to static linear** on pass `−.042 [−.087,−.011]` and MSE `+.0023 [.0001,.0060]`
  while paying `.363` cost.
- **Target drag:** source-gravity controller transfers with pass `.981` vs `.958` on source
  (and beats the drag-trained controller by `+.030 [−.0002,.075]` on pass and `−.0015` MSE);
  it matches fixed neuron-2 pass (`+.0015 [−.0031,.0064]`) at cost `−1.069 [−1.108,−1.028]` and
  width `−6.33 [−6.97,−5.70]`, beats hand rule on pass `+.088 [.055,.126]`, but still loses to
  static linear on pass `−.019 [−.023,−.016]` and cost `.451`. **The gravity→drag cliff from the
  binary candidate benchmark does not appear when NME directly edits its weights.**
- **Hard bounce (non-saturating):** source controller beats fixed tune (`+.264 [.215,.313]`)
  and static linear on pass (`+.159 [.118,.203]`, though static linear MSE is slightly lower),
  but loses to fixed neuron-2 (`−.169 [−.234,−.103]`) and hand rule (`−.147 [−.215,−.085]`) on
  pass while costing less; it also edges the bounce-trained controller on pass
  (`+.045 [.001,.089]`). No policy reaches even 1/64 solved tasks at the `.9` threshold; best
  mean pass is `.433`.

- **Honest read:** the non-binary self-editing formulation removes the feature-engineering cliff
  for smooth gravity→drag transfer, and NME's source controller is a cost/width-efficient editor
  relative to fixed growth policies. However, it **does not beat a trivial closed-form static
  linear fit** on the smooth laws (which are affine in these rungs), and it **does not solve the
  nonsmooth bounce target**. Thus the ML core still has not earned infrastructure investment;
  the next work should stay on self-editing quality — nonlinear/non-smooth domains, representations
  or hybrid adapters where static linear fails, and clear wins over static baselines with
  task-bootstrap CIs and large suites.
- **Audit hooks:** `tests/test_physics_self_edit_transfer.py` adds 4 test cases for controller
  loading/task determinism, zero-cost static-linear physics solving, self-edit rollout/edit-count
  accounting, and bootstrap/paired comparison semantics. Full suite **199 passed**.

**Executable verification:** `uv run python scripts/eval_physics_self_edit_transfer.py` runs in
~72 s on one CPU thread and writes `results/physics_self_edit_transfer/summary.json` + `run.log`.

### 5.72 Verifier-aligned bounce gate, calibrated growth costs, and static fixed-width MLP baseline: learned controller reaches width 8.6 and beats static MLPs (+.22 pass)

Following the §5.71 review (MSE misalignment on bounce, under-growing learned controllers, and static
linear as only a floor), this step keeps the infrastructure freeze and fixes the bounce edit-loop
signal, growth-cost calibration, and neural baselines:

- **Verifier-aligned bounce gate (`nme/physics_nme.py`):** `PhysicsConfig.gate_objective` now
  supports `"mse"` (default, unchanged), `"contact_verifier"`, and `"verifier_aligned"`.
  - `"verifier_aligned"` (used for the final bounce run) is a dense visible-validation surrogate for
    rung-3 bounce: per-sample L-infinity position/velocity errors (matching `verify_physics`'s
    max-coordinate residual), a squared hinge above the `.04` tolerance (weight 4), box-overflow
    penalty (weight 2), and speed-preservation penalty (weight 1). Smooth rungs keep their original
    MSE objective.
  - `"contact_verifier"` remains available as a visible wall-contact mask + box/speed penalty
    variant; contact rows are only ~3% of validation states, so the rare-subset term was noisy and
    the dense `verifier_aligned` surrogate was selected instead.
  - Visible validation/train states and labels are the only inputs; hidden test states are still
    used solely for final `verify_physics` evaluation. Optional contact-weighted training loss is
    disabled by default (`contact_train_weight=0`).
- **Rejected-edit reward fix:** a rolled-back edit in `apply_physics_edit` now yields reward
  `-edit_cost` (realized utility change zero) instead of carrying a clipped negative reward from
  the discarded candidate weights; this removes an unintended conservative-growth bias.
- **Calibrated growth costs:** bounce controller config uses `action_cost=.005`,
  `neuron_cost=.005`, `synapse_cost=.0005` (vs defaults `.02/.04/.005`), cutting the 4-D
  `neuron_2` edit cost from `.19` to `.024` (~7.9× cheaper); `reward_scale=5`, `reward_clip=10`
  for verifier-aligned training.
- **Static fixed-width MLP baseline:** `nme/physics_self_edit_transfer.py` adds
  `evaluate_static_mlp_task` (widths 8 and 10, 480 direct Adam steps matching the 8-step ×
  60-inner-step edit budget, same per-task init seeds, zero editing/cost) and records `n_params`
  and `adam_steps` for every policy alongside `static_linear`.
- **Contact-aware learned controller:** `scripts/train_physics_bounce_contact_controller.py`
  collects 480 trajectories from `PhysicsHeuristicPolicy` under the verifier-aligned bounce gate
  over 60 tasks (teacher width 8.80, pass `.459`, actions `neuron_2` `.981`/tune `.019`) and
  trains a QNetwork edit controller by 400 supervised imitation steps (batch 64, hidden 32,
  final accuracy `.986`), saved as `contact_controller.npz`.

**Hard bounce — 64 tasks, mean [95% bootstrap CI], paired seeds across all policies:**

| Policy | Hidden pass | Test MSE | Cost | Width | Params |
|---|---:|---:|---:|---:|---:|
| **nme_bounce_contact_controller (new learned)** | **.405 [.339,.470]** | .08011 | .192 | **8.56** | 81.06 |
| fixed_neuron_2 | .405 [.343,.470] | .08011 | .192 | 8.56 | 81.06 |
| hand_rule | .405 [.342,.471] | .08011 | .192 | 8.56 | 81.06 |
| nme_source_controller (old gate/cost) | .143 [.114,.175] | .08664 | .074 | 4.14 | 41.27 |
| nme_target_controller (old gate/cost) | .181 [.142,.223] | .07646 | .077 | 4.27 | 42.39 |
| static_linear | .105 [.082,.132] | **.07170** | .000 | 0.00 | 20 |
| static_mlp_w8 (480 Adam steps) | .187 [.149,.227] | .07975 | .000 | 8.00 | 76 |
| static_mlp_w10 (480 Adam steps) | .150 [.114,.193] | .08180 | .000 | 10.00 | 94 |
| fixed_tune | .000 [.000,.000] | .52029 | .040 | 1.00 | 13 |

- **Under-growing learned controllers fixed:** the new controller reaches mean width **8.56**
  (within the 8–12 target) and params 81.06, versus 4.14 / 4.27 for the old source/target
  controllers under the new gate. It matches the aggressive fixed-growth heuristic/hand rule
  exactly on the locked suite (paired differences all 0, CIs `[0,0]`), i.e. it reaches their
  behavior but does not surpass the scripted growth teacher.
- **Clear win over static baselines on bounce (non-saturating; 0/64 solved at `.9`):**
  - vs `static_linear`: hidden pass `+.299 [.238,.362]`, test MSE `+.0084 [.0035,.0141]`,
    cost `+.192`, width `+8.56`.
  - vs `static_mlp_w8`: hidden pass `+.217 [.147,.285]`, test MSE `+.0004 [−.0042,.0057]`,
    cost `+.192`, width `+.56 [−.22,1.38]`.
  - vs `static_mlp_w10`: hidden pass `+.254 [.194,.316]`, test MSE `−.0017 [−.0068,.0038]`,
    cost `+.192`, width `−1.44 [−2.19,−.69]`.
  - vs old source controller: pass `+.261 [.196,.330]`, cost `+.118`, width `+4.42`;
    vs old target controller: pass `+.224 [.153,.292]`, cost `+.115`, width `+4.30`.
- **MSE alignment read:** the static fixed-width MLPs have similar/better raw test MSE than the
  new controller (`.07975`/`.08180` vs `.08011`) and static linear has the lowest MSE (`.07170`),
  yet the verifier-aligned edit gate produces ~2–4× higher hidden pass rate (`0.405` vs
  `.105`–`.187`). Raw MSE averages across the wall discontinuity; the verifier-aligned pass metric
  rewards piecewise boundary/invariant correctness. Bounce still has zero tasks solved at the
  strict `.90` threshold, so it remains a genuinely non-saturating task.
- **Gravity/drag sanity checks (unchanged objective, cheaper calibrated costs):** `static_linear`
  still wins both affine rungs (1.000 pass, zero cost); `static_mlp_w8` gets `.981` gravity /
  `.960` drag; source gravity controller gets `.958` / `.981` pass at cost `.054` / `.065` and
  width 4.09 / 4.92. Smooth rungs remain sanity checks only.
- **Honest limits:** one bounce controller (teacher-distilled; cost config is calibrated but the
  controller is imitation-trained rather than RL-optimized for cost), 64 tasks with paired
  bootstrap CIs, 480 static MLP Adam steps at widths 8/10, and no full `.9` bounce solve yet.
  The learned controller ties fixed growth at lower cost than default costs but does not beat that
  heuristic; further gains need better architectures/representations or edit-policy training beyond
  imitation.

**Executable verification:** `tests/test_physics_self_edit_transfer.py` now has **6 test cases**
covering controller loading/determinism, zero-cost static-linear physics solving, static fixed-width
MLP baseline accounting, rejected-edit reward consistency, verifier-aligned objective behavior,
and bootstrap/paired comparison semantics. Full suite **201 passed**. Reproduce with
`uv run python scripts/train_physics_bounce_contact_controller.py` (~7 s) followed by
`uv run python scripts/eval_physics_self_edit_transfer.py --gate-objective verifier_aligned
--contact-weight 4 --bound-weight 2 --speed-weight 1 --action-cost .005 --synapse-cost .0005
--neuron-cost .005 --reward-scale 5 --reward-clip 10 --bounce-controller
results/physics_self_edit_transfer/contact_controller.npz --out
results/physics_self_edit_transfer/verifier_aligned_summary.json` (~133 s one CPU thread).
Old §5.71 default-MSE outputs remain `summary.json` / `run.log`.

