# NME-small experiment log

Every experiment, newest at the end. [README.md](../README.md) keeps only the short status table;
new experiments are added here.

- [Part 1](#part-1-14b-hybrid-backbone-milestones-from-the-parent-repository): the 14B hybrid-backbone milestones from the
  parent research repository (§5.73-§5.79, resource use, reproduction commands, limits and roadmap).
- [Part 2](#part-2-nme-small-results-sections-1-7): NME-small sections 1-7, previously in this repository's README,
  plus its driver-flag reference and the open gaps as they stood before v0.3.
- [Part 3](#part-3-v03-the-stacking-tax-and-the-fix): v0.3, the stage-stacking ablation, the fix it points to and the
  [flags added in v0.3](#flags-added-in-v03).
- [Part 4](#part-4-qwen25-coder-7b-instruct-a-mechanism-bake-off): the Qwen2.5-Coder-7B-Instruct mechanism
  bake-off: the 100%-context doc-following guard, the frozen 7B baseline, routed LoRA on 7B, KV-cache
  cartridges, the stacking tax of summed LoRA blocks (step 3, stopped before the sparse runs), a renamed API as
  stage C (step 4) and the [flags added in v0.4](#flags-added-in-v04).
- [Part 5](#part-5-v05-cartridges-next-to-their-document-and-next-to-each-other): v0.5, a gate for prompts that already
  show the document, and two cartridges in one prompt without a router.
- [Part 6](#part-6-v06-tasks-that-need-both-apis): v0.6, tasks that need both APIs in one function, scored with the saved
  cartridges, why joining separately encoded documents costs checks, and how far cartridges can be built apart.

The prototype, game ladder and infrastructure history (parent introduction to §5.72) is in
[ARCHIVE.md](ARCHIVE.md).

---

# Part 1: 14B hybrid-backbone milestones from the parent repository

> Lines 5,154-6,229 of the parent repository's README
> ([xndbogdan/nme](https://github.com/xndbogdan/nme) at `6cfa0f6`), unchanged except that the
> absolute home-directory path is written as `~/`. Paths and commands refer to the parent
> repository. NME-small carries the hybrid-backbone code forward (`nme/hybrid_backbone.py`,
> `nme/hybrid_nme.py`, `nme/idle_sleep.py` and the repo-API drivers), but not the prototype
> scripts that §7 lists.

### 5.73 Frozen 4-bit LLM hybrid backbone + hot-swappable NME LoRA adapters on real pytest bug-fix: dense 14B beats 7B MoE on quality and speed, retrieval/retry dominates, NME gates promote valid edits and reject regressions

This milestone pivots the self-editing core from toy physics to a **local frozen 4-bit LLM backbone with hot-swappable NME LoRA adapters**, while keeping the infrastructure freeze (`remote_memory.py`, `server_security.py`, `privacy.py` untouched). All gates and final scores come from a **real `pytest` subprocess** (exit code plus per-test JUnit XML outcomes), not binary candidate selection.

- **Frozen backbone + adapter primitives (`nme/hybrid_backbone.py`):**
  - `HybridLlmBackbone.load` loads a local 4-bit NF4 (double-quant, fp16 compute) model with bitsandbytes (`USE_HUB_KERNELS=NO`, allocator-warmup patch) and wraps matching linear projections in `LoraLinearWrapper` (`y = base(x) + (alpha/rank)·B·A·x`; base frozen, fp32 adapters).
  - **Exact function-preserving `grow_rank`:** new `A` rows are Kaiming-initialized, new `B` columns are zero, and old `B` columns are scaled by `new_rank/old_rank` to cancel the `alpha/rank` change (verified to preserve outputs on random inputs and on the model).
  - **`prune_rank` (sleep consolidation):** drops the lowest-importance components by `||A_i||·||B_i||` with the same scale correction.
  - **Snapshot / rollback / hot-swap / save-load:** `AdapterState` holds CPU tensors for all layers; `adapter_bank` + `activate_adapter` hot-swap, `load_adapter_state` restores a snapshot.
  - **`tune`:** AdamW gradient steps on active adapter only, completion-only cross-entropy on `(prompt, completion)` pairs, **retention replay** (weight `.2`) and optional **anchor L2 penalty** (weight `.01`) to the pre-edit snapshot, gradient clipping.
  - **`generate`:** batched greedy decoding with left padding, optional stop-on-closed-code-fence criterion; `score_examples` measures token NLL; `vram_report` tracks allocated/reserved/peak and free GPU memory.
  - **Custom 4-bit fused MoE experts (`Quantized4BitFusedExperts`):** OLMoE's experts are 3-D fused `nn.Parameter` tensors that bitsandbytes `from_pretrained` cannot quantize and its CPU-offload path fails on meta tensors; the wrapper loads on CPU, quantizes per-expert blocks to NF4 on-device, dequantizes in `forward`, and attaches LoRA only to shared attention projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`).
- **Real pytest bug-fix benchmark (`nme/hybrid_bugfix.py`):**
  - 8 Python bug-fix families: `clamp_value`, `merge_intervals`, `parse_duration`, `rle_encode`, `rotate_list`, `word_counts`, `eval_rpn`, `flatten_dict`.
  - Splits: train / dev / probation / locked = 8 each (one task per family per split) from disjoint seeds; **function names are unique per split** (`*_train_000`, `*_dev_000`, `*_probation_000`, `*_locked_000`), preventing the earlier same-name leakage.
  - `RealPytestVerifier` writes `solution.py` + tests, runs `python -m pytest -q --junitxml=...` in a subprocess with timeout, and parses per-test outcomes; hidden tests (30 checks total: 4+4+4+3+4+3+5+3) are never shown in prompts or training pairs. Visible tests are the only test code in prompts; dev/probation/locked gate decisions use hidden tests independently.
  - `extract_code_from_response` uses `ast` to pick only the requested function plus imports (tolerates unclosed code fences from truncation); `make_retention_examples` provides 12 general Python/HTTP/git Q&A completion pairs as a small general-capability probe.
- **NME adapter edit loop + gates (`nme/hybrid_nme.py`):**
  - `AdapterNmeController` sequences `tune → grow_rank → tune → prune_rank → stop`; if a tune edit is rejected it retries one tune, then either grows or stops; rejected retry stops the stream.
  - `edit_gate` on 8 dev tasks with hidden-test task scores: tune requires **strict** `mean_delta > 0` and paired-bootstrap `ci_low ≥ -edit_margin` (`.05`); `grow_rank`/`prune_rank` use `non_inferior` (`mean_delta ≥ -margin`, `ci_low ≥ -margin`). Retention loss may not rise by more than `retention_tolerance` (`.05`).
  - `promotion_gate` runs a larger paired bootstrap over **dev + probation (16 tasks)** with non-inferiority margin `.05` before promotion; failures roll back to the prior active snapshot (never below it); 2000 bootstrap resamples throughout.
- **Controlled protocol:** 4-bit NF4 base, attention-only LoRA targets (`q/k/v/o`) for the matched dense-vs-MoE comparison; rank 2 initial → max 4 → min 1, alpha 8, lr `5e-4`, 4 tune steps per tune edit, 8 static LoRA steps (compute-matched to two 4-step tune attempts), batch 1 tuning, 12 retention examples weight `.2`, anchor `.01`, greedy generation batch 4, `max_seq_len=1024`, `max_new_tokens=176` for Qwen (longest reference completion 159 tokens) and `224` for OLMoE (longest reference completion 203), suite seed `12000`.

**Matched attention-only runs — locked 8 tasks (hidden pytest; mean score = fraction of hidden checks passed; retention loss lower is better):**

| Stage | Dense Qwen2.5-Coder-14B pass / score / checks / ret | MoE OLMoE-1B-7B pass / score / checks / ret |
|---|---|---|
| Frozen zero-shot | 37.5% / .773 / .767 / 2.132 | 0.0% / .327 / .333 / 3.592 |
| Frozen + retrieval/retry | **87.5% / .938 / .933** / 2.132 (1.00 attempts) | 0.0% / .000 / .000 / 3.592 (2.00 attempts) |
| Static LoRA (rank 4, 8 steps) | 37.5% / .773 / .767 / 1.065 | 0.0% / .265 / .296 / 1.326 |
| NME adapter stream | 37.5% / .773 / .767 / 2.132 (2 rejections, 0 promotions, rank 2, final v0) | **12.5% / .358 / .367** / 2.696 (2/2 promotions, 100% survival, 2 rejections, rank 4) |

- **Model load / VRAM / generation:** Qwen2.5-Coder-14B: 163.2 s load, 10.02 GB allocated (10.05 GB reserved), 192 attention wrappers, 3.15M adapter params at rank 2 (6.29M at rank 4), gen 45.3 s (frozen) / 138.7 s (retrieval sequential) for 8 tasks; peak 10.63 GB. OLMoE-1B-7B: 12.4 s load, 4.28 GB allocated (4.43 GB reserved), 64 wrappers, 0.52M params rank 2 (1.05M rank 4), gen 94.0 s / 287.5 s, peak 4.66 GB. Card total 17.10 GB.
- **Dense is better on every stage and faster:** paired dense−MoE deltas on the shared locked tasks: frozen score `+.446 [+.319,+.623]`, checks `+.433 [+.267,+.600]`; retrieval score `+.938 [+.812,1.000]`, checks `+.933 [+.833,1.000]`; static score `+.508 [+.321,+.719]`, checks `+.500 [+.333,+.667]`; NME score `+.415 [+.240,+.613]`, checks `+.400 [+.233,+.567]`. Dense generates 2.1–3.1× faster despite 14.77B dense vs 6.9B total / 1.3B active MoE because the custom 4-bit fused-expert dequant path dominates OLMoE latency on ROCm; MoE only wins on VRAM (4.28 vs 10.02 GB) and load time (12 s vs 163 s).
- **Retrieval/retry vs frozen (dense):** task pass `+.500 [+.125,+.875]`, task score `+.165 [+.042,+.281]`, checks `+.167 [+.033,+.300]`; 4 of 5 partial/failed families flipped to 100% from one in-context same-family buggy→fixed example, `attempts=1.00` (no visible-test retry needed). Only `parse_duration` stayed at `.5` (invalid-input hidden checks). Retrieval costs 3.1× generation wall time (45.3→138.7 s) and is not an adapter; NME/static adapters keep generation at ~42–44 s.
- **Why dense NME promoted nothing in the matched run:** 4-step attention-only tuning lowered train loss (`.325→.275`/`.296`) and retention loss (2.132→1.742/1.602) but changed **zero** dev hidden-test outcomes (`mean_delta=0.0`, CI `[0,0]`), so `edit_gate` rejected both tune attempts (`no_verifier_improvement`) and the stream stopped at `v0`. Static 8-step attention-only LoRA likewise left locked outcomes identical to frozen (two code strings changed, no check flipped), while lowering train loss `.325→.232` (26 s, 12.04 GB tune peak). Retention loss fell (`-1.067`), not rose: completion-only tuning on code+Q&A targets improves chat-answer/EOS formatting on this small probe, so no forgetting signal appeared.
- **MoE NME edit trace (gate working as intended):**
  - step 0 tune 4 steps: dev mean `+.03125`, CI `[-.0625,+.125]` → rejected (`bootstrap_lower<-.050`; retention `-.948`).
  - step 1 retry tune 4 steps: dev mean `+.03125`, CI `[0,+.09375]` → accepted strict; promotion over 16 tasks `+.03125 [0,+.078]` → promoted `v_2_tune`.
  - step 2 `grow_rank` +2: dev delta 0 `[0,0]`, promotion 0 `[0,0]` → promoted `v_3_grow_rank` (rank 4, 1.05M params).
  - step 3 tune 4 steps at rank 4: dev mean `+.0208`, CI `[-.240,+.344]` → rejected (`bootstrap_lower<-.050`; retention `-.767`) and rolled back to `v_3_grow_rank`; step 4 `stop`. Locked: `clamp_value` went `.75→1.0` (the one pass), total score `.327→.358` (`+.031 [0,+.094]`, CI includes 0; pass `+.125 [0,+.375]`), retention `3.592→2.696`; stream wall 1072.5 s (vs 97.4 s locked eval alone), final adapter never rolled back to v0.
  - Static LoRA on MoE **regressed** locked score `.327→.265` (e.g. emitted `clamp_value_locked` without the requested `_000` suffix, breaking import) — the ungated baseline shows why edit gating matters on a fragile model; NME final beat static by score `+.094 [-.063,+.375]` / checks `+.10 [-.033,+.267]` (CIs include 0).
- **MoE retrieval failure read:** with the retrieved same-family example, OLMoE copies the example's function name or import (`def clamp_value_train_000(...)`, `from solution import merge_intervals_train_001`) instead of the requested locked name, so every hidden pytest file fails at import (`0` checks, score `0.0`, 2 attempts); this is an in-context instruction-following failure of the 1.3B-active MoE, not a verifier bug.
- **Strong dense follow-up (full-linear LoRA targets `q/k/v/o + gate/up/down`, lr `1e-3`, 8 steps/tune edit, 16 static steps, rank 2→4):**
  - 336 wrappers, 8.60M adapter params at rank 2 (17.20M at rank 4), 189 s load, 10.04 GB allocated; tune peak 12.12–12.31 GB; total run 1137 s.
  - **Static LoRA:** locked pass **75.0%**, score **.887**, checks **.867**; train loss `.325→.061`, retention `2.132→.352` (`-1.780`), 51.9 s train, 12.22 GB train peak; fixed `rotate_list`, `word_counts`, `flatten_dict`; still fails `parse_duration` (invalid inputs) and `eval_rpn` (division-by-zero/malformed). Paired vs frozen: pass `+.375 [0,+.75]`, score `+.115 [+.031,+.229]`, checks `+.10 [0,+.233]`.
  - **NME stream:** step 0 tune 8 steps at rank 2 → dev mean `+.1146 [+.03125,+.21875]`, retention `-1.686` → accepted; promotion 16 tasks `+.1146 [+.0417,+.1875]` → promoted `v_1_tune`. Step 1 `grow_rank` +2 → function-preserving dev/promotion delta 0 → promoted `v_2_grow_rank` (rank 4, 17.2M params). Step 2 tune 8 steps at rank 4 lowered train loss `.158→.140` and retention `.446→.193` but **regressed dev verifier score by `-.156`** (`ci [-.406,0]`) → rejected and rolled back (overfitting/behavior regression caught); step 3 `stop`. 2/2 promotions survived (100%), 1 edit rejection, final active `v_2_grow_rank`, never rolled back to v0.
  - **NME locked:** pass **75.0%**, score **.887**, checks **.867**, retention **.446** (`-1.686`), gen 61.2 s, peak 10.77 GB; identical locked checks to static LoRA (all paired deltas `0.0`), reaching the same score with 8 tune steps at rank 2 plus zero-init growth instead of 16 static rank-4 steps. NME vs frozen: pass `+.375 [0,+.75]`, score `+.115 [0,+.229]`, checks `+.10 [0,+.233]`. Retention/retrieval still slightly ahead: NME vs retrieval/retry score `-.05 [-.15,0]`, checks `-.067 [-.167,0]`, pass `-.125 [-.375,0]`; retrieval costs 185 s generation (3× slower) vs NME 61 s.
  - Stream wall 570.7 s (incl. locked eval 65.1 s, baseline dev+probation evals, gate/promotion evals for two accepted edits and one rejected tune); static train+locked eval ~116 s. The ~5× overhead is the price of real-pytest gate/probation verification, which prevented promoting the regressing second tune.
- **Retention read:** retention NLL fell in every trained adapter (dense attention `2.132→1.065`, dense full-linear static `.352` / NME `.446`, MoE static `1.326` / NME `2.696`), so the retention-tolerance gate never bound; all probes improved on this 12-item chat-answer set. This is a narrow probe, not a broad capability-retention claim.
- **Honest limits:** one suite seed (`12000`) with 8 locked tasks / 30 hidden checks per backbone (bootstrap CIs reflect that small size and often touch 0); 8 train tasks (one per family); the matched dense-vs-MoE comparison uses attention-only LoRA and a 4-step tune budget (the full-linear dense follow-up is a separate config, not run on MoE); MoE retrieval failure is partly a function-name-copying instruction issue; retention uses 12 short Q&A pairs; only two model families (dense 14B Qwen2.5-Coder, MoE 7B OLMoE) on one ROCm card; adapter `.pt` snapshots are gitignored (summaries + logs committed). The headline win is that the verifier-gated NME stream works end-to-end on a real 4-bit 14B local model (valid edit promoted, rank growth function-preserving, overfit edit rejected, no rollback to v0, no retention loss), not that it beats in-context retrieval on this family-structured benchmark.

**Executable verification:** new tests `tests/test_hybrid_backbone.py` (wrapper invariance/growth/prune/swap/save-load), `tests/test_hybrid_bugfix.py` (reference passes and buggy fails real pytest, visible/hidden separation, split-unique function names, extractor/retention), `tests/test_hybrid_nme.py` (controller action sequence/retry, edit/promotion bootstrap gates), `tests/test_hybrid_experiment_helpers.py` (check-vector alignment under collection errors, dense/MoE presets). Full suite **209 passed** (`OPENBLAS_NUM_THREADS=1 uv run pytest -q`, ~36 s CPU). Reproduce (after the optional GPU/hybrid deps below and local model downloads):

```bash
.venv/bin/hf download Qwen/Qwen2.5-Coder-14B-Instruct
.venv/bin/hf download allenai/OLMoE-1B-7B-0924-Instruct
PYTORCH_ALLOC_CONF=expandable_segments:True OPENBLAS_NUM_THREADS=1 uv run python scripts/hybrid_llm_nme_experiment.py \
  --preset dense --model-id Qwen/Qwen2.5-Coder-14B-Instruct --dev-tasks 8 --probation-tasks 8 \
  --max-seq-len 1024 --max-new-tokens 176 --out results/hybrid_llm_nme/qwen25_coder_14b/summary.json
PYTORCH_ALLOC_CONF=expandable_segments:True OPENBLAS_NUM_THREADS=1 uv run python scripts/hybrid_llm_nme_experiment.py \
  --preset moe --model-id allenai/OLMoE-1B-7B-0924-Instruct --dev-tasks 8 --probation-tasks 8 \
  --max-seq-len 1024 --max-new-tokens 224 --out results/hybrid_llm_nme/olmoe_1b_7b/summary.json
uv run python scripts/compare_hybrid_backbones.py \
  --dense results/hybrid_llm_nme/qwen25_coder_14b/summary.json \
  --moe results/hybrid_llm_nme/olmoe_1b_7b/summary.json \
  --out results/hybrid_llm_nme/architecture_comparison.json
# strong dense follow-up (full-linear targets, lr 1e-3, 8 tune steps, 16 static steps):
PYTORCH_ALLOC_CONF=expandable_segments:True OPENBLAS_NUM_THREADS=1 uv run python scripts/hybrid_llm_nme_experiment.py \
  --preset dense --model-id Qwen/Qwen2.5-Coder-14B-Instruct \
  --target-modules q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj \
  --lr 1e-3 --tune-steps 8 --static-steps 16 --dev-tasks 8 --probation-tasks 8 \
  --max-seq-len 1024 --max-new-tokens 176 \
  --out results/hybrid_llm_nme/qwen25_coder_14b_fulllinear/summary.json
```

Runs take ~703 s (dense attention-only), ~1681 s (MoE attention-only), and ~1137 s (dense full-linear) on the RX 9070 XT with the whole GPU free; the 4-bit base keeps peak process VRAM at 12.3 GB or below.


---

### 5.74 Dense Qwen2.5-Coder-14B continual sleep distillation on a 4-stage pytest stream: audited retention, positive BWT, gated tune/grow/prune beat static LoRA and approach retrieval

This milestone is **dense-only** (`Qwen/Qwen2.5-Coder-14B-Instruct`; OLMoE dropped) and keeps `remote_memory.py`, `server_security.py`, `privacy.py` frozen. It replaces the single-stage 8-task suite with a harder 4-stage continual benchmark where sequential static LoRA genuinely forgets, fixes the retention audit, and makes retrieval-verified sleep distillation work end-to-end through strict real-pytest gates.

- **Benchmark v2 (`nme/hybrid_continual.py`):**
  - 8 Python bug-fix families grouped into **4 sequential stages (A→B→C→D)**: A numeric/intervals (`clamp_value`, `merge_intervals`), B text parsing (`parse_duration`, `rle_encode`), C sequences/words (`rotate_list`, `word_counts`), D expressions/nested (`eval_rpn`, `flatten_dict`).
  - 5 independent bug sites per family; tasks use non-zero 5-bit bug masks. Split masks are disjoint: train `(1, 2)`, dev `(4, 8)`, probation `(16, 3)`, **locked `(5, 10, 20, 12)`** (every locked task is an unseen two-bug combination). Splits are **16 train / 16 dev / 16 probation / 32 locked** (80 tasks total), function names are unique per split, and every score is real `pytest` (184 hidden checks on locked; all 80 reference solutions pass visible+hidden, all buggy train/dev/probation fail visible and all 32 locked buggy variants fail hidden). Prompts show visible tests only; locked hidden tests are never in prompts or tuning pairs.
  - **Audited retention (`nme/hybrid_retention.py`):** a **48-item, 4-domain multiple-choice capability probe** (12 items/domain, balanced answers; scored by teacher-forced letter NLL and accuracy; never trained on), a disjoint **12-item open-ended held-out QA probe** (never trained on; NLL guard `.15`), and the old 12-item replay bank reported separately (it *is* trained on, so its loss is audit-only and is never used for capability gating). Primary metric is `capability_error = 1 - accuracy` with tolerance `3/48 = .0625`; `capability_correct_nll` is a secondary guard. This fixes the §5.73 retention flaw: the old "retention" probe was also the training replay bank, so its `2.132→0.446` drop measured fitting trained-on answers, not general capability.
- **NME sleep-distillation protocol (dense 14B, full-linear LoRA targets `q/k/v/o + gate/up/down`, 336 wrappers, rank 2 → max 4, alpha 8, lr `1e-3`, 8 steps per tune, batch 1, anchor `.01`):**
  - Each stage's 4 stream tasks are solved during the "day" with warm-memory retrieval/retry (`update_memory=True`, real visible pytest, max 2 attempts); only solutions that pass real visible pytest become sleep targets. Hidden stream results are measured but never used for training or gating.
  - **Tune edit fix:** task pairs are the **current stage's** verified solutions; retention replay is the audited 12-item QA bank **plus all previous stages' verified code pairs**, weight `.2`, anchored to the pre-edit snapshot. (The earlier flat run tuned on all cumulative pairs, so new-stage signal was diluted and old-stage fidelity was fragile.)
  - **Stage-split edit gate:** a tune must **strictly improve hidden pytest checks on the current stage's dev tasks** (paired bootstrap over 2000 resamples, `mean_delta > 0`, `ci_low ≥ -0.05`) **and be non-inferior on all previously seen stages' dev checks** (`ci_low ≥ -0.15`), plus the capability accuracy/NLL retention guards. The **promotion gate** then runs a pooled non-inferiority bootstrap (`margin .05`) over all seen dev+probation checks and the same retention guards. Rejections roll back to the pre-edit snapshot. This replaces the flat run's pooled strict gate, which rejected all 8 tune attempts (`0` promotions, frozen v0) because stage-A dev is already saturated at 24/24 checks, so a tie on old stages vetoed every new-stage gain; the revised gate keeps both claims explicit and was chosen from dev/probation diagnostics only, never locked outcomes.
  - `grow_rank +2` (function-preserving, zero outgoing weights) runs after the first accepted tune; `prune_rank -1` runs once at the final stage if a non-v0 adapter has rank > 1; both are gated on non-inferiority with rollback.

**Locked results (32 tasks, 184 hidden pytest checks; score = mean fraction of hidden checks passed; capability/held-out NLL lower is better):**

| Policy | Pass | Score | Checks | Gen s | Capability | Cap. NLL | Held-out QA | Replay QA (audit) |
|---|---|---|---|---|---|---|---|---|
| Frozen zero-shot | 40.6% (13/32) | .8688 | .8750 | 214.1 | 46/48 | .0604 | 2.609 | 2.130 |
| Frozen retrieval/retry | **87.5% (28/32)** | **.9580** | **.9620** | 275.9 | 46/48 (base) | .0604 | 2.609 | 2.130 |
| Static sequential LoRA (rank 4, gold pairs, no replay/gates) | 34.4% (11/32) | .7205 | .8036 | 201.8 | 46/48 | .0543 | 2.598 | 2.103 |
| Static joint LoRA (rank 4, 32 steps, all gold pairs) | 59.4% (19/32) | .8866 | .8859 | 220.0 | 46/48 | .0823 | 2.541 | 2.114 |
| **NME sleep distillation (final rank 3, 5/5 promotions)** | **78.1% (25/32)** | **.9411** | **.9457** | 229.4 | **48/48** | **.0151** | **1.579** | .167 (trained-on) |

- **Gate trace (every promotion backed by held-out pytest checks; 5 promotions / 5 attempts survived, 0 promotion rollbacks, 3 edit rejections):**
  - **Stage A (numeric/intervals):** sleep solve 4/4 visible and 4/4 hidden (29.7 s); dev already 100% (4/4 tasks, 24/24 checks). Tune attempts 0 and 1 lost 1 dev check each (new-stage `mean_delta=-.042 [-.125,0]`) → rejected `no_verifier_improvement`, rolled back to `v0`. A saturated stage yields no forced promotion.
  - **Stage B (text parsing):** solve 4/4 visible+hidden (41.8 s). Tune[0]: new-stage dev **`+.100 [0,+.25]`** (+2/20 checks: both `parse_duration` and `rle_encode` dev failures fixed), previous stage `-.042 [-.125,0]` (1/24 check lost), capability 48/48, promotion over 88 dev+probation checks `+.0114 [-.034,+.057]` → accepted `v_s1_tune`; `grow_rank +2` accepted at delta 0 → rank 4, 17.20M params (`v_s1_grow`).
  - **Stage C (sequences/words):** solve 4/4 visible+hidden (21.9 s). Tune[0] accepted: new-stage `+.050 [0,+.15]` (+1/20 checks), previous stages `0 [-.068,+.068]`, capability 48/48 → `v_s2_tune`.
  - **Stage D (expressions/nested):** solve 4/4 visible+hidden (43.8 s). Tune[0] rejected on `bootstrap_lower<-.050` (`+.036 [-.071,+.143]`), rolled back; retry tune[1] accepted: new-stage **`+.107 [0,+.25]`** (+3/28 checks), previous stages `0 [0,0]`, capability 48/48 → `v_s3_tune2`. `prune_rank -1` accepted non-inferior (dev checks unchanged .9891, probation score `.8875→.900`, capability 48/48) → final active `v_s3_prune`, **rank 3, 12.90M params** (down from 17.20M), never rolled back to v0.
  - All 16 stream tasks passed visible pytest on attempt 1 and all 16 also passed hidden tests (4/4 each stage; 137.2 s total solve generation).
  - NME final locked by family: clamp 4/4, merge 3/4, parse_duration **4/4**, rle 1/4, rotate_list **4/4**, word_counts 2/4, eval_rpn **4/4**, flatten_dict **3/4** (frozen: 4, 4, 0, 1, 1, 1, 1, 1). NME gains span all four stages (parse +4, rotate +3, eval_rpn +3, flatten +2, word +1) and loses 1 of 8 stage-A tasks (one `merge_intervals` empty-input hidden check).
- **Backward transfer / forgetting on cumulative locked evaluations (per stage, 8 locked tasks each; BWT = final − after-learning, forgetting = peak − final):**
  - NME locked trajectory: stage A `8/8 → 5/8 → 6/8 → 7/8` (final BWT `-12.5pp` pass, forgetting `12.5pp`); stage B `2/8 → 5/8` (BWT `+37.5pp`, score `+.200`, no forgetting); stage C `7/8 → 6/8` (BWT `-12.5pp` pass, score `-.025`); stage D `7/8 → 7/8` (0). **Mean BWT: pass `+4.17pp`, score `+5.24pp`, checks `+5.14pp`; mean forgetting: pass `8.33pp`, score `1.43pp`, checks `1.53pp`.** Honest read: positive mean BWT comes from stage-B recovery (parse_duration `1/4→4/4` by the final adapter) while stage A and C each lose one task by the end; it is not zero forgetting.
  - Static sequential locked trajectory: stage A `4/8 → 4/8` (peak `7/8`, forgetting `37.5pp` pass), B `3/8 → 3/8`, C `2/8 → 2/8`, D `2/8 → 2/8`; **mean BWT: pass `0.0`, score `-12.50pp`, checks `-2.92pp`; mean forgetting: pass `12.5pp`, score `14.52pp`, checks `5.0pp`.** Sequential ungated training strongly forgets earlier families (final locked rotate_list 0/4, flatten_dict 0/4, merge_intervals 1/4) and ends at 34.4% pass, below frozen zero-shot 40.6%.
- **Paired bootstrap comparisons (2000 resamples; 32 locked tasks / 184 checks):**
  - **NME vs frozen:** pass `+.375 [+.188,+.563]`, score `+.072 [+.038,+.110]`, checks `+.071 [+.033,+.109]` — all CIs exclude 0.
  - **NME vs static sequential:** pass `+.438 [+.250,+.625]`, score `+.221 [+.114,+.337]`, checks `+.212 [+.147,+.272]`; on earlier stages only (24 tasks/128 checks) pass `+.375 [+.167,+.584]`, score `+.229 [+.101,+.379]`, checks `+.219 [+.148,+.297]` — all exclude 0.
  - **NME vs static joint:** pass `+.188 [+.031,+.344]`, score `+.054 [+.013,+.114]`, checks `+.060 [+.022,+.103]` — all exclude 0.
  - **NME vs retrieval/retry:** pass `-.094 [-.219,+.031]`, score `-.017 [-.040,+.004]`, checks `-.016 [-.043,+.005]` — retrieval still has the higher point estimate (87.5% vs 78.1%) but the difference is not statistically reliable on 32 tasks; NME evaluates zero-shot (no retrieval at locked eval) and generates in 229.4 s vs 275.9 s for retrieval (214.1 s for frozen).
  - Retrieval vs frozen: pass `+.469 [+.312,+.656]`, score `+.089 [+.056,+.125]`, checks `+.087 [+.049,+.130]`. Static sequential vs frozen: score `-.148 [-.261,-.046]`, checks `-.141 [-.212,-.071]`. Static joint vs frozen: pass `+.188 [0,+.375]`, score `+.018 [-.038,+.064]` (not reliable on score/checks).
- **Retention audit result:** base/frozen capability **46/48 (95.8%)**, correct NLL `.0604`, replay QA `2.130`, held-out QA `2.609`. Static sequential final `46/48`, NLL `.0543`, replay `2.103`, held-out `2.598`; static joint final `46/48`, NLL `.0823`, replay `2.114`, held-out `2.541`; **NME final `48/48 (100%)`, correct NLL `.0151` (down from `.0604`), held-out QA `1.579` (down from `2.609`)**; replay QA `.167` is trained-on and audit-only. During the stream, every candidate stayed at 47–48/48 capability and NLL `.015–.122` (all within the retention guards; the stage-B candidate NLL rose `+.061` and stayed within the `.15` guard), so no forgetting signal appeared and the accuracy probe actually gained 2 items. This is still a narrow probe near ceiling (95.8% base), not a broad coding-capability claim, but unlike §5.73 the trained-on replay loss and the never-trained capability probes are now cleanly separated.
- **Cost / VRAM / time:** 4-bit NF4 Qwen2.5-Coder-14B-Instruct, 10.04 GB allocated after warm load (18.8 s), 336 wrappers, 8.60M adapter params at rank 2 → 17.20M at rank 4 → 12.90M at final rank 3. Final process peak **11.22 GB** (static-joint training peak 12.78 GB), well under the 16 GB budget on the 17.1 GB RX 9070 XT. Full experiment **4185.5 s (~70 min)**; NME stream 2596 s (~43 min, including gate/probation/cumulative-locked evaluations; final locked eval 255.7 s wall / 229.4 s generation); static-joint training 57.8 s; static-sequential training ~60 s (4 stages).
- **Honest limits:** one backbone (dense 14B), one suite seed, 32 locked tasks / 184 hidden checks (pass-rate CIs remain wide, e.g. ±18pp); NME trails retrieval's point estimate; training compute is not matched per edit (static joint uses 32 gold-pair steps, NME uses gated per-stage sleep edits); stage-A tune was rejected because dev was saturated; BWT is positive on average through stage-B recovery while stages A/C each lose one task; capability probe is near ceiling and held-out QA is 12 short items; the gate/tuning protocol was revised after a dev/probation diagnostic (never using locked outcomes); no multi-seed replication yet; adapter `.pt` snapshots are gitignored while `summary.json` and `run.log` are committed.

**Executable verification:** new `tests/test_hybrid_continual.py` covers suite structure/masks/split-unique names, real-pytest reference/buggy validity, capability-probe balance/disjointness, edit/promotion retention NLL guards, stage-split edit gate (new-stage strict vs old-stage non-inferior), stage tune example routing, retention NLL metrics, and BWT/forgetting. Full suite **219 passed** (`OPENBLAS_NUM_THREADS=1 uv run pytest -q`, ~65 s CPU). Reproduce the run (after the optional hybrid deps and local Qwen model download in §6; adapters are written locally and gitignored):

```bash
PYTORCH_ALLOC_CONF=expandable_segments:True OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 USE_HUB_KERNELS=NO \
  uv run python scripts/hybrid_continual_experiment.py \
  --out results/hybrid_continual/qwen25_coder_14b/summary.json
```

Takes ~4185 s on the RX 9070 XT with the whole GPU free; summary at `results/hybrid_continual/qwen25_coder_14b/summary.json`, log at `results/hybrid_continual/qwen25_coder_14b/run.log`.

### 5.75 Real repo-slice repair stream + local idle sleep runner: no gold seeding, real multi-function code, and an honest calibration result (0/8 edits promoted; gates block Static Joint's locked regression)

This milestone follows the §5.74 data audit: it replaces the synthetic single-function families with **real multi-function repository slices** and extracts the sleep-distillation loop into a reusable **local idle runner** (`nme/idle_sleep.py`, `scripts/idle_sleep_runner.py`). Infrastructure files (`remote_memory.py`, `server_security.py`, `privacy.py`) stay frozen and dense `Qwen2.5-Coder-14B-Instruct` stays the locked backbone. The honest outcome on this first real-world suite is **do-no-harm, not a sleep-distillation gain**: the base model already solves most single-fault slices zero-shot, the dev gate tasks are saturated, and the strict edit gate rejects all 8 tune attempts. The pre-paper replay/anchor ablation on the working 32-task benchmark is §5.76.

- **Apples-to-apples data audit of §5.74 (why the prior comparison needed a cleaner test).** NME's 16 "verified generated" tune targets were essentially identical to the gold reference solutions: **12/16 exact string match**, 2/16 whitespace-only (`parse_duration`, `word_counts`; normalized equal), and 2/16 differing by 5 characters (`flatten_dict`: 310 vs 305 chars). The cause: `_seed_memory(suite["train"])` seeded retrieval memory with the gold `task.reference_code` renamed to the target function name, so `_solve_tasks_retrieval_retry` copied it and every stream task passed on attempt 1 (16/16 visible, 16/16 hidden). Static joint LoRA trained on the same gold `reference_code` targets (`_make_sft_pairs`, 32 steps, lr `1e-3`, rank 4, no replay/anchor/gates). So the task-pair data was the same; the +18.7pp NME advantage came from the **protocol** around it (QA + prior-stage verified-code replay at weight `.2`, anchor `.01` to the pre-edit snapshot, stage-split gating + rollback, rank schedule 2→4→3 with 24 accepted of 48 attempted steps vs 32 static steps), not from cleaner targets or matched compute. That clean **Static Joint + Replay/Anchor vs NME** ablation is now run on the working 32-task benchmark in §5.76.
- **Real-world repo-slice suite (`nme/hybrid_realworld.py`):** 4 stages, one real module slice each, extracted at runtime with `ast` from non-frozen repo files (provenance: source path, commit `60b6d8b`, sha256 recorded on every task; unit tests assert the real source files still define the entry points):
  - Stage A `retention_probe` — `nme/hybrid_retention.py`: `format_mc_prompt`, `select_mc_choice`, `retention_fingerprint` (52 lines).
  - Stage B `feature_modes` — `nme/task_features.py`: `_square_wave`, `_grid_score`, `parse_feature_modes` (34 lines).
  - Stage C `repair_verifier` — `nme/code_repair.py`: `_sigmoid`, `_bce`, `eval_expression`, `verify_patch`, `RepairInstance` (57 lines).
  - Stage D `two_body_physics` — `nme/physics.py`: `ballistic_two_body_step`, `estimate_two_body_radius`, `two_body_pair_features` (40 lines).
  - Each family has 5 realistic single-site fault mutations (boundary `>=`→`>`, wrong sign/rotation, swapped slices, wrong tie-break, missing validation, …). Splits use disjoint 5-bit masks: train `(1, 2)` → 2 tasks/stage (8 stream), dev `(4)` → 1/stage (4), probation `(3)` → 1/stage (4, two-fault 0+1), locked `(20, 10)` → 2/stage (8, unseen two-fault combinations 2+4 and 1+3); all 24 tasks are real-pytest verified (references pass visible+hidden; stream/dev/probation buggy slices fail visible; locked buggy slices fail hidden; 42 hidden checks on locked). Prompts show the buggy multi-function slice + visible tests only; hidden tests are never shown. The two-body slice has a 1,841-token prompt (long docstrings), so this run uses `max_seq_len 3072` and `max_new_tokens 1024` (at 768 its replies were cut off mid-function; at 1024 they finish in 777 tokens and pass visible tests on the stream tasks).
- **No gold seeding; real pytest retries.** `solve_realworld_tasks` gives a task at stage `s` at most one retrieval style reference taken from verified repairs of stages strictly `< s` (a different module slice, `≤1800` chars); stage 0 gets none, and a stage's verified repairs enter memory only after the whole stage is solved. Each task gets one retry with the real visible-pytest failure output appended as feedback (hidden tests are never consulted). Only repairs whose real visible pytest passed are logged as `(prompt, unified diff, verifier_pass)` JSONL `SleepEpisode` records; `n_exact_reference_match` audits how many verified repairs are string-identical to the gold slice.
- **Local idle sleep-distillation runner (`nme/idle_sleep.py` + `scripts/idle_sleep_runner.py`).** Lightweight stdlib+numpy runner with real-pytest/GPU evaluation injected at the edges (unit-tested with a fake backbone):
  - **Episode log:** append-only JSONL of `SleepEpisode` records (`episode_id`, `task_id`, `stage`, `prompt`, `completion`, unified `diff`, `verifier_pass` as a real JSON bool, `verifier_score`, `verifier_tests_passed/total`, `source`, `metadata`), fsync'd on append; malformed lines are skipped; only `verifier_pass is True` non-empty episodes are ever distilled. `log-episode` verifies a fix with real pytest (either a real-world suite task or any buggy/solution/tests files) and logs the real outcome.
  - **Idle gate (`check_idle`):** refuses unless there is no other GPU compute process (nvidia-smi or `rocm-smi --showpids --json`, excluding the probing process itself), at least 13 GB free VRAM, and 1-minute CPU load ≤ 2.0. On busy it reports the occupying PIDs/names/VRAM and reasons (`other_gpu_processes`, `gpu_free_below_threshold`, `cpu_load_above_threshold`) and exits without loading the model — halt, never squeeze. `run-once --dry-run` shows the decision without loading weights.
  - **Persistent adapter store (`AdapterStore`):** `adapters/v0.pt, v1.pt, …`, atomic `active.json` pointer + generation, append-only `sleep_history.jsonl`, `processed_episodes.json`, and `promoted_replay.jsonl`; a new process restores the active adapter from disk.
  - **One gated cycle (`run_once`)** takes the earliest stage with unprocessed verified episodes: snapshot candidate = active; `tune` on the current batch's verified episodes with replay = audited 12-item QA bank + previously **promoted** episode pairs (current batch excluded; rejected pairs never enter replay) at weight `.2` and anchor `.01` to the pre-edit adapter; measure audited retention; evaluate the candidate zero-shot on held-out real-pytest dev tasks; require a **strict** paired-bootstrap improvement on the current stage's dev task and **non-inferiority** on every previously seen stage's dev task (plus capability-error ≤ `3/48` and NLL ≤ `.15` guards); if accepted, evaluate the current stage's held-out probation task and apply the pooled dev + probation **promotion gate** (`margin .05`, same retention guards). Promote (save `vN+1`, atomic pointer, append promoted pairs, consume batch) or roll back to the snapshot (rejected episodes are consumed, never retried forever). Optional flags add a function-preserving rank growth after a promoted tune and a gated one-rank prune (once per active generation; prune-only cycle if nothing is pending). `daemon` polls, runs pending cycles when idle, and unloads the model between bursts.
- **Experiment driver (`scripts/hybrid_realworld_experiment.py`).** Uses the **same `IdleSleepRunner` class** as the local CLI for all sleep cycles (`allow_grow=True`; prune at the final stage) and compares on the locked tasks: frozen zero-shot v0, static joint LoRA (rank 4, 32 steps on all 8 gold stream pairs, no replay/anchor/gates), and NME. Cumulative zero-shot locked evaluations after each stage give BWT/forgetting; retention is the audited 48-item never-trained capability probe + disjoint 12-item held-out QA (the trained-on replay bank is audit-only and never gates). Static sequential on real-world slices and a locked retrieval-only baseline were **not** run here (budget; see limits).
- **Long-prompt memory fixes forced by the real slices (`nme/hybrid_backbone.py`).** The default HuggingFace causal-LM loss upcasts the whole `(batch, seq, vocab)` logits tensor to fp32; on the 2,622-token two-body pairs that OOM'd a 16 GB card during static-joint scoring/backward and again when task + replay graphs were held simultaneously. Fixes: (1) `chunked_causal_lm_loss`, a checkpointed chunked cross-entropy drop-in for `ForCausalLMLoss` (loss diff `5e-7`, gradient diff `0` on a CPU test; installed on the backbone in `HybridLlmBackbone.__init__`), (2) `tune` backprops the task loss first and frees its graph before the retention forward, then backprops retention and anchor with gradient accumulation (mathematically the same `task + .2·retention + .01·anchor` update), (3) `score_batch_size=1` for long-prompt scoring, (4) `max_new_tokens=1024` / `max_seq_len=3072`. With these, static-joint training peaks at **14.18 GB** and NME tunes at 12.43–14.12 GB.

**Locked results (8 tasks across 4 stages, 42 hidden pytest checks; score = mean fraction of hidden checks passed):**

| Policy | Pass | Score | Checks | Gen s | Capability | Cap. NLL | Held-out QA | Replay QA (audit) |
|---|---|---|---|---|---|---|---|---|
| Frozen zero-shot v0 | 25.0% (2/8) | .8146 | .8095 (34/42) | 518.1 | 46/48 | .0640 | 2.609 | 2.132 |
| Static joint LoRA (rank 4, 32 steps on 8 gold pairs, no replay/anchor/gates) | 12.5% (1/8) | .7021 | .7143 (30/42) | 497.8 | 46/48 | .0704 | 2.371 | 1.844 |
| **NME idle sleep loop (active stays v0, rank 2; 0/8 tunes promoted)** | **25.0% (2/8)** | **.8146** | **.8095 (34/42)** | 501.3 | **46/48** | **.0640** | **2.609** | **2.132** |

- **Stream solving (no gold seeding; visible-pytest feedback drives retries):**
  - Stage A `retention_probe`: **2/2 visible + hidden** (6/6 checks each), mean attempts **1.0**, 0/2 exact-reference matches, 93.9 s generation.
  - Stage B `feature_modes`: **1/2 visible verified** (task 000 failed visible pytest, then passed hidden 5/5 on retry; task 001 failed visible pytest on both attempts and finished at 3/5 hidden), mean attempts **2.0**, 1/1 verified exact-reference match, 173.4 s.
  - Stage C `repair_verifier`: **2/2 visible + hidden** (6/6 each), mean attempts **1.0**, 1/2 exact-reference matches, 133.6 s.
  - Stage D `two_body_physics`: **2/2 visible + hidden** (4/4 each, 777 output tokens), mean attempts **1.0**, 0/2 exact-reference matches, 190.6 s.
  - Total **7/8 visible+hidden**, 7 verified episodes, 6 first-attempt visible passes (A/C/D), 2 retried tasks (B: one succeeded on attempt 2, one failed twice). The base 14B model is simply strong on these single-fault real slices once visible tests point at the failing behavior; retrieval only added a prior-stage style reference from stage B onward.
- **Sleep / gate trace (shared `IdleSleepRunner`; every tune rolled back by the strict edit gate):**
  - Stage A: tune[0] and tune[1] both `edit_rejected` — new-stage dev Δ `+0.000 [0,0]` over 6 checks, no old-stage tasks; candidates were capability 47/48 (NLL `.0595`) and 48/48 (`.0341`), held-out QA `1.414`/`1.525`; tune loss `.0015→.0012` / `.0015→.0015` over 34.3/34.4 s (161.5 s wall each including dev gate); cycle 539.1 s.
  - Stage B: both attempts `edit_rejected` — new dev Δ `0 [0,0]` (5 checks), old dev Δ `0 [0,0]` (6 checks); candidates 48/48, NLL `.0579`/`.0417`; loss `.0025→.0010`/`.0011`; cycle 495.8 s.
  - Stage C: both attempts `edit_rejected` — new dev Δ `0 [0,0]` (6 checks), **old dev Δ `−.182 [−.455, 0.000]` (candidate lost 2 of 11 old-stage checks)**; candidates 48/48, NLL `.0314`/`.0283`; loss `.0046→.0011`/`.0008`; cycle 863.2 s.
  - Stage D: both attempts `edit_rejected` — new dev Δ `0 [0,0]` (4 checks), old dev Δ `0 [0,0]` (17 checks); candidates 48/48, NLL `.0251`/`.0215`; loss `.0007→.0006`/`.0011`; cycle 1,132.5 s. No tune was accepted, so grow/prune never ran; active stayed `v0`, rank 2, 8.60M adapter params.
  - Totals: **8 tune attempts, 0 promotions, 8 edit rejections, 0 promotion rollbacks, 0 grow/prune attempts**. Candidates improved all audited retention numbers (capability 47–48/48, NLL `.0215–.0595`, held-out QA `1.373–1.759`; trained-on replay-bank audit `0.305–0.878`) — every retention guard passed — but none could strictly improve a saturated dev gate.
- **Backward transfer / forgetting:** zero everywhere (`mean BWT` pass/score/checks `0`, `mean forgetting` `0`), trivially because the active adapter never changed. Cumulative locked trajectory: 2 tasks (`0/2`, score `.750`, 9/12 checks) → 4 tasks (`1/4`, `.775`, 17/22) → 6 tasks (`1/6`, `.794`, 27/34) → 8 tasks (`2/8`, `.815`, 34/42).
- **Paired bootstrap comparisons (2000 resamples; 8 locked tasks / 42 checks; derived from the saved locked rows after fixing a summary key check — no new generations):**
  - Static joint − frozen: pass `−.125 [−.500, +.250]`, score **`−.1125 [−.200, −.008]`**, checks `−.0952 [−.214, 0.000]`. Static SFT on the 8 gold stream pairs significantly degraded locked mean score (and fixed only 1 task, `locked_retention_probe_001` 5/6→6/6, while breaking `feature_modes_000` 5/5→4/5 and `two_body_001` 4/4→3/4).
  - NME(v0) − static joint: pass `+.125 [−.250, +.500]`, score **`+.1125 [+.010, +.204]`**, checks `+.0952 [0.000, +.214]`. NME's gated do-no-harm policy beats static joint's score; the gain is exactly "rolled back everything".
  - NME(v0) − frozen: `0 [0, 0]` on all metrics (same adapter).
- **Retention audit:** base 46/48 (95.8%), correct NLL `.0640`, held-out QA `2.609`, replay QA `2.132`; static joint 46/48, NLL `.0704`, held-out `2.371`, replay `1.844`; NME final = base (unchanged). Candidate tunes all moved capability to 47–48/48, NLL `.0215–.0595`, held-out `1.373–1.759` — within all guards (capability-error tolerance `3/48`, NLL tolerance `.15`); the trained-on replay-bank loss dropped to `.305–.878` but remains audit-only.
- **Calibration diagnostic (why no promotion — and why we did not force a rerun):**
  - V0 dev checks were saturated: every stage's new-stage gate vector was all-pass for both active and candidate (Δ `0 [0,0]`), and stage C's old-stage vector shows active passing 11/11 (candidate dropped 2). A strict-improvement gate cannot accept a tie on saturated dev tasks.
  - Tune loss on verified episodes was tiny (`.0006–.0046` nats/token before tuning), confirming the base model already assigns near-certainty to these clean-prompt repairs; the 8 gold pairs train to `.0003` in static joint (32 steps).
  - A follow-up GPU probe tuned from the logged verified episodes and evaluated unseen **two-fault** dev masks `(9, 18, 12)` (non-saturated at task level: v0 passes 1/7 full tasks): stage A `15/18 → 15/18` checks (Δ `+0.000`, 0 flips over 3 tasks), stage B `7/10 → 8/10` (Δ `+0.100`, +1 check on mask 9 only), stage C `10/12 → 10/12` (Δ `+0.000`: +1 check on mask 9, −1 on mask 18; v0 1/2 full-pass tasks → candidate 0/2). Aggregate `32/40 → 33/40` checks (`+1` net), no full-task pass gain. The probe appended a literal `<eos>` suffix to targets, giving a stronger pre-tune loss (`0.069–0.103`) than the actual runner's tokenizer-EOS targets (`.0006–.0046`), so it is an upper-bound diagnostic, not a faithful rerun. On this evidence we did **not** spend more GPU hours recalibrating the 8-task slices; harder real-world tasks (where visible tests do not pin the fix and verified completions carry real NLL) are required for a real-world sleep-distillation win.
- **Data provenance:** the 7 logged verified repairs had **2/7 exact reference-string matches** (stage A 0/2, B 1/1, C 1/2, D 0/2) — i.e., the model was *not* fed gold copies, unlike §5.74's renamed-gold seeding; its repairs were mostly near-gold variations. Yet the near-zero tune losses and saturated dev checks show that avoiding gold seeding alone is not enough: task difficulty must also leave headroom for the adapter and the gates.
- **Cost / VRAM / time:** 4-bit NF4 Qwen2.5-Coder-14B-Instruct, 10.04 GB allocated after warm load (18.3 s), 336 wrappers, rank 2 (8.60M params; no growth because no tune was promoted). Peak VRAM **14.185 GB** (static-joint 32-step training; NME tune candidates 12.43–14.12 GB; frozen locked generation 11.68 GB; static-joint locked generation 11.87 GB) — under the 16 GB budget on the 17.1 GB RX 9070 XT. Full experiment **6104.2 s (~102 min)**: frozen locked eval 547.4 s wall (518.1 s gen); static-joint training 116.1 s + locked eval 526.5 s; NME four stages 4,844.4 s (757.6 + 880.3 + 1,351.7 + 1,854.8; stream solve generation 591.5 s, cumulative locked generation 1,104.4 s, 8 tune/gate cycles with tune wall 161.5–379.6 s each, training 34.1–50.7 s each, and retention probes at every candidate). Three OOMs during bring-up (static-joint scoring batch 2, static-joint backward, task+replay simultaneous graphs) led to the chunked loss / sequential backward / score batch-1 fixes above.
- **Honest limits:** one backbone, one seed, 24 real-world tasks (8 locked, 42 checks) → wide CIs (pass CI ±37pp, score CI ±.11); the suite is too easy on single-fault slices and its dev gate is saturated, so this run demonstrates the idle runner's do-no-harm gating and the data-audit/harness, **not** a sleep-distillation improvement on real code; static joint's regression is one training seed / step count on 8 gold pairs and may be overfitting; the two-fault probe covered 3 of 4 families and had the literal `<eos>` caveat; static sequential and locked retrieval-only baselines were not run; the CLI's real GPU `run-once`/`daemon` path was exercised only through `--dry-run`/`log-episode`/`status` plus unit tests, while the full experiment drives the same `IdleSleepRunner` class in-process; adapters are gitignored but the verified episode log, idle-runner state/history and summary are committed for audit.

**Executable verification:** new `tests/test_hybrid_realworld.py` (suite structure, real-source provenance hashes, disjoint masks/coverage, real-pytest reference-pass/buggy-fail, hidden-test secrecy, multi-function extraction/fail-fast, prompt/eval/solve helpers with prior-stage retrieval + retries), `tests/test_idle_sleep.py` (episode log/diff/validation, idle gate refusing busy GPU processes/low VRAM/high CPU load, adapter store round-trip, stage-split gate, promotion, edit rejection + rollback, promotion rollback, retention guard, busy skip without touching state, multi-stage prior-gate + code-replay routing, gated grow/prune + prune-only cycle, prune rollback, cross-process adapter restore, CLI runner construction), and `tests/test_hybrid_realworld_experiment.py` (CPU fake-backbone end-to-end driver test with real pytest: frozen/static joint/stream retries/episode logging/idle-runner cycles/BWT/saved store), plus `tests/test_hybrid_backbone.py::test_chunked_causal_lm_loss_matches_reference_and_grads` (chunked fp32-safe loss equals the reference CE loss and gradients while keeping only one chunk's logits in memory). Full suite **254 passed**. Reproduce:

```bash
PYTORCH_ALLOC_CONF=expandable_segments:True OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 USE_HUB_KERNELS=NO \
  uv run python scripts/hybrid_realworld_experiment.py \
  --out results/hybrid_realworld/qwen25_coder_14b/summary.json

# local idle runner CLI (keep the GPU free; refuses when busy):
uv run python scripts/idle_sleep_runner.py status
uv run python scripts/idle_sleep_runner.py log-episode --realworld-task-id <task_id> --solution-file fixed.py
uv run python scripts/idle_sleep_runner.py run-once --dry-run
uv run python scripts/idle_sleep_runner.py run-once
uv run python scripts/idle_sleep_runner.py daemon --poll-seconds 300
```

The committed run (summary at `results/hybrid_realworld/qwen25_coder_14b/summary.json`, log at `results/hybrid_realworld/qwen25_coder_14b/run.log`, verified episode log + `idle_sleep_state/` audit files; `.pt` adapters gitignored) took **6,104 s (~102 min)** on the RX 9070 XT with the whole GPU free. `summary.json` comparisons were filled from the saved locked rows after the run with the fixed key check in `main` (no new generations).


### 5.76 Pre-paper ablation on the 32-task continual benchmark: Static Joint + Replay/Anchor does not reproduce NME's gain (34.4% / .7866 vs NME 78.1% / .9411) — replay/anchoring alone is insufficient; gating + stage-wise structural edits carry it

The §5.74 data audit / §5.75 left the reviewer question: §5.74's NME bundled QA + prior-code replay and anchor regularization with gating/rollback and structural grow/prune edits, so how much of the locked gain (NME 78.1% pass / `.9411` vs static joint 59.4% / `.8866`) is explained by replay/anchoring alone? The clean ablation **Static Joint + Replay/Anchor** adds exactly those regularizers to the §5.74 static-joint LoRA on the same 32-task 4-stage suite (`nme/hybrid_continual.py`) without any gating/rollback or structural growth/pruning:

- **Static Joint + Replay/Anchor (`scripts/hybrid_ablation_replay_anchor.py`):** rank 2→4 function-preserving grow, joint SFT on all 16 gold stream pairs (32 steps, lr `1e-3`, batch 1, seed+13, identical to static joint), retention replay = audited 12-item QA bank + all 16 gold code pairs (28 pairs) at weight `.2`, anchor L2 `.01` to the pre-tune rank-4 snapshot; no gates, no rollback, no grow/prune after tuning.
- **Static Joint (reference, §5.74):** same 16 gold pairs, 32 steps, lr/seed/rank 4, no replay/anchor/gates (`59.4%` pass / `.8866` / `.8859`).
- **NME sleep distillation (reference, §5.74):** stage-wise tunes on verified stream repairs with QA + prior-stage verified-code replay/anchor, strict stage-split edit gates + pooled promotion gates + rollback, rank 2→4 growth and rank 4→3 prune, 5/5 promotions (`78.1%` / `.9411` / `.9457`).

**Locked results (32 tasks, 184 hidden checks):**

| Policy | Pass | Score | Checks | Capability | Cap. NLL | Held-out QA | Replay QA (audit) |
|---|---|---|---|---|---|---|---|
| Frozen zero-shot (§5.74) | 40.6% (13/32) | .8688 | .8750 | 46/48 | .0604 | 2.609 | 2.130 |
| Static Joint (§5.74) | 59.4% (19/32) | .8866 | .8859 | 46/48 | .0823 | 2.541 | 2.114 |
| **Static Joint + Replay/Anchor (ablation, rank 4)** | **34.4% (11/32)** | **.7866** | **.7989 (147/184)** | 46/48 | .0848 | 1.318 | .790 (trained-on) |
| NME sleep distillation (§5.74, final rank 3) | **78.1% (25/32)** | **.9411** | **.9457** | 48/48 | .0151 | 1.579 | .167 (trained-on) |

- **Paired bootstrap decomposition (2000 resamples; 32 locked tasks / 184 hidden checks):**
  - **Replay/Anchor alone (ablation − Static Joint):** pass **`−.250 [−.438, −.094]`**, score **`−.100 [−.180, −.019]`**, checks **`−.087 [−.141, −.033]`** — adding replay + anchor to joint SFT significantly *hurt* locked performance (also vs frozen: pass `−.063 [−.250, +.125]`, score `−.082 [−.152, −.021]`, checks `−.076 [−.136, −.022]`).
  - **NME − Static Joint + Replay/Anchor:** pass **`+.438 [+.250, +.625]`**, score **`+.155 [+.084, +.232]`**, checks **`+.147 [+.092, +.201]`** — replay/anchoring alone is far from NME; the gated stage-wise structural protocol is necessary to reach it.
  - **(Reference, §5.74) NME − Static Joint:** pass `+.188 [+.031, +.344]`, score `+.055 [+.010, +.109]`, checks `+.060 [+.016, +.103]`.
- **Per-family locked breakdown (ablation vs §5.74 NME):** clamp_value 4/4 (NME 4/4), merge_intervals 1/4 (NME 3/4), parse_duration **0/4** (NME 4/4), rle_encode 1/4 (NME 1/4), rotate_list 1/4 (NME 4/4), word_counts 1/4 (NME 2/4), eval_rpn 3/4 (NME 4/4), flatten_dict **0/4** (NME 3/4). All 32 outputs parsed and defined the target function (11 pytest rc=0, 21 rc=1; no collection errors or timeouts), so the degradation is real functional error, concentrated in the text-parsing and sequence stages.
- **Training / cost:** 32 steps in **111.3 s**, peak VRAM **11.69 GB**; task loss `.0723 → .0016`, retention-replay loss `.2036 → .0516`; full run **436.3 s (~7.3 min)** including 18.0 s load and locked evaluation 244.8 s wall / 218.3 s generation (peak 11.09 GB). Adapter `.pt` gitignored.
- **Interpretation.** QA + gold-code replay (`.2`) and anchor (`.01`) are not the source of NME's §5.74 win: attached to static joint SFT they degrade locked pass by 25.0pp and score by `.100` relative to plain static joint. Conversely, NME's full protocol beats this ablation by `+43.8pp` pass / `+.155` score / `+.147` checks. The residual separating NME from this ablation still bundles (a) gating + rollback, (b) stage-wise training on verified stream repairs (rather than one-shot joint training on gold pairs), and (c) function-preserving rank growth + final pruning; this ablation rules replay/anchoring out as the explanation and leaves that bundle as the active ingredient (splitting gating from stage-wise verified data would be the next ablation). Retention: the ablation's QA replay improved held-out QA loss (`2.541 → 1.318`), while the never-trained capability probe stayed `46/48` with NLL `.0848` (within the `3/48` / `.15` guards).
- **Honest limits:** one training seed / configuration (32 steps, lr `1e-3`, replay `.2`, anchor `.01`; a different replay weight or step budget may change how harmful replay is); the ablation's replay includes gold code pairs because the joint baseline has no prior/current stage split, whereas NME's code replay was model-verified prior-stage repairs; static joint and NME numbers come from the committed §5.74 run (same backbone, suite, locked tasks); single backbone (dense 14B); locked pass-rate CIs are wide (~.34 width on deltas); the ablation still bundles stage-wise verified data with gating/growth/prune, as noted above.

**Executable verification:** `tests/test_hybrid_ablation.py` checks the script's retention-context helper (48 capability items, 12 QA replay pairs, 12 held-out pairs) and the ablation question/protocol doc. Full suite **254 passed**. Reproduce (after the §5.74/§6 setup; writes `results/hybrid_ablation_replay_anchor/summary.json`):

```bash
PYTORCH_ALLOC_CONF=expandable_segments:True OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 USE_HUB_KERNELS=NO \
  uv run python scripts/hybrid_ablation_replay_anchor.py \
  --out results/hybrid_ablation_replay_anchor/summary.json
```

Takes ~436 s on the RX 9070 XT with the GPU free; log at `results/hybrid_ablation_replay_anchor/run.log`.

### 5.77 Causal decomposition on the §5.74 32-task benchmark: the stage-wise schedule + replay/anchor explains almost all of NME's gain; gating/structural edits add a small, statistically unreliable increment and safety

The §5.76 ablation removed replay/anchor and stage-wise training together from NME: Static Joint + Replay/Anchor scored 34.4% / `.7866` (worse than plain Static Joint 59.4% / `.8866`). The complementary ablation holds **NME's data and regularizers fixed** and removes only gating/rollback and structural growth/pruning: `scripts/hybrid_ablation_stagewise.py` trains a fixed rank-4 adapter with **four sequential ungated tunes** (8 steps each, lr `1e-3`, batch 1, seeds `1 + stage*101`; 32 steps total), on the same stage-wise verified stream repairs from the §5.74 run (4 per stage), replay = 12-item QA bank + prior-stage verified-code pairs (weight `.2`), anchor L2 `.01` to the pre-stage snapshot; **every tune is kept unconditionally** (no edit gate, no promotion gate, no rollback, no grow, no prune).

| Policy (32 locked tasks, 184 hidden checks) | Pass | Score | Checks | Capability | Cap. NLL | Held-out QA | Replay QA (audit) |
|---|---|---|---|---|---|---|---|
| Frozen zero-shot (§5.74) | 40.6% (13/32) | .8688 | .8750 | 46/48 | .0604 | 2.609 | 2.130 |
| Static Joint + Replay/Anchor (§5.76, fixed rank 4, joint) | 34.4% (11/32) | .7866 | .7989 | 46/48 | .0848 | 1.318 | .790 |
| Static Joint (§5.74) | 59.4% (19/32) | .8866 | .8859 | 46/48 | .0823 | 2.541 | 2.114 |
| **Stage-wise + Replay/Anchor, ungated (this ablation, fixed rank 4)** | **75.0% (24/32)** | **.9223** | **.9293 (171/184)** | **48/48** | **.0189** | **1.727** | .179 (trained-on) |
| NME sleep distillation (§5.74, gated, final rank 3) | **78.1% (25/32)** | **.9411** | **.9457** | **48/48** | **.0151** | **1.579** | .167 (trained-on) |

- **Paired bootstrap decomposition (2000 resamples; 32 locked tasks / 184 checks):**
  - **Stage-wise + Replay/Anchor − Static Joint + Replay/Anchor:** pass **`+.406 [+.188, +.594]`**, score **`+.136 [+.064, +.216]`**, checks **`+.130 [+.071, +.190]`** — the stage-wise schedule is the ingredient that turns the harmful joint+replay/anchor baseline into a strong learner.
  - **Stage-wise + Replay/Anchor − Frozen:** pass **`+.344 [+.156, +.531]`**, score `+.054 [−.005, +.097]`, checks **`+.054 [+.016, +.098]`** (score CI touches 0).
  - **Stage-wise + Replay/Anchor − Static Joint:** pass `+.156 [−.031, +.344]`, score `+.036 [−.029, +.105]`, checks `+.044 [−.005, +.098]` — not statistically reliable at 32 tasks; the stage-wise schedule alone is *not* enough to claim a significant edge over plain static joint without replay/anchor in the same tier.
  - **NME (gated + grow/prune) − Stage-wise (ungated):** pass **`+.031 [−.094, +.156]`**, score `+.019 [−.013, +.065]`, checks `+.016 [−.011, +.044]` — a small, statistically unreliable increment: gating/structural edits are **not** the main driver of §5.74's locked win.
  - **(Reference, §5.74) NME − Static Joint:** pass `+.188 [+.031, +.344]`, score `+.055 [+.011, +.111]`, checks `+.060 [+.016, +.103]`.
- **Where the gain lives (per family, stage-wise vs NME):** clamp_value 4/4 (NME 4/4), merge_intervals 4/4 (NME 3/4), parse_duration 4/4 (4/4), rle_encode 1/4 (1/4), rotate_list 4/4 (4/4), word_counts 1/4 (2/4), eval_rpn 2/4 (4/4), flatten_dict 4/4 (3/4). Stage-wise already recovers all four stage-B/C-style families (`parse_duration`, `rotate_list`, `merge_intervals`, `flatten_dict`); the gated NME trades one merge/flatten task for two `eval_rpn` + one `word_counts` task (net +1 task).
- **Training / cost:** four ungated tunes, 32 steps total in **102.0 s** (27.4 + 25.5 + 23.7 + 25.4 s; task loss `.0189→.0017`, `.0865→.0073`, `.1316→.0128`, `.0295→.0010`; replay loss `.4168`, `.0621`, `.0200`, `.0286` after each stage); tune peak VRAM **11.66 GB**; full run **438.6 s (~7.3 min)** including 17.7 s load and final locked eval 231.8 s wall / 205.9 s generation (peak 11.09 GB). No growth/pruning: final rank 4 (17.20M params).
- **Interpretation.** Putting §5.76 and §5.77 together: replay/anchor on a *joint* static LoRA is harmful (34.4%), replay/anchor on a *stage-wise* schedule is the main source of §5.74's locked win (75.0% pass / `.9223` / `.9293`, statistically indistinguishable from full NME 78.1% / `.9411` / `.9457`, all NME − stage-wise CIs cross 0). Gating/rollback + function-preserving growth + final pruning add only `+3.1pp` pass / `+.019` score / `+.016` checks over the ungated stage-wise run — not statistically reliable on this seed — but they provide do-no-harm safety (rollback) and slightly better audited retention (capability 48/48, NLL `.0151` vs `.0189`, held-out QA `1.579` vs `1.727`). For the paper, the §5.74 claim should be stated as: **stage-wise sleep distillation of verified stream repairs with QA+prior-code replay and anchoring; gates and structural edits add robustness, not the bulk of the accuracy.**
- **Honest limits:** single seed; the ungated stage-wise run uses 32 steps (4 stages × 8) while §5.74 NME accepted 3 tunes (24 steps, stages A's two attempts and D's first attempt rejected), so the comparison bundles step count with gating; stage-wise uses §5.74's verified repairs and only a final locked evaluation (no cumulative locked trajectory/BWT for the ungated run); static joint / frozen / NME rows come from the committed §5.74 run; single backbone; 32 tasks → wide CIs; replay composition differs slightly in kind from §5.76's joint ablation (QA + model-verified prior-stage repairs here vs QA + gold code pairs there, as noted in §5.76).

**Executable verification:** `tests/test_hybrid_ablation.py::test_stagewise_ablation_verified_pairs_helper` checks extraction of the 4 verified stage pairs per stage from the committed §5.74 summary. Full suite **254 passed**. Reproduce:

```bash
PYTORCH_ALLOC_CONF=expandable_segments:True OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 USE_HUB_KERNELS=NO \
  uv run python scripts/hybrid_ablation_stagewise.py \
  --out results/hybrid_ablation_stagewise/summary.json
```

Takes ~439 s on the RX 9070 XT with the GPU free; log at `results/hybrid_ablation_stagewise/run.log`.

### 5.78 Real-world positive promotion on an unseen internal repo API: context-distilled sleep distillation learns `nme.idle_sleep`, passes real pytest gates, and beats frozen v0

Upgrade 2 of the post-§5.76 push: §5.75's real repo-slice suite was solved zero-shot because Qwen2.5-Coder-14B knows standard Python bug fixes, so we built `nme/hybrid_repo_api.py` — a 2-stage / 20-task suite whose held-out tasks require the repository's **private `nme.idle_sleep` API** (never present in the base model's pretraining). With **context distillation** — solve with the API source + buggy code + visible tests in the wake prompt, then log/train the sleep pair with the API source and API-using visible tests stripped and the body replaced by a stub, matching the dev/probation/locked prompt shape — a normal-lr (`1e-3`) 48-step `IdleSleepRunner` tune learned the API, passed the strict dev and promotion gates on its second attempt, and beat frozen v0 on locked real-code pytest tasks.

- **Suite (`nme/hybrid_repo_api.py`):** 2 stages × (4 stream + 2 dev + 1 probation + 3 locked) = 20 tasks (8/4/2/6), 4 hidden real-pytest tests per task (24 locked checks); every reference passes visible+hidden, buggy stream code fails visible, stubs fail hidden. Stage A `episode_log`: `SleepEpisode`, `read_episodes`, `append_episode`, `make_patch_diff`, `new_episode_id`; Stage B `adapter_store`: `AdapterStore` (`active_info`, `set_active`, `load_processed`, `mark_processed`, `append_history`, `read_history`, `append_promoted_pairs`, `load_promoted_pairs`, `consolidation_done`, `mark_consolidation`). Every dev/probation/locked task uses only API surface demonstrated in verified stream repairs (an `adapter_path`/`limit=` dev task was replaced after a coverage audit).
- **Wake prompt vs sleep pair (context distillation):**
  - **wake (stream solve):** real API source extracted by AST from `nme/idle_sleep.py` (commit `4756d21`) + buggy implementation + failing visible pytest tests + visible-pytest feedback retries (up to 3 attempts); the model solves with the API in context.
  - **sleep pair (logged/trained):** the API source and the API-using visible tests are removed and the buggy body is replaced by a stub, so the prompt is `description + required function + import stub` exactly like dev/probation/locked prompts; target = the verified repair.
  - **why it matters:** training on wake prompts (API in context) taught in-context copying and did not transfer — 24-step lr `1e-3` probes left dev checks unchanged (`5/20` after stage 0, `15/48` after stage 1 with the old tasks), and a 48-step `lr=2e-3` wake-prompt tune still emitted guessed methods (`get_active_adapter_path()`, `promoted_replay_tail(limit)`) with `0/4` on AdapterStore dev tasks. Context-distilled sleep pairs at normal `lr=1e-3` fixed it: a 24-step CD probe improved `episode_ids_by_task` `1/4→4/4` and `promoted_replay_tail` `4/4` after stage 1; a 48-step stub-prompt probe reached `12/12` on stage-0 dev+probation (task loss `.3982→.0003`) and `8/8` on stage-1 dev (`.5725→.0012`).
- **Runner / protocol (`scripts/repo_api_experiment.py`):** frozen v0 baseline, then 2 stages: solve 4 stream tasks visibly (max 3 attempts, prior-stage verified repair as style reference), log verified sleep episodes, one `IdleSleepRunner` cycle per stage (rank 4 fixed; lr `1e-3`; **48 steps**; QA replay + prior-promoted-code replay at `.2`; anchor `.01` to the pre-edit adapter; strict new-stage dev edit gate + old-stage dev non-inferiority margin `.15`; pooled dev + current-stage probation promotion gate margin `.05`; audited retention guards capability-error ≤ `3/48` and correct NLL ≤ `.15`; rollback on rejection). `max_new_tokens 512`, `max_seq_len 3072`, `batch_size 2`.

**Locked results (6 tasks, 24 hidden real-pytest checks):**

| Policy | Pass | Score | Checks | Gen s | Capability | Cap. NLL | Held-out QA | Replay QA (audit) |
|---|---|---|---|---|---|---|---|---|
| Frozen zero-shot v0 | 0.0% (0/6) | .1250 | .1250 (3/24) | 71.9 | 46/48 | .0640 | 2.609 | 2.132 |
| **NME idle sleep (final `v1`, rank 4, 17.20M params)** | **33.3% (2/6)** | **.3333** | **.3333 (8/24)** | 57.9 | **47/48** | **.0248** | **1.593** | .011 (trained-on) |

- **Paired bootstrap (2000 resamples, 6 locked tasks / 24 checks):** NME − frozen pass **`+.333 [0.000, +.667]`**, score **`+.208 [−.083, +.500]`**, checks **`+.208 [0.000, +.417]`** — positive point estimates on all three; lower CI bounds touch/include 0 at this small n. Per-task: NME passes `first_verified_id` 4/4 and `total_verified_tests` 4/4 (frozen 1/4 each), still fails `diff_line_counts` 0/4 (frozen 1/4) and all three AdapterStore locked tasks 0/4 (frozen also 0/4).
- **Stream solving (context-distilled episodes):**
  - Stage A `episode_log`: **3/4 visible verified** (3 first-attempt visible passes: `log_verified_repair` hidden 3/4, `pending_verified_episodes` 4/4, `summarize_episode_log` 4/4; `latest_verified_by_stage` failed visible 3× and hidden 2/4), mean attempts 1.5, 130.8 s generation, peak 12.03 GB; 3 verified sleep episodes logged.
  - Stage B `adapter_store`: **3/4 visible verified** (3 first-attempt hidden 4/4; `apply_processed_batch` failed visible 3×), mean attempts 1.5, 98.7 s, peak 11.90 GB; 3 more episodes (**6 total**; all `context_distilled=True`, zero API-source/visible-test leakage in logged prompts, 0 exact-reference matches — model-written repairs, not gold copies).
- **Sleep / gate trace (every promotion backed by hidden real-pytest checks):**
  - **Stage A:** tune[0] (seed 1) — 48 steps, 125.6 s, peak 11.41 GB, sleep-pair loss `.2750→.0003`, replay loss `2.13→.241`; candidate cap 46/48, NLL `.137`, heldout `1.658`; dev checks `5/8 → 5/8` (Δ `0 [0,0]`) → `edit_rejected new_stage:no_verifier_improvement`, rolled back. **tune[1] (seed 18)** — 123.2 s, loss `.2750→.0001`, replay loss → `.012`; candidate dev checks `5/8 → 8/8` (Δ **`+.375 [+.000, +.750]`**, n=8) accepted `stage_improvement_and_old_non_inferior`; probation `1/4 → 4/4`, pooled promotion Δ **`+.500 [+.250, +.750]`** (n=12) → `non_inferiority_bootstrap_pass`; candidate cap 47/48, NLL `.0248`, heldout `1.593` → **promoted to `v1`** (cycle 483.8 s).
  - **Stage B:** tune[0] — 48 steps, 116.3 s, loss `.4436→.0002`, replay `.0026→.0158`; new dev checks `0/8 → 8/8` (Δ `+1.000`) but **old dev (stage A) regressed `8/8 → 5/8` (Δ `−.375 [−.750, −.122]`, margin `.15`) → `edit_rejected old_stage:mean_regression`**, rolled back to `v1`. tune[1] — 116.0 s, loss `.4436→.0000`; new dev `0/8 → 0/8` → `edit_rejected new_stage:no_verifier_improvement`, rolled back to `v1`. Candidate cap 47/48, NLL `.0398/.1429`, heldout `1.379/1.496` — retention guards never bound (cycle 417.2 s).
  - **Totals:** 4 tune attempts, **1 promotion / 1 promotion attempt**, 3 edit rejections (all rolled back), 0 promotion rollbacks; final active `v1`, rank 4, 17.20M params; 6 verified stream repairs distilled.
- **Backward transfer:** cumulative locked after stage A `2/3` tasks (score `.667`, `8/12` checks); after stage B `2/6` (score `.333`, `8/24` checks) — BWT/forgetting `0` (stage-A locked tasks unchanged at final; stage-B tasks remain unlearned because the stage-B edit was rejected — do-no-harm kept `v1` rather than regressing stage A or keeping a non-improving stage-B adapter).
- **Retention audit:** base 46/48 (95.8%), NLL `.0640`, heldout `2.609`, replay `2.132`; NME final `v1` **47/48 (97.9%)**, NLL `.0248` (down from `.0640`), heldout `1.593` (down from `2.609`), replay QA `.011` (trained-on, audit-only). Candidates stayed within guards (cap 46–47/48, NLL `.0248–.1429`, deltas ≤ `.0789 < .15`).
- **Honest limits:** single seed, 6 locked tasks / 24 checks → wide CIs (pass lower bound 0, score CI crosses 0); only stage A promoted (AdapterStore locked tasks stay 0/4; stage-B candidate regressed old-dev on attempt 0 and failed new-dev on attempt 1); `diff_line_counts` stays failed 0/4; the suite uses the real private `nme.idle_sleep` API but authored workflow tasks and 4 hidden tests per task, not arbitrary repo PRs; context distillation requires a wake context that can be stripped from the sleep prompt, and the 48-step lr `1e-3` recipe was calibrated on dev probes (never locked); 6/8 stream tasks pass visible pytest and hidden pass is 62.5% (stage A 50%, stage B 75%) — verified episodes are visible-pytest verified by design and one (`log_verified_repair`) misses one hidden check.
- **Cost / VRAM / time:** 4-bit NF4 Qwen2.5-Coder-14B-Instruct, 10.04 GB base, 336 wrappers, rank 4 (17.20M params). Full run **1,447.7 s (~24 min)** including 18.1 s load; peak VRAM **12.03 GB** (stage-A wake generation; tunes 11.41–11.48 GB; locked evals 10.43–10.51 GB). Frozen locked eval 99.7 s wall (71.9 s gen); NME final locked eval 86.1 s (57.9 s gen); two sleep cycles 483.8 s + 417.2 s (tunes 116–126 s each plus gate/retention evaluations).

**Executable verification:** `tests/test_hybrid_repo_api.py` (suite structure + API visibility, real source excerpt executes, real-pytest reference-pass/buggy-fail for all 20 tasks, extraction/prompt/solve-retry helpers, context-distillation stripping), `tests/test_repo_api_experiment.py` (CPU fake-backbone end-to-end driver: retries, episodes logged without API source, strict gate + promotion, BWT, saved store), and `tests/test_hybrid_ablation.py` (stagewise pair helper). Full suite **254 passed**. Reproduce:

```bash
PYTORCH_ALLOC_CONF=expandable_segments:True OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 USE_HUB_KERNELS=NO \
  uv run python scripts/repo_api_experiment.py \
  --tune-steps 48 --retry-attempts 2 \
  --out results/repo_api/qwen25_coder_14b/summary.json
```

Takes ~1,448 s on the RX 9070 XT with the GPU free; summary at `results/repo_api/qwen25_coder_14b/summary.json`, log at `results/repo_api/qwen25_coder_14b/run.log`, context-distilled episodes at `results/repo_api/qwen25_coder_14b/sleep_episodes.jsonl`, runner state under `idle_sleep_state/` (adapter `.pt` files gitignored).

### 5.79 Local OpenAI-compatible serving loop for the active idle-sleep adapter: chat completions, real-pytest repair logging, live hot-swap

Upgrade 3 makes `IdleSleepRunner` a usable local dev service (`nme/idle_sleep_server.py` + `scripts/idle_sleep_server.py`; stdlib `ThreadingHTTPServer`, no web framework):

- `GET /health`, `GET /v1/models`: served adapter, active pointer, generation, request/swap counters; the model entry reports the active adapter.
- `POST /v1/chat/completions`: OpenAI-compatible (`choices[0].message.content`, `usage`, `model`), greedy local generation with the chat template; an `nme` extension carries active adapter/generation/swapped; optional `metadata.buggy_code` + `metadata.test_code` runs real pytest and logs a `SleepEpisode`.
- `POST /v1/repair`: local repair hook — builds the repair prompt from `buggy_code` + `test_code` (or custom messages/prompt), generates with the active adapter, extracts the fenced code block, runs `RealPytestVerifier`, computes `make_patch_diff`, appends the episode with the real `verifier_pass` (pass or fail), and returns `{completion, code, verifier, episode_id, logged_episode, nme}`.
- **Hot-swap:** before `/health`, `/v1/models` and every completion, the server re-reads `AdapterStore.active.json`; when the pointer names a different adapter it loads `adapters/<name>.pt` (`load_adapter_file` → `load_adapter_state`), appends to `adapter_swaps.jsonl`, and serves the new adapter without restart. Missing adapter files return a clean 500 / `degraded` health instead of crashing.
- **Audit logs:** `served_requests.jsonl` (endpoint, active adapter, generation, swapped, prompt/completion sizes, verifier pass, episode id, prompt hash) and `adapter_swaps.jsonl` under the state dir; repair episodes go to the same JSONL consumed by `idle_sleep_runner.py run-once`/`daemon`, closing the daily-use → sleep → serve hot-swap loop.
- **GPU smoke test (real Qwen2.5-Coder-14B-Instruct + `LocalServingState` over HTTP on 127.0.0.1):** real 4-bit Qwen2.5-Coder-14B-Instruct with `LocalServingState` over HTTP on `127.0.0.1` (rank-2 v0 saved to `adapters/v0.pt`, identical-weights `v1` file for swap; artifact `results/idle_sleep_server/smoke.json`): 18.0 s load; `GET /health` → `ok`, active `v0`; `GET /v1/models` → id `Qwen/Qwen2.5-Coder-14B-Instruct`, `active_adapter: v0`, generation 0; `POST /v1/chat/completions` ("reply ready", max 24 tokens) → HTTP 200, content `ready`, usage 37 prompt / 1 completion tokens, 4.0 s; `POST /v1/repair` (`def add(a, b): return a - b` + real test `add(1, 2) == 3`) → model emitted `def add(a, b): return a + b`, real pytest **1/1 passed**, episode logged (`verified: true`, diff `-    return a - b` / `+    return a + b`), 3.8 s; after `active.json` was set to `v1` (generation 1) while the server kept running, the next chat request reported `active_adapter: v1`, `swapped: true`, generation 1; `/health` then showed `requests_served: 3`, `adapter_swaps: 1`; `served_requests.jsonl` logged 3 requests (v0, v0, v1) and `adapter_swaps.jsonl` 1 swap. Total smoke **27.1 s**.
- **Honest limits:** single-process local dev server bound to 127.0.0.1 with no TLS/auth (do not expose publicly), greedy only (`temperature`/`n` ignored), no streaming or tool calls, model calls serialized under a lock; the CLI loads the full 4-bit model eagerly at startup.
- **Executable verification:** `tests/test_idle_sleep_server.py` (models/health/chat OpenAI shapes + token usage; live v1→v2 hot-swap with swap/request logs; `/v1/repair` and chat-metadata real-pytest pass/fail outcomes logged as verified/unverified `SleepEpisode`s with unified diffs; 404/400/500 + missing-adapter degradation) — 3 tests. Full suite **254 passed**. Reproduce:

```bash
# terminal 1: serve the active adapter (point --state-dir/--episodes at any AdapterStore)
PYTORCH_ALLOC_CONF=expandable_segments:True OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 USE_HUB_KERNELS=NO \
  uv run python scripts/idle_sleep_server.py \
  --state-dir results/idle_sleep/state --episodes results/idle_sleep/episodes.jsonl --port 8765

# terminal 2: OpenAI-compatible chat + real-pytest repair hook
curl -s http://127.0.0.1:8765/health
curl -s http://127.0.0.1:8765/v1/models
curl -s http://127.0.0.1:8765/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model": "nme-qwen", "messages": [{"role": "user", "content": "Say hi"}]}'
curl -s http://127.0.0.1:8765/v1/repair -H 'Content-Type: application/json' \
  -d '{"buggy_code": "def add(a, b):\n    return a - b\n",
       "test_code": "from solution import add\ndef test_add():\n    assert add(1, 2) == 3\n",
       "task_id": "local-add", "stage": 0}'
```

Any OpenAI-compatible client can point its base URL at `http://127.0.0.1:8765/v1`; promotions written by `idle_sleep_runner.py run-once`/`daemon` are picked up on the next request (smoke artifact: `results/idle_sleep_server/smoke.json`).

---

## 6. Resource use and constraints

- **Compute:** the NME core remains CPU NumPy; an optional PyTorch GPU path is installed. DQN training runs in one process (~78 s); the
  7-policy locked meta-test takes ~105 s. Hindsight training takes ~60-98 s in one process
  (~81 s for the reported value variant), plus a single-policy meta-test evaluation. The blend
  alpha sweep + locked-test evaluation takes under a minute; the scenario suite (now 8 scenarios
  x 4 policies) takes roughly 1-2 min; each curriculum attempt takes ~1-2 min; the validation-gate
  zero-shot sweep takes ~30 s and the gated training sweeps take ~2-3 min on 2-4 workers. The
  physics ladder trains one editor per rung and took ~275 s for all five rungs (all mastered) in one
  process; the two-body stress run (4 controllers x 7 radii x 2 eval seeds) took ~80 s on 4 workers.
  The interaction-policy ensemble evaluation (§5.52) takes ~6 s on one CPU thread (base-learner fit
  + two ensemble policies on 64 locked tasks); the multi-seed cost-conditioned NME-trajectory FQI
  run (§5.58: 3 seeds x 64 training tasks, 64 dev tasks, 64 locked tasks, 4 regimes, 10 locked
  policies) takes ~135 s (~2.3 min) on one CPU thread; the §5.59 all-regime dev selection run
  (3 seeds, 128 dev tasks x 4 regimes = 512 dev pairs, per-regime routing, 11 locked policies)
  takes ~157 s (~2.6 min) on one CPU thread; the §5.60 5-seed success-aware two-locked-suite run
  (128 dev tasks x 4 regimes, 2 x 64 locked tasks, 14 locked policies per suite) takes ~259 s
  (~4.3 min) on one CPU thread; the §5.61 3-dev-suite / 5-seed two-locked-suite run (192 dev
  tasks, 768 dev pairs, 5 training seeds, 2 x 64 locked tasks, weight sweep) takes ~281 s
  (~4.7 min) on one CPU thread; the §5.62 verifier-backed code-repair transfer evaluation (24
  tasks, 256 support / 32 query-hint / 128 hidden-test instances, 10 policies x default/mixed
  regimes) takes ~7 s on one CPU thread (5.7 s on fresh seed 961000); the visible-candidate
  feature-mode run takes ~2.6 s per seed; the §5.65 visible-partial run takes ~5-6 s per seed;
  the §5.63 server-hardening verification script (5 checks
  including a TLS handshake and self-signed cert generation) takes ~0.06 s on one CPU thread; the
  §5.66 remote live-memory check (10 checks over Redis-style/Postgres-style reference clients)
  takes ~0.04 s on one CPU thread; the §5.67 production wrapper/locking/rotation check (7 checks
  over local driver doubles) takes ~0.05 s on one CPU thread; the §5.68 verifier-backed physics
  hypothesis-transfer evaluation (24 tasks, 256 support / 32 query-hint / 64 hidden-test
  instances, 10 policies x default/mixed regimes) takes ~15 s per seed on one CPU thread; the
  §5.69 feature-mode runs take ~16 s (base), ~9 s (physics_normalized) and ~4.5 s
  (visible_evidence) per seed on one CPU thread; the §5.70 physics-specific FQI train/dev/locked
  run (3 train seeds × 3 rounds × 300 steps, 2 dev + 2 locked suites, 12 policy references)
  takes ~93 s on one CPU thread; the §5.71 non-binary self-editing transfer run (64 tasks/domain
  × source gravity/target drag/hard bounce × 5-6 policies + 2000 bootstrap resamples) takes ~72 s
  on one CPU thread; the §5.72 verifier-aligned bounce run (same 64 tasks/domain + static MLP
  widths 8/10 at 480 Adam steps + new controller, 2000 bootstrap resamples) takes ~133 s, with
  teacher distillation taking ~7 s; the §5.73 hybrid LLM adapter runs take ~703 s
  (Qwen2.5-Coder-14B attention-only dense, 163 s load, 10.0 GB base VRAM, 12.0 GB tune peak),
  ~1681 s (OLMoE-1B-7B MoE, 12 s load, 4.3 GB base, 5.5 GB tune peak) and ~1137 s (dense
  full-linear strong follow-up, 17.2M adapter params, 12.3 GB tune peak) on the RX 9070 XT
  (17.1 GB usable VRAM, ROCm 10.2, torch 2.9.1+rocm7.13, transformers 5.27.1, bitsandbytes
  0.51.0); the §5.74 dense 14B continual sleep-distillation run (80-task 4-stage benchmark,
  32 locked tasks/184 hidden checks, frozen/retrieval/static-sequential/static-joint baselines,
  audited retention probes and gated NME tune/grow/prune stream) takes ~4185 s (~70 min) with
  18.8 s warm load, 10.0 GB base allocated, 11.2 GB final process peak (12.8 GB static-joint
  training peak; NME stream alone ~2596 s, solve generation 137 s over 16 stream tasks, final
  locked eval 255.7 s wall); the §5.75 real repo-slice suite + local idle runner run (24 tasks:
  8 stream/4 dev/4 probation/8 locked, 42 hidden checks, max_seq_len 3072 / max_new_tokens 1024,
  chunked causal-LM loss) takes ~6,104 s (~102 min) with 18.3 s warm load, 10.04 GB base
  allocated, 14.18 GB static-joint training peak (NME tune candidates 12.43–14.12 GB; generation
  peaks 11.68–12.25 GB; frozen locked eval 547 s, static-joint training 116 s + locked eval
  527 s, NME four stages 4,844 s); the §5.76 Static Joint + Replay/Anchor ablation on the §5.74
  32-task suite takes ~436 s (~7.3 min) with 18.0 s load, 10.04 GB base allocated, 11.69 GB
  tune peak (32 joint steps 111 s + locked eval 245 s); the §5.77 stage-wise + replay/anchor
  ungated ablation on the same 32-task suite takes ~439 s with 17.7 s load, 11.66 GB tune peak
  (four 8-step tunes 102 s + final locked eval 232 s); the §5.78 repo-API adaptation run (20
  tasks over the private nme.idle_sleep API; 8 stream/4 dev/2 probation/6 locked, 4 hidden checks
  each, 48-step context-distilled sleep tunes at lr 1e-3, rank 4) takes ~1,448 s (~24 min) with
  18.1 s warm load, 10.04 GB base, 12.03 GB peak (wake generation; tunes 11.41–11.48 GB; frozen
  locked eval 100 s, NME final 86 s wall); the §5.79 local server smoke test (real model + HTTP
  chat/repair/hot-swap) takes ~27 s with 18.0 s load; the
  two additional NME-trajectory
  interaction-policy seeds (§5.51) take ~71-72 s each on one CPU
  thread; the §5.50 live candidate-quality runs take ~76 s (main stream, JSONL), ~76 s (SQLite parity)
  and ~184 s (~3.1 min) for the multi-seed stress on 2 workers; the §5.53 proximity-gate runs take
  ~68 s (main stream), ~61 s (SQLite parity) and ~167 s (~2.8 min) for the stress on 2 workers; the
  §5.54 hard_unseen curriculum runs take ~263 s (dev seeds 0-2), ~272 s (validation seeds 3-5) and
  ~55 s for the validation baseline on 2 workers; the §5.55 radial-poly h5 hard curriculum runs
  take ~165 s (dev seeds 0-2) and ~152 s (validation seeds 3-5) on 2 workers; the §5.56
  radial_poly->fourier fallback runs take ~169 s (dev) and ~155 s (validation) on 2 workers; the
  §5.57 radial_poly->grid runs take ~160 s (dev) and ~167 s (validation) on 2 workers; the
  §5.42 trust-region runs listed earlier remain
  historical artifacts from the single 24-task probation suite.
  The multi-tenant privacy threat-model script (8 isolated checks: auth, JSONL/SQLite isolation,
  private-vs-shared replay, encryption, retention, export/deletion, poisoning/non-leakage) takes
  ~0.4 s on one CPU thread.
  The NME-trajectory interaction-policy FQI benchmark (64 training + 64 held-out interactive tasks, 3 rounds x 400 env steps, NME base fits, 6-policy evaluation) takes ~64 s (~1.1 min) on one CPU thread; the 3-seed unit-tested code-repair adapter benchmark (40 source tasks, 32-D frozen backbone, 12 locked target tasks with hidden Python unit tests, 5 policies) takes ~29 s (~0.5 min) on one CPU thread; the wider-menu extended NME benchmark (1,200 meta-train episodes, 10 actions, 21 features; 8 policies on 192 locked meta-test tasks) takes ~252 s (~4.2 min; 127.6 s training, 123.7 s evaluation) on one CPU thread; the 3-seed verifier-backed physics adapter benchmark (40-task frozen backbone, 120 hindsight teacher tasks + 600 imitation steps + 800 imitation-regularized DQN episodes per seed, 8 policies on 12 locked shifted-radius tasks, 16 dev tasks) takes ~438 s (~7.3 min; ~6 s backbone + ~38-51 s teacher collection + ~0.25 s imitation + ~85-95 s DQN + ~6-9 s evaluation per seed) on one CPU thread, and its small-data/initial-rank-2 sleep regime takes ~212 s (~3.5 min); the hybrid frozen-backbone benchmark (160-task 32-unit backbone pretraining + 1,200 meta-train episodes on 32-D features + 9 policies/linear probe on 192 locked tasks) takes ~248 s (~4.1 min; 3.3 s backbone, 100.0 s training, 143.9 s evaluation) on one CPU thread; the consolidation evaluation over 9 suites x 3 editors took ~1 min on 6 workers; the original
  hardened live loop simulation (50 requests + 6 background updates with live hindsight + rollback,
  gate and probe evaluations, compaction) took ~42 s in one process and the original stress ~67 s
  on 3 workers; the trust-region + combined gate/confirmation main stream takes ~69 s (~1.2 min),
  its SQLite parity run ~62 s, and the multi-seed stress ~178 s (~3.0 min) on 2 workers (latest
  single runs; timings vary with machine load);
  diffusion
  training + 5-controller benchmark (value-guided critic) takes ~80 s; the Snake game-policy
  smoke test takes ~61 s; MiniGrid behavior cloning takes ~9 s, BabyAI object-policy training
  ~8 s, and slot-shared target-scorer+planner runs ~10-23 s on the ROCm GPU (two selectors for PutNext); the Sokoban planner/random/BC benchmark takes ~17 s (~3 s without BC), the Sokoban D4-augmented DAgger benchmark takes ~281 s (~4.7 min), the learned-heuristic Sokoban planner benchmark (300 training levels, 288k augmented states, 12 epochs; 100 held-out levels x 3 weights + DAgger eval) takes ~66 s on the ROCm GPU, the learned push-subgoal policy benchmark (300 training levels, 120 solvable states/level -> 36,000 states / 184,901 push candidates, 8x D4 -> 1,479,208 candidates, 20 epochs; validation/test greedy + DFS caps + saved distance-heuristic A* baseline) takes ~362 s (~6.0 min; 9.7 s data, 2.1 s augmentation, 340.1 s training) on the ROCm GPU, the NME grow/tune/stop Sokoban push-subgoal benchmark (60 training-family levels -> 30,804 candidates; 3 seeds x 4 sessions x 8 edit rounds, 150 inner steps; validation/test 100 levels each) takes ~127 s (~2.1 min; 2.1 s data, 117.8 s training+eval, 3.5 s saved push-MLP baseline) on one CPU thread (single-thread BLAS), the NME 5×5→6×6 Sokoban transfer benchmark (100 validation + 100 test 6×6 two-box levels, 3 zero-shot seeds, one-seed fresh/adapted 6×6 NME probe, 30-level 6×6 three-box stress) takes ~122 s (~2.0 min; includes an 80.3 s adaptation probe and stress) on one CPU thread (single-thread BLAS), the full-213-dim NME push-Q benchmark (60 training-family levels -> 30,804 candidates, 8x D4 -> 246,432 candidates; 3 seeds x 4 sessions x 8 edits, 100 inner steps; validation/test 100 levels each) takes ~136 s (~2.3 min; 2.4 s data, 0.5 s augmentation, 129.5 s training+eval) on one CPU thread (single-thread BLAS), the error-guided full-213 NME benchmark takes ~132 s (~2.2 min; 2.5 s data, 0.5 s augmentation, 125.6 s training+eval), the compact-vs-full single/ensemble evaluation takes ~23 s on one CPU thread (single-thread BLAS), the NME residual distance-heuristic benchmark (300 levels / 48,000 states; 3 seeds x one 8-action session, 500 inner steps; 100 validation + 100 test levels) takes ~91 s (~1.5 min) on one CPU thread (single-thread BLAS), the two-layer distilled heuristic benchmark (48,000 states -> 384,000 D4 states, 20,000 train / 4,000 gate, 40 epochs; 100 validation + 100 test levels) takes ~58 s on the ROCm GPU (10.3 s student training, 15.4 s test heuristic inference), the genuinely growing two-layer NME residual benchmark (same 48,000/384,000 D4 state data, 20,000 train / 4,000 gate; 3 seeds x prefit + 6 gated edits, 100 test levels) takes ~266 s (~4.4 min; 53-68 s training per seed) on the ROCm GPU, and the 6×6 three-box growing two-layer NME residual benchmark (7,800 base states -> 62,400 D4 states, 20,000 train / 4,000 gate; 3 seeds, 50 validation + 100 test levels) takes ~823 s (~13.7 min) on the ROCm GPU, the box-aware 7×7 three-box NME residual probe (5,200 base states -> 41,600 D4 states, 20,000 train / 4,000 gate; single seed, 30 validation + 50 test levels) takes ~499 s (~8.3 min) on the ROCm GPU, the box-aware 6×6 four-box search-gated probe (1,600 base states -> 12,800 D4 states, 8,000 train / 2,000 gate; single seed, 15 validation + 30 test levels) takes ~519 s (~8.7 min) on the ROCm GPU, the hybrid four-box gate run takes ~491 s (~8.2 min), the learned four-box edit-controller benchmark (25 controller candidates + 3 final seeds x 2 steps x 5 candidates, 15 validation + 30 test levels) takes ~2,754 s (~45.9 min) on the ROCm GPU, the continuous-control racing benchmark (60 demo tracks + 100 held-out tracks for expert/random/BC) takes ~21 s on one CPU thread, the interactive retry/hint benchmark (64 tasks x 7 regimes) takes ~128 s on one CPU thread, the learned ask/hint/retry/stop FQI policy benchmark (64 tasks, 1,200 env steps) takes ~250 s (~4.2 min) on one CPU thread, the NME grow/tune/stop interactive learner benchmark (64 tasks x 7 regimes, observed gate) takes ~7 s on one CPU thread (~17 s for the holdout-gate ablation), the NME-learner-under-FQI cross-evaluation takes ~7 s on one CPU thread, and the cost-conditioned FQI policy benchmark (64 tasks, 4 regimes, 1,200 env steps + mixed-regime evaluation) takes ~232 s (~3.9 min) on one CPU thread (tiny per-task nets are faster on CPU than GPU). All dev work used at most 4-6
  single-core workers; the replay ablation uses 4 workers for about two
  minutes. Peak RAM is far under 1 GB. The RX 9070 XT is not used by the tiny core models: their
  matrices are small (max ~24 hidden units) and Python/NumPy overhead dominates, so GPU kernels
  would add latency without benefit. It is now wired for the larger PyTorch workloads (game
  policies, vision encoders, small backbones): the ROCm smoke test runs an MLP training loop
  **~49-57× faster** than CPU on this machine, and the same code selects an RTX/CUDA machine
  automatically.
- **Storage:** all code, results, and controller weights live under `~/Work/self-improving-net`;
  `results/` totals ~14 MB including dev/ablation/curriculum/gate/consolidation/live/diffusion/physics/game artifacts. `/mnt/ssd112` was not touched; it is not
  useful until replay buffers, datasets, or checkpoints outgrow RAM. (It also contains unrelated
  recovery data, so it should not be treated as blank scratch space.)
- **Share of the machine:** well below the 90% cap at all times (1-6 CPU cores used during sweeps,
  4 for the replay ablation; the GPU is used only by the optional PyTorch smoke/GPU workloads).
- **Dependencies:** Python >= 3.11, NumPy >= 2.0, cryptography >= 42 (AES-GCM at-rest encryption),
  pytest for tests (managed by `uv`); PyTorch is an optional GPU dependency, installed separately
  for ROCm or CUDA (see below).

### NME-small target (local machine profile)

**NME-small** is the version that should run on a regular local computer: **32 GB system RAM and
16 GB VRAM** (using the full budget is acceptable; our current development machine is slightly
above that target, so training here may temporarily exceed it). Larger NME variants are only for
funded server deployments; the repo's prototype is intentionally the smallest reference point:
CPU-only NumPy, peak RAM far below 1 GB, weights a few kilobytes, and no GPU requirement. As
capacity grows, keep the same local-first budget: weights + optimizer state + activations within
~16 GB VRAM, datasets/replay/context within ~32 GB RAM, and no hidden dependency on a datacenter.

### Optional PyTorch GPU setup (ROCm or CUDA)

The optional device layer (`nme/device.py`) uses PyTorch's `torch.cuda` API on **both** AMD/ROCm
and NVIDIA/CUDA, so model code does not branch by vendor; `device_report()` records `rocm` vs
`cuda`, and `NME_DEVICE=auto|cpu|cuda|rocm|mps` selects hardware per machine. The core NumPy NME
does not require PyTorch.

Verified on this machine (RX 9070 XT, gfx1201):

```bash
uv pip install --python .venv/bin/python   --index-url https://repo.amd.com/rocm/whl/gfx120X-all/   "torch==2.9.1+rocm7.13.0"
uv run python scripts/gpu_smoke.py          # devices + MLP train; ~49-57x CPU speedup
NME_DEVICE=cpu uv run python scripts/gpu_smoke.py
```

Hybrid 4-bit LLM adapters (§5.73–§5.74) additionally use `transformers==5.27.1`, `peft==0.22.0`,
`accelerate==1.16.0`, `safetensors==0.8.0`, `huggingface-hub==2.7.0` and `bitsandbytes==0.51.0`
(declared in the `hybrid` optional dependency group of `pyproject.toml`, installed into `.venv`;
torch/ROCm wheel installed separately above; not needed for the NumPy core or non-hybrid tests):

```bash
uv pip install --python .venv/bin/python "transformers==5.27.1" "peft==0.22.0" "accelerate==1.16.0" "safetensors==0.8.0" "huggingface-hub==2.7.0" "bitsandbytes==0.51.0"
.venv/bin/hf download Qwen/Qwen2.5-Coder-14B-Instruct     # ~30 GB
.venv/bin/hf download allenai/OLMoE-1B-7B-0924-Instruct   # ~14 GB
```

For an NVIDIA RTX machine use the matching official PyTorch CUDA wheel
(`https://download.pytorch.org/whl/cu...`) instead; the Python device code is unchanged. Pin the
wheel to the installed driver/toolkit, then run the same smoke test. Results are written to
`results/gpu/summary.json`.

### Context memory design (state machine + SQLite, not full-history refeeding)

NME is not a transformer prompt model, so there is no giant prompt/KV cache to carry between
requests; its analogue of context is a **durable external state machine plus bounded retrieval**:

- Working state is tiny (18 state/trajectory features + task network/controller snapshot).
- Durable episodic memory lives outside the model: JSONL for readable artifacts or **SQLite**
  (`memory_backend="sqlite"`, `SqliteEpisodicMemory`) for local use, with WAL mode, compact state
  BLOBs, validation/quarantine, reward clipping and compaction/forgetting. SQLite is embedded (no
  daemon), ACID, and easy to ship on a laptop; Redis is a reasonable later backend for a multi-user
  server cache, not needed for NME-small's single-user local mode.
- At request time the model does **not** refeed all previous prompts/episodes: retrieval reads only
  the top-k nearest stored states / a clipped replay slice, and candidate updates are distilled
  into new controller/hindsight snapshots. Old context stays on disk and can be re-queried on demand.
- The Qwen-style lesson we borrow is "keep context compact and external rather than replaying
  everything"; we do not rely on any unverified release-specific attention trick. If NME later grows
  transformer-style encoders, compact latent/KV memory (per-user, bounded) would fit the same budget.

### Privacy / multi-user separation (local boundary implemented in §5.49; public server still gated)

**NME-small local live mode now requires explicit tenant/conversation scoping.** §5.49 implements the
local-first multi-tenant boundary in `nme/privacy.py` + `nme/live.py`:

1. **Server-owned namespaces and sessions (local):** `TenantScope(tenant_id, conversation_id)` is
   required by memory backends and `LiveEngine`, with safe-identifier validation and per-scope
   directories. `TenantAuth` issues opaque random tokens stored only as SHA-256 hashes, resolves the
   scope server-side, rejects client-supplied owner-ID mismatches, and supports expiry/revocation.
   Every memory read/write, retrieval query, replay sample, export, deletion, compaction, snapshot
   and audit record is scoped by owner.
2. **Private vs shared learning:** private episodes never leave their scope's memory/retrieval or
   per-scope snapshots. Global/shared replay (`LiveConfig.shared_only_training=True`) uses only
   synthetic fresh tasks plus explicitly opt-in `share=True` episodes; there is no shared snapshot
   file across scopes, so a tenant A promotion cannot leak into tenant B.
3. **Privacy controls (local backends):** optional AES-256-GCM encryption at rest for JSONL lines,
   SQLite task tags/state BLOBs and controller/hindsight snapshots with scope/field-bound AAD and
   `0600` key files; `retention_seconds` expiration; per-scope export via `LiveEngine.export_data()`;
   `LiveEngine.delete_data()`, `delete_conversation_data` and `delete_tenant_data` with
   no-resurrection checks and session revocation; scoped metadata-only audit logs.
4. **Threat-model tests:** `tests/test_privacy.py` (12 tests) plus `scripts/privacy_threat_model.py`
   (8/8 checks, `results/privacy_threat_model/summary.json`) cover cross-user retrieval/replay,
   poisoned private memory, legacy unscoped DB rejection, ciphertext downgrade/cross-scope replay,
   wrong-key handling, deletion/no-resurrection and shared-snapshot non-leakage.

**Server-hardening layer implemented in §5.63 (reference adapters):** `nme/server_security.py`
adds TLS 1.2+ context construction + handshake-tested request gate, identity-provider-based
server-issued sessions, KMS-style envelope keys wrapped per scope (`LocalAesKmsClient` reference),
tenant-scoped S3-style object storage (metadata/traversal checks), and encrypted live-engine
export backups; `scripts/server_hardening_check.py` passes 5/5 checks and `tests/test_server_hardening.py`
adds 5 tests.

**Tenant-aware remote live-memory adapters implemented in §5.66:** `nme/remote_memory.py` provides
`RedisEpisodicMemory` and `PostgresEpisodicMemory` behind the same scoped episodic-memory interface
as local JSONL/SQLite, with mandatory tenant/conversation key prefixes or SQL predicates, per-scope
AES-256-GCM payload encryption, admission validation, private/shared replay, retention, compaction,
export and scoped deletion; `LiveEngine` accepts an injected `memory_backend` and rejects scope
mismatches. `scripts/remote_memory_check.py` passes **10/10 checks in ~0.04 s** across both
backends and `tests/test_remote_memory.py` adds 8 test cases. **§5.67** adds validated production
`RedisConnectionConfig`/`RedisPyClientAdapter` and `PostgresConnectionConfig`/
`PsycopgClientAdapter` wrappers (lazy redis-py/psycopg import, TLS+auth validation, injectable
factories), per-scope RLocks plus redis-py distributed locks and Postgres advisory-lock
transactions with read-modify-write refresh, and atomic `rotate_encryption_key` hooks; its
`scripts/remote_memory_production_check.py` passes **7/7 checks in ~0.05 s** and adds 9 test cases.

**Still required before any production public/shared server deployment:** inject real OIDC/IAM
providers, a real cloud KMS/HSM instead of the local AES adapter, managed TLS
certificates/termination and rate limiting/abuse monitoring, live integration tests with real
installed redis-py/psycopg drivers against TLS-enabled Redis/Postgres services with
pooling/reconnect/retry (the §5.66/§5.67 adapters are verified against local protocol doubles;
SQLite/JSONL remain the local NME-small serving store), persist and roll out key versions through
KMS hooks (including dual-read rotation across replicas), encrypt or minimize store metadata
(ids/counts/metrics/timestamps remain visible), retention/audit policy operations, and an
independent security review/pen-test. Until those services and review are in place, treat this as a hardened
local/prototype multi-tenant stack, not a production public multi-user service.

---

## 7. Reproduce

From `~/Work/self-improving-net`:

```bash
uv sync --dev
uv run pytest -q                              # 254 unit tests (optional GPU/game tests skip without deps)
uv run python scripts/physics_ladder.py       # ~5 min: physics mastery ladder, all 5 rungs (verifier-first gates)
uv run python scripts/physics_two_body_stress.py  # ~1.5 min: multi-seed/multi-radius two-body stress
uv run python scripts/evaluate_consolidation.py  # ~1 min: grow-then-prune before/after on all suites
uv run python scripts/privacy_threat_model.py  # ~0.4 s CPU: 8-check multi-tenant privacy threat model
uv run python scripts/live_loop.py --out-dir results/live_calibrated  # ~68 s: proximity-gated retrieval + 96-task probation
uv run python scripts/live_loop.py --memory-backend sqlite --out-dir results/live_sqlite_calibrated  # ~61 s: SQLite parity
uv run python scripts/live_stress.py --workers 2 --out-dir results/live_stress_calibrated  # ~167 s: proximity-gate stress
uv run python scripts/live_stress.py --conditions hard_unseen --seeds 3,4,5 --workers 2 --curriculum-attempts 1 --curriculum-feature-mode radial_poly --candidate-count 5 --out-dir results/live_stress_hard_features  # ~152 s: radial-poly h5 hard validation
uv run python scripts/live_stress.py --conditions hard_unseen --seeds 0,1,2 --workers 2 --curriculum-attempts 2 --curriculum-feature-mode radial_poly,fourier --candidate-count 5 --out-dir results/live_stress_hard_checker  # ~169 s: Fourier fallback checker run
uv run python scripts/live_stress.py --conditions hard_unseen --seeds 0,1,2 --workers 2 --curriculum-attempts 2 --curriculum-feature-mode radial_poly,grid --candidate-count 5 --out-dir results/live_stress_hard_grid  # ~160 s: grid fallback hard run
uv run python scripts/live_stress.py --conditions hard_unseen --seeds 0,1,2 --workers 2 --curriculum-attempts 3 --update-every 4 --candidate-count 5 --out-dir results/live_stress_hard_curriculum  # ~272 s: §5.54 curriculum validation
uv run python scripts/live_stress.py --conditions hard_unseen --seeds 3,4,5 --workers 2 --curriculum-attempts 0 --candidate-count 1 --update-every 8 --out-dir /tmp/nme_hard_baseline  # ~55 s: hard baseline
# pre-gate §5.50 recipe (historical results/live_quality, live_stress_quality):
uv run python scripts/live_loop.py --no-retrieve-distance-gate --out-dir /tmp/nme_live_pregate
# §5.42 Q-update ablation on the current 96-task probation suite (old results remain historical):
uv run python scripts/live_loop.py --replay-grad-steps 100 --out-dir /tmp/nme_live_q_ablation
# original §5.14 configuration (historical results/live*, 24-task probation / old memory defaults):
uv run python scripts/live_loop.py --trust-region 0 --replay-grad-steps 100 --consolidation-prunes 1 --hindsight-epochs 60 --no-confirmation --no-serving-check --out-dir results/live
uv run python scripts/evaluate_diffusion.py    # ~80 s: value-guided diffusion + denoiser ablation + kept-editor benchmark
uv run python scripts/train_snake.py           # ~1 min: self-contained Snake game-policy smoke test
uv run python scripts/train_racing_bc.py       # ~21 s CPU: racing pure-pursuit/random/BC baselines
uv run python scripts/gpu_smoke.py             # optional: ROCm/CUDA device + MLP smoke (requires torch)
uv sync --extra games                         # optional: MiniGrid/BabyAI game dependencies
uv run python scripts/train_minigrid_bc.py     # ~10 s: MiniGrid oracle demos + PyTorch behavior clone
uv run python scripts/train_babyai_bc.py       # ~10 s: BabyAI object-centric 99/100 BC baseline
uv run python scripts/train_babyai_bc.py --arch image --epochs 40  # image-MLP 90/100 ablation
uv run python scripts/train_babyai_target_planner.py --env BabyAI-GoToLocalS5N2-v0  # 100/100 task
uv run python scripts/train_babyai_target_planner.py --env BabyAI-GoToDoor-v0       # 100/100 task
uv run python scripts/train_babyai_target_planner.py --env BabyAI-OpenDoor-v0 --episodes 2000 --epochs 150  # 100/100 task
uv run python scripts/train_babyai_target_planner.py --env BabyAI-PickupLoc-v0  # 97/100 task
uv run python scripts/train_babyai_target_planner.py --env BabyAI-PutNextLocalS5N3-v0 --transfer-env BabyAI-PutNextLocalS6N4-v0  # 100/100 task; 100/100 zero-shot S6N4
uv run python scripts/train_sokoban_bc.py     # ~17 s: Sokoban 5x5 2-box planner/random/BC baselines
uv run python scripts/train_sokoban_dagger.py  # ~4.7 min: Sokoban D4 augmentation + 2 DAgger rounds + TTA evals
uv run python scripts/train_sokoban_heuristic.py  # ~66 s GPU: learned heuristic-guided Sokoban planner vs BFS/Manhattan/DAgger
uv run python scripts/train_sokoban_push_policy.py  # ~6 min GPU: learned box/push-subgoal Q-policy vs greedy/DFS/BFS/distance A*
uv run python scripts/train_sokoban_nme.py  # ~2.1 min CPU: NME grow/tune/stop Sokoban push-subgoal selector (3 seeds)
uv run python scripts/eval_sokoban_nme_larger.py  # ~2.0 min CPU: zero-shot 5x5->6x6 two-box NME transfer + 3-box stress
uv run python scripts/train_sokoban_nme_full.py  # ~2.1 min CPU: full 213-dim NME push-Q edits with D4 augmentation
uv run python scripts/train_sokoban_nme_full.py --birth-mode error_grad_first --out-dir results/sokoban_nme_full_egf  # ~2.2 min CPU
uv run python scripts/eval_sokoban_nme_ensemble.py  # ~23 s CPU: compact vs full-213 single/ensemble evaluation
uv run python scripts/train_sokoban_nme_heuristic.py  # ~1.5 min CPU: NME residual distance heuristic vs Manhattan/BFS
uv run python scripts/train_sokoban_distill_heuristic.py  # ~1 min GPU: two-layer distilled §5.28 distance heuristic
uv run python scripts/train_sokoban_nme_two_layer.py  # ~4.4 min GPU: growing two-layer NME residual heuristic
uv run python scripts/train_sokoban_nme_two_layer_larger.py --val-episodes 50  # ~13.7 min GPU: 6x6 three-box growing NME residual
uv run python scripts/train_sokoban_nme_two_layer_7x7.py  # ~8.3 min GPU: box-aware 7x7 three-box NME residual probe
uv run python scripts/train_sokoban_nme_two_layer_4box.py  # ~8.7 min GPU: 6x6 four-box box-aware/search-gated NME
uv run python scripts/train_sokoban_nme_two_layer_4box_hybrid.py  # ~8.2 min GPU: hybrid MSE/search-gated four-box NME
uv run python scripts/train_sokoban_nme_4box_controller.py  # ~46 min GPU: learned edit controller + isolated growth on four-box NME
uv run python scripts/train_interactive_benchmark.py  # ~2.1 min CPU: 7-regime retry/hint/question benchmark
uv run python scripts/train_interactive_policy.py  # ~4.2 min CPU: learned ask/hint/retry/stop FQI policy
uv run python scripts/train_interactive_nme.py  # ~7 s CPU: NME grow/tune/stop learner vs MLP (observed gate)
uv run python scripts/eval_interactive_nme_policy.py  # ~7 s CPU: NME learner under learned FQI policy vs MLP
uv run python scripts/train_interactive_nme_policy.py  # ~64 s CPU: FQI trained from scratch on NME learner trajectories (seed 700000)
uv run python scripts/train_interactive_nme_policy.py --train-seed 701000 --out-dir results/interactive_nme_policy_trained_seed701000  # ~71 s, seed 2
uv run python scripts/train_interactive_nme_policy.py --train-seed 702000 --out-dir results/interactive_nme_policy_trained_seed702000  # ~72 s, seed 3
uv run python scripts/eval_interactive_nme_ensemble.py  # ~6 s CPU: Q-average/vote ensemble on locked tasks
uv run python scripts/train_interactive_nme_cost_policy.py  # ~135 s CPU: multi-seed cost-conditioned NME FQI + dev selection + locked eval
uv run python scripts/train_interactive_nme_cost_policy.py --mlp-behavior-random-prob 0.2 --out-dir results/interactive_nme_cost_policy_regime  # ~157 s: all-regime dev selection + per-regime routing + cost-MLP behavior
uv run python scripts/train_interactive_nme_cost_policy.py --train-seeds 700000,701000,702000,703000,704000 --dev-seeds 930000,931000,932000 --dev-per-kind 16 --selection-metric success_aware --success-weight 0.5 --selection-protocol per_regime --mlp-behavior-random-prob 0.2 --second-eval-seed 950000 --out-dir results/interactive_nme_cost_policy_multidev  # ~281 s: 5-seed, 3-dev-suite weight validation
uv run python scripts/eval_interactive_nme_verifier_transfer.py --out results/interactive_nme_verifier_transfer/summary.json  # ~7 s: verifier-backed code-repair hidden-test transfer (base 32-D)
uv run python scripts/eval_interactive_nme_verifier_transfer.py --seed 961000 --out results/interactive_nme_verifier_transfer/summary_seed961000.json  # ~6 s: fresh verifier seed
uv run python scripts/eval_interactive_nme_verifier_transfer.py --seed 960000 --feature-mode visible_candidate --out results/interactive_nme_verifier_transfer_visible/summary_seed960000.json  # ~2.6 s: visible-candidate feature ceiling
uv run python scripts/eval_interactive_nme_verifier_transfer.py --seed 960000 --feature-mode visible_partial --out results/interactive_nme_verifier_transfer_partial/summary_seed960000.json  # ~5.8 s: partially observable verifier mode
uv run python scripts/server_hardening_check.py  # ~0.06 s: 5-check TLS/auth/KMS/object-store/encrypted-backup verification
uv run python scripts/remote_memory_check.py  # ~0.04 s: 10-check Redis-style/Postgres-style tenant-scoped live-memory verification
uv run python scripts/remote_memory_production_check.py  # ~0.05 s: 7-check production wrappers/locks/transactions/key rotation
uv run python scripts/eval_interactive_nme_physics_verifier_transfer.py  # ~15 s: verifier-backed gravity->drag physics transfer (seed 970000)
uv run python scripts/eval_interactive_nme_physics_verifier_transfer.py --seed 971000 --out results/interactive_nme_physics_verifier_transfer/summary_seed971000.json  # ~15 s
uv run python scripts/eval_interactive_nme_physics_verifier_transfer.py --seed 972000 --out results/interactive_nme_physics_verifier_transfer/summary_seed972000.json  # ~15 s
uv run python scripts/eval_interactive_nme_physics_verifier_transfer.py --seed 973000 --feature-mode base --out results/interactive_nme_physics_verifier_transfer_features/summary_base_seed973000.json  # ~16 s
uv run python scripts/eval_interactive_nme_physics_verifier_transfer.py --seed 973000 --feature-mode physics_normalized --out results/interactive_nme_physics_verifier_transfer_features/summary_physics_normalized_seed973000.json  # ~9 s
uv run python scripts/eval_interactive_nme_physics_verifier_transfer.py --seed 973000 --feature-mode visible_evidence --out results/interactive_nme_physics_verifier_transfer_features/summary_visible_evidence_seed973000.json  # ~4.5 s (seeds 974000/975000 use the same command with --seed)
uv run python scripts/train_interactive_nme_physics_policy.py  # ~93 s: physics-specific FQI + dev/locked verifier evaluation
uv run python scripts/eval_physics_self_edit_transfer.py  # ~72 s: non-binary self-editing transfer (64 tasks/domain + bootstrap CIs)
uv run python scripts/train_physics_bounce_contact_controller.py  # ~7 s: verifier-aligned bounce teacher distillation
uv run python scripts/eval_physics_self_edit_transfer.py --gate-objective verifier_aligned --contact-weight 4 --bound-weight 2 --speed-weight 1 --action-cost 0.005 --synapse-cost 0.0005 --neuron-cost 0.005 --reward-scale 5 --reward-clip 10 --bounce-controller results/physics_self_edit_transfer/contact_controller.npz --out results/physics_self_edit_transfer/verifier_aligned_summary.json  # ~133 s: bounce gate + static MLP baselines
uv run python scripts/train_interactive_cost_policy.py  # ~3.9 min CPU: cost-conditioned FQI policy + mixed-regime benchmark
uv run python scripts/train_nme.py            # ~3 min: trains DQN NME, evaluates baselines, saves results/
uv run python scripts/train_extended_nme.py   # ~4.2 min CPU: 10-action wider-menu NME + locked meta-test
uv run python scripts/train_hybrid_nme.py     # ~4.1 min CPU: frozen backbone + NME-managed plastic adapter
uv run python scripts/train_physics_adapter_nme.py  # ~7.3 min CPU: 3-seed physics adapter + stabilized distilled DQN + hindsight benchmark
uv run python scripts/train_physics_adapter_nme.py --n-train 24 --initial-rank 2 --out-dir results/physics_adapter_sleep  # ~3.5 min CPU: sleep/pruning regime
uv run python scripts/train_code_adapter_nme.py  # ~29 s CPU: 3-seed unit-tested code-repair adapter benchmark
uv run python scripts/train_hindsight.py      # ~2 min: trains hindsight value editor + locked meta-test
uv run python scripts/evaluate_blend.py       # ~1 min: alpha sweep + locked test for DQN/hindsight/blend
uv run python scripts/scenario_suite.py       # ~1-2 min: zero-shot stress tests (8 scenarios, 4 policies)
uv run python scripts/demo.py                 # step-by-step self-edit traces (incl. STOP rows)
uv run python scripts/analyze_stop.py         # stop timing by task kind and difficulty proxies
uv run python scripts/train_curriculum.py     # ~1-2 min: self-generated curriculum experiment (not adopted)
uv run python scripts/evaluate_gate.py        # ~30 s zero-shot validation-gate sweep (not adopted)
# gated training sweeps behind §5.11 (~2-3 min each, 2-4 workers):
uv run python scripts/evaluate_gate.py --mode train-clean
uv run python scripts/evaluate_gate.py --mode train-noisy
uv run python scripts/ablations.py            # fast connectivity + sparks ablations
uv run python scripts/ablations.py --replay   # ~2 min replay-buffer ablation on 4 cores
# optional dev sweeps behind §5.4-5.6 (10 DQN runs, <=6 workers; writes results/next_sweep/):
uv run python scripts/sweep_next.py
# §5.75 real repo-slice stream + local idle sleep runner (needs the local Qwen model; ~102 min on the RX 9070 XT with the GPU free):
uv run python scripts/hybrid_realworld_experiment.py --out results/hybrid_realworld/qwen25_coder_14b/summary.json
uv run python scripts/idle_sleep_runner.py status
uv run python scripts/idle_sleep_runner.py run-once --dry-run
uv run python scripts/idle_sleep_runner.py daemon --poll-seconds 300
# §5.76 pre-paper replay/anchor ablation on the working §5.74 32-task suite (~7.3 min):
uv run python scripts/hybrid_ablation_replay_anchor.py --out results/hybrid_ablation_replay_anchor/summary.json
# §5.77 stage-wise + replay/anchor ungated causal ablation on the §5.74 suite (~7.3 min):
uv run python scripts/hybrid_ablation_stagewise.py --out results/hybrid_ablation_stagewise/summary.json
# §5.78 repo-API adaptation with context-distilled sleep pairs (~24 min; needs the local Qwen model):
uv run python scripts/repo_api_experiment.py --tune-steps 48 --retry-attempts 2 --out results/repo_api/qwen25_coder_14b/summary.json
# §5.79 local OpenAI-compatible server for the active IdleSleepRunner adapter:
uv run python scripts/idle_sleep_server.py --state-dir results/idle_sleep/state --episodes results/idle_sleep/episodes.jsonl --port 8765
```

`scripts/train_nme.py --help`, `scripts/train_hindsight.py --help`, and
`scripts/train_curriculum.py --help` expose episodes/rounds, replay size, objectives, learning
rates, seeds, curriculum mixture options, and suite sizes. The meta-test suite is only evaluated
after training and checkpoint/round selection are complete; the saved `nme_controller.npz`,
`results/hindsight/hindsight_policy.npz`, and the blend definition in `nme/ensemble.py` can be
reloaded for analyses. `results/v1/` holds the archived fixed-horizon predecessor for comparison.

---

## 8. Limits and roadmap

**What this prototype does not do**

- It chooses among three hand-designed edit types plus a terminal `stop`; it cannot invent a new
  edit type, rewrite its optimizer, or edit its own evaluator/reward. Stop timing is learned from
  trajectory features, but only validated on this clean-proxy classification testbed.
- Tasks are small synthetic 2-D binary classifications; the task network is a single-hidden-layer
  MLP. Results are evidence that the loop works, not that it scales to open-ended environments.
- The controller is trained offline across many episodes; this is not yet continual lifelong
  learning on one stream of experience.
- The sparse connectivity tested here uses masks inside dense arrays; true sparse storage would be
  needed before claiming memory savings.

**Risks to keep in mind**

- Reward hacking: if the evaluator or validation set becomes editable or if validation is too
  small, the editor can chase noise. Keep evaluators immutable, test splits locked, edits bounded,
  checkpoints reversible, and log every accepted edit.
- Lucky validation gains: with 96 validation points, a single point is ~1%; small gains can be
  noise. Larger tasks and repeated validation should gate bigger structural edits.
- Cost mis-calibration: too cheap and the model bloats; too expensive and it refuses to grow.

### Path to coding and general tasks: hybrid backbone + NME learning (recommended)

General-purpose coding at frontier-assistant quality requires broad pretrained knowledge and a very
large training budget. There is no honest route to training that from scratch inside the NME-small
32 GB RAM / 16 GB VRAM budget, so the question is not "make NME large enough to replace a frontier
model" but "which part should be large and which part should learn continuously". The two viable
routes are:

1. **Hybrid (recommended): a pretrained code/language backbone + NME as the continual layer.**
   A local quantized 7B-class model (or an API/server model if stronger capability is required) can
   handle language and code knowledge; NME supplies persistent adaptation—structured edit/action
   policies, adapters/controllers, verifier-driven updates, external SQLite context, and
   snapshot/rollback audits. This keeps NME-small local and makes learning parametric rather than
   only retrieval-based, while not pretending a tiny NME already contains frontier coding knowledge.
   The 16 GB VRAM budget must hold the backbone weights + adapters/activations; stronger backbones
   move to a server/API and NME remains the local adaptation layer.
2. **NME-native structural code editor.** Operate on typed program structure (ASTs, diffs, test
   results) instead of raw token streams, with a compiler/test suite as the verifier and reward
   signal. A small policy learns transformations and grows/tunes itself; this is genuine local
   structural learning and avoids the token-only bottleneck, but realistically starts with small,
   well-specified programs rather than general software engineering.
3. **Training a large NME-class model from scratch on code** is a funded-megaserver project, not an
   NME-small goal; even then a hybrid with strong encoders/backbones is likely the pragmatic path.

This also sharpens the transformer critique: pretrained transformers do learn during training, but
deployment is largely frozen; Claude-style memories add external context without changing weights.
NME's structural edits, adapters and gated snapshot updates are attempts at true parametric
continual learning. The differentiator is **verified structural adaptation at local scale**, not
beating frontier pretrained models at raw coding knowledge. Current NME is a small testbed of that
loop, not yet a coding system.

**Audit note (post-§5.41):** an external review at this point argued that game-ladder breadth was
crowding out NME's core thesis: most recent sections were standard BC/DAgger/heuristic/distillation
baselines, the live self-editing loop still ended at v0 after probation rollbacks, the edit menu was
still micro-NAS (tune / +1 / +2 / stop), and the hybrid backbone idea was buried in §8. The first
three responses are now in place: §5.42 (trust-region replay + two-stage confirmation/serving gate;
main stream keeps v1, stress mixed), §5.43 (10-action wider menu: LR/sleep used, adapter rank not
kept on a dense MLP), and §5.44 (first frozen-backbone + NME plastic-adapter prototype: frozen
features + linear probe reach .9511 test, NME adapter reaches .9378 with the best NME return 4.60).
The order below is reorganized so self-editing core work comes before any further game-domain
expansion.

**Plausible next steps, in order**

1. **Self-editing core (highest priority now):**
   - **Live snapshot promotion:** trust-region + two-stage confirmation + combined gate/
     confirmation non-inferiority is implemented in §5.42; §5.50 fixed memory dedup collapse,
     froze Q in favor of hindsight-only candidates, and widened probation to 96 tasks. Stress now
     has **3 promotions / 0 rollbacks** with active v1/v2 survivors on 2/3 seeds and stream metrics
     matching frozen (test .9636/val .9645/return 4.326 vs frozen .9637/.9640/4.323); main stream
     keeps v1 (0 rollbacks; gate .9058/2.013). §5.53 added a proximity-gated retrieval prior
     (`exp(-d_min/temp)`): main-stream gate is now `.9076/2.067` vs frozen `.9067/1.983`, and
     stress unseen_mix has **4 promotions / 0 rollbacks** with active v1/v2 on all 3 seeds and
     aggregate final gate `.9073/1.990` vs frozen `.9067/1.983` (stream test `.9635` vs `.9637`,
     return `4.313` vs `4.323`). §5.54 added verification-driven curriculum escalation + 5-candidate selection: hard_unseen
     verified episodes rise **1/72 → 16/72** (dev seeds 0-2) and **8/72 → 22/72** (validation
     seeds 3-5), with **5 promotions / 0 rollbacks** across 6 seeds, stream val +.087/+.094 and
     final gate `.9064/2.018` on validation seeds (frozen `.9067/1.983`). §5.55 added a generic radial-polynomial basis
     (`[x', y', r², r⁴, r]`) and lowered the budgeted escalation horizon to 5: spiral **and rings**
     now verify, hard-stream return turns positive (**+3.12** dev / **+2.81** validation vs
     frozen -1.58 / -1.16) at lower cost, verified hard requests reach **45/72** dev and
     **43/72** validation seeds 3-5 (88/144 across 6 seeds vs 9/144 baseline), with **7
     promotions / 1 rollback** and aggregate final gate `.9084/2.074` / `.9076/2.001` vs frozen
     `.9067/1.983`. §5.56 added a Fourier fallback basis
     (`radial_poly,fourier`): dev seeds verify **5/72 checker** requests (48/72 total, stream
     test/val `.8962/.9023`), but validation seeds 3–5 still verify **0 checker** (44/72 total,
     return `+2.396`, cost `1.007`), so `radial_poly` remains the default and Fourier is opt-in.
     §5.57 added a train-fitted grid/periodicity
     feature basis with a cost-budgeted fallback margin: checker verification now generalizes
     (**25/36 checker requests** across dev + fresh validation seeds), total verified reaches
     **111/144 (77.1%)** vs 9/144 baseline, stream test/val `.913/.904` and `.917/.917`, return
     `+3.34/+3.21` at cost `.74/.75`. Remaining: final gate accuracy is still slightly below
     frozen (`.9041/.9058` vs `.9067`), validation had 2 probation rollbacks, and candidate/recipe
     stability needs nested multi-seed selection.
   - **Wider edit menu:** the first 10-action benchmark (§5.43) added LoRA-style adapter-rank
     growth/pruning, LR up/down and on-demand sleep. Result: LR edits and sleep are used and cut
     params/cost at equal return, but adapter rank is never kept greedily on a dense MLP and test
     accuracy drops .81 pt. Next: test these primitives on a **frozen backbone** where adapters
     are the main plastic path, add continuous regularization/freeze/route edits, multi-seed
     evaluation, and prune-on-demand with a real cost/benefit gate so no-op sleep calls are not
     paid for.
   - **Hybrid backbone + NME adapter:** §5.44 built the first frozen-encoder + plastic-adapter
     prototype on the 2-D task suite (frozen linear probe .9511 test beat from-scratch NME .9439;
     NME adapter .9378 with best NME return 4.60). §5.45 moved it to a **formal verifier**
     (two-body elastic physics, shifted to smaller disk radii): the NME bottleneck adapter beats
     retrieval and zero-shot and, with the calibrated reward/cost from §5.45, makes rank/L2/
     freeze edits pay: after hindsight distillation, imitation-regularized DQN fine-tuning and
     16-task val-MSE checkpoint selection, the stabilized DQN reaches verifier pass .520 / test
     MSE .00053 / return 1.36, beating static rank-2 (.504 / .00054 / 1.30; rank .97 / 66 params
     vs rank 2 / 101 params) as well as static linear (.452), retrieval (.317) and zero-shot
     (.259); hindsight gets .497 pass and best return 1.50 at half cost. In the small-data /
     initial-rank-2 sleep regime (§5.46), `sleep` is chosen 17-19% of the time and all NME
     variants beat static rank-2 (hindsight .382 vs .345; DQN .376; MSE .00103 vs .00130). Next:
     test a unit-tested code-diff verifier or a larger local backbone under the 16 GB VRAM
     budget, then return to live-stress candidate quality and interaction-policy follow-ups.
     §5.49 has now implemented the local multi-tenant privacy boundary. §5.47 already moved the hybrid adapter to a **unit-tested
     Python expression-repair verifier**: NME-hindsight beats static linear/rank-2 and retrieval
     on hidden-test pass (.719 vs .704/.713/.677) at lower cost and 54.7 vs 101 params. This
     remains the most credible route to real parametric self-improvement inside NME-small.
2. **Interactive retry-and-hint benchmark follow-ups (user-proposed; §5.22-5.27):** bounded
   retries, verdict/diagnostic feedback, diagnostic hints, question budget, no-feedback/no-hint
   controls, a learned ask/hint/retry/stop FQI policy, NME grow/tune/stop edit-loop learner
   integration, NME-learner-under-FQI cross-evaluation, and a cost/budget-conditioned FQI policy
   across four regimes are implemented. On 64 held-out tasks: fixed hints reach 51.6% success; the
   cost-aware learned policy reaches reward 0.298 / 65.6% vs 0.241 / 62.5% best fixed heuristic;
   the NME loop learner reaches full-interactive 56.2% / .851 test vs MLP 50.0% / .848 and
   reward .185 / 56.2% under the learned FQI policy vs .172 best fixed stop (MLP .298 / 65.6%);
   and the cost-conditioned policy earns mixed-regime reward .318 vs .250 unconditioned and .203
   best fixed (stop; hint-first .179), with lower success/test accuracy. §5.48 now trains the
   interaction policy **from scratch on NME learner trajectories** (behavior data collected by
   the MLP policy on NME learners): held-out success 57.8% / reward .205 / test accuracy .858,
   beating the transferred MLP policy (56.2% / .185) and fixed ask-first/hint-first (54.7%).
   A 3-seed check (§5.51) shows high variance: mean 53.6% ± 4.8 success / .199 ± .021 reward /
   .842 ± .023 test accuracy, so reward beats the transferred MLP policy (.185) but success/test
   do not replicate on average. A Q-average ensemble of the 3 policies recovers 56.2% success /
   .860 test / .183 reward (§5.52), while vote ensembling hurts. §5.58 added multi-seed
   18-D cost/budget-conditioned NME FQI with dev selection: selected seed gets `.208` reward /
   `42.2%` success / `.214` cost on locked mixed-cost tasks (reward beats fixed heuristics and
   unconditioned NME FQI, success lower), while dev-selected vs locked-best seeds diverge
   (seed 702000 `.252` / `48.4%` edges the cost-MLP baseline `.229` / `46.9%`). §5.59 added a
   128-task all-regime dev suite (512 pairs), per-regime routing over observed cost context, and
   cost-MLP behavior data: selected routed policy gets `.221` reward / `.154` cost / `37.5%`
   success / `.789` test, beating global selection (+.016 reward, −.016 cost) and fixed/unconditioned
   NME rewards, but still below the cost-MLP teacher (`.229` reward / `46.9%`). §5.60 added
   two seeds (703000/704000), a success-aware dev metric (`mean_reward + .5*success_rate`), and a
   second locked suite (950000): selected per-regime policy gets `.308` reward / `51.6%` success /
   `.208` cost on 950000 and `.214/.406/.192` on 940000; averaged over both suites it beats the
   cost-MLP teacher on reward (`.261` vs `.242`) and cost (`.200` vs `.259`) while trailing on
   success (`46.1%` vs `50.0%`). §5.61 fixed RNG-state restoration (order-independent episode
   evaluation), validated the success-aware weight across 3 dev suites, and fixed tight-budget
   negative reward: selected policy now beats cost-MLP on average locked success `49.2%` vs
   `47.7%`, reward `.248` vs `.216`, cost `.244` vs `.261`, equal test `.818`, with reward-selected
   reference and per-regime routing comparisons on two locked suites. §5.62 added a verifier-backed code-repair transfer benchmark (executable hidden unit tests):
   selected cost-conditioned policy reaches `.887` hidden-test pass / `62.5%` success / `.365`
   reward in mixed cost regimes (source `.934` pass / 91.7% success, shifted target `.840` / 33.3%),
   beating cost-MLP on mixed success/reward but trailing fixed stop on default reward. §5.64
   confirmed the target gap on seed 961000 and showed visible-test candidate features (49-D)
   close it to `.997` pass / 100% success on both seeds — but saturate the benchmark (zero
   interactions, all policies identical). §5.65 tested a non-saturated `visible_partial` mode:
   target success 33.3%→41.7% on 2/3 seeds but flat on the third, with source/overall regressions.
   §5.66 added tenant-aware Redis-style/Postgres-style remote live-memory adapters behind the
   scoped memory interface (10/10 checks; injected `LiveEngine` backend), and §5.67 added
   production redis-py/psycopg config/wrappers, per-scope locks/transactions and key rotation
   (7/7 checks; 201 tests). §5.68 added a formal verifier-backed physics hypothesis-transfer
   benchmark (source gravity -> shifted drag, 3 seeds): base NME source hidden pass `.942` vs
   target `.633` (33/36 vs 0/36 verified), and selected policy gets 97.2% source vs 0% target
   success. §5.69 validated feature modes on fresh seeds 973000-975000: physics_normalized
   (47-D visible deltas + speed ratios) lifts target base query `.628 → .810`, verified
   `0/36 → 14/36`, hidden pass `.638 → .832` and selected target success `0-2.8% → 52.8-55.6%`
   without saturating; visible_evidence (46-D error summaries) closes both domains to 1.000 but
   saturates all policies at 100% initial success/zero cost. §5.70 trained a physics-specific
   interaction policy (3 train/2 dev/2 locked seeds): selected locked reward `.290/.348`
   beats transferred generic router (`.204/.270`), cost-MLP (`.150/.248`) and unconditioned
   NME (`.217/.218`) with lower cost, but success stays `45.8%` (target `25.0%/16.7%` vs source
   `66.7%/75.0%`), hidden pass `.842/.847`, and fixed retry reward `.346/.353`; target gap remains.
   §5.71 replaced binary candidate-picking with non-binary NME `PhysicsMLP` self-editing at
   64 tasks/domain + paired bootstrap CIs: source-gravity controller transfers gravity→drag
   (hidden pass `.958→.981`, success `.969→1.000`) and matches fixed neuron-2 at much lower
   cost/width, but static linear still wins both smooth affine rungs (1.000 pass, zero cost) and
   bounce remains hard/non-saturating (best pass `.433`, 0 solved). Infrastructure files are
   frozen; next work stays on self-editing core: nonlinear/non-smooth domains, representations or
   hybrid adapters where static linear fails, clear static-baseline wins with large suites + CIs.
   §5.72 added a dense visible `verifier_aligned` bounce gate, fixed rejected-edit rewards to
   `-cost`, calibrated growth costs (4-D neuron_2 `.19→.024`), and fixed-width static MLP
   baselines (w8/w10): the teacher-distilled bounce controller reaches width 8.56 and pass `.405`,
   beating static linear (`.105`, pass diff `+.299 [.238,.362]`) and static MLP w8 (`.187`, diff
   `+.217 [.147,.285]`) on 64 tasks while matching fixed growth/hand rule (not surpassing it);
   bounce remains non-saturating (0/64 solved at `.9`). Gravity/drag remain static-linear sanity
   checks; next: beat the fixed growth heuristic itself, e.g. better non-smooth representation or
   edit-policy optimization beyond imitation. §5.73 moved the self-editing core onto a frozen
   4-bit LLM backbone with hot-swappable NME LoRA adapters and a real pytest bug-fix gate: dense
   Qwen2.5-Coder-14B beats MoE OLMoE-1B-7B on every stage and generates 2–3× faster;
   retrieval/retry is the strongest no-edit baseline (`87.5%` pass, score `.938`); attention-only
   4-step edits are too weak on dense (0 promotions), while full-linear lr `1e-3` 8-step NME
   promotes one tune (`+.115` over 16 dev+probation tasks) and function-preserving rank growth,
   rejects an overfit second tune, reaches `75%` pass / `.887` score (ties static LoRA; score
   `+.115 [0,+.229]` vs frozen), and never rolls back to v0. §5.74 replaced the single-stage
   suite with a dense-only 4-stage continual benchmark (80 tasks; 32 locked tasks with unseen
   two-bug masks, 184 hidden checks, split-unique names) and fixed the retention audit with a
   never-trained 48-item MC capability probe + 12-item held-out QA (trained-on replay bank kept
   audit-only). Retrieval-verified sleep distillation with current-stage task pairs, prior-stage
   code + QA replay and stage-split strict gates promotes 5/5 attempts (tune, grow 2→4, tune,
   tune, prune 4→3; 3 rejections rolled back, final rank 3 / 12.9M params), reaching `78.1%`
   locked pass / `.9411` score / `.9457` checks vs frozen `40.6%`/`.8688`, static sequential
   `34.4%`/`.7205`, static joint `59.4%`/`.8866`, and retrieval `87.5%`/`.9580` (paired CIs vs
   frozen/static sequential/static joint exclude 0; vs retrieval the difference is not reliable).
   Mean locked BWT is `+4.17pp` pass / `+5.24pp` score vs static sequential `0` / `-12.50pp`;
   audited capability is `48/48` (base `46/48`), held-out QA loss `1.579` (base `2.609`), peak
   VRAM `11.2 GB`, full run `4185.5 s`. Next: multi-seed and larger locked suites to narrow CIs,
   broader/less-saturated retention probes, and combining retrieval with the distilled adapter
   to move past the retrieval point estimate rather than approach it. §5.75 then replaced the
   synthetic families with real multi-function repo slices (4 modules from this repo, 24 tasks,
   42 locked checks, no gold seeding) and extracted the sleep loop into a local idle runner
   (`nme/idle_sleep.py` + CLI). The full real-world run is an honest calibration / do-no-harm
   result: frozen 25.0% pass / .8146 score, static joint 12.5% / .7021 (score −.1125
   [−.200,−.008] vs frozen), idle loop 0/8 tunes promoted (stays frozen; +.1125 [+.010,+.204]
   score vs static joint) because single-fault slices with visible tests are already solved
   zero-shot (7/8) with saturated dev gates, and a non-saturated two-fault dev probe showed no
   clear gain (+1 net check of 40). §5.76 answered the reviewer question with a clean ablation
   on the working 32-task suite: adding replay + anchor to static joint gives 34.4% pass / .7866
   score / .7989 checks, worse than plain static joint (59.4% / .8866; score −.100
   [−.180,−.019]), while NME beats it by +.438 [+.250,+.625] pass / +.155 [+.084,+.232] score —
   replay/anchoring alone is not the source of the §5.74 gain; gating/stage-wise verified data/
   structural edits carry it (still bundled). Next: harder real-world tasks where visible tests
   do not pin the fix and verified completions carry real NLL, splitting gating from stage-wise
   data in a further ablation, multi-seed replication, larger locked suites, and combining
   retrieval with the distilled adapter. §5.77 closed the causal loop: four ungated stage-wise
   tunes on §5.74's verified stream repairs with QA/prior-code replay/anchor (fixed rank 4, 32
   steps, every tune kept) reach 75.0% locked pass / .9223 score / .9293 checks — statistically
   indistinguishable from NME's 78.1% / .9411 / .9457 — while the same regularizers on joint SFT
   collapse to 34.4% (§5.76). The §5.74 win is therefore mostly the stage-wise schedule + replay/
   anchor; gates/grow/prune add a small unreliable increment plus rollback safety and slightly
   better retention. Next: report §5.74 as "stage-wise sleep distillation with QA/prior-code
   replay and anchoring; gated structural edits add robustness, not the bulk of accuracy",
   multi-seed confirmation, and a gating-only vs step-count-matched ablation. §5.78 delivered the
   real-world positive promotion on an unseen internal repo API: solving with the wake prompt
   (real `nme.idle_sleep` API source + buggy code + visible tests) and logging context-distilled
   sleep pairs (API source + visible tests stripped, buggy body replaced by a stub) let a normal
   lr 1e-3 48-step IdleSleepRunner promote v0→v1 at stage A (dev 5/8→8/8, pooled promotion
   +.500 [+.250,+.750]) and keep v1 after stage-B candidates failed old-dev / new-dev gates,
   reaching 33.3% locked pass / .333 score / 8 checks vs frozen 0.0% / .125 / 3 checks
   (6 tasks/24 checks; CIs touch/include 0) with retention 47/48 and NLL .0248. §5.79 then made
   the loop usable locally: an OpenAI-compatible HTTP server with /v1/chat/completions, a real-
   pytest /v1/repair hook, episode/request/swap logs, and live adapter hot-swap from active.json
   (real-GPU smoke passed in 27 s). Next: plots + extracting the public nme-small repo, multi-seed
   and larger repo-API suites, and generalizing context distillation beyond the private API.
3. **Game-agent ladder (completed artifacts; further expansion deprioritized):** Snake (§5.16), MiniGrid-Empty BC (§5.17), BabyAI object-centric
   mission policy (§5.18, 99/100), the learned target-selector + planner for
   GoToLocal/Door/OpenDoor/PickupLoc/PutNext (§5.19, 100/100/100/97/100 with a slot-shared
   scorer and 100/100 zero-shot PutNext S6N4 transfer), the self-contained Sokoban adapter +
   exact planner baseline (§5.20: planner 100/100, random 0/100, naive BC 1/100), its
   D4-augmented iterated DAgger policy (§5.21: 56/100 greedy, 75/100 TTA, matched naive BC
   12/100), its learned distance heuristic-guided push planner (§5.28: 100/100 with 83.4 vs
   1063.7 expanded states, 13.42 vs 13.06 steps, 12.75× fewer expansions), its learned
   box/push-subgoal Q-policy + Q-ordered DFS search (§5.29: greedy 90/100, greedy+cycle
   avoidance 94/100, DFS cap 60 97/100 with 7.9 vs 1063.7 expanded push states, 16.33 vs 13.06
   steps, 10.6× fewer than distance-heuristic A*), its NME grow/tune/stop compact push-subgoal
   selector (§5.30: 191-param width-10 net from width 1, 3-seed test greedy+avoid 75.7% /
   DFS cap 60 88.0% vs 2.3% / 14.3% initial, 13.2 mean expanded push states), its 6×6 two-box
   zero-shot transfer (§5.31: 72.3% greedy / 85.0% DFS, 18.0 expanded, only 3.0/3.3 points below
   5×5; 6×6 three-box stress 44.4% / 52.2%), its full 213-dim NME push-Q edits (§5.32: 73.0%
   greedy / 85.0% DFS with 1,649 params, 32 edit attempts, D4 augmentation), its error-guided
   full-213 variant + 3-seed ensemble (§5.33: 74.7/86.0 single, **78.0/92.0 ensemble**,
   10.9 expanded, beating the compact ensemble 78.0/90.0), its NME residual distance heuristic
   (§5.34: 97/100 with 318.9 vs Manhattan 326.97, but 3.8× the §5.28 83.4 expansions), its
   two-layer distilled student (§5.35: 99/100, 191.8 expansions, 42k params; better than the
   one-layer residual/Manhattan w=1 but 2.3× the teacher and 1.25× Manhattan w=2), its
   genuinely growing two-layer NME residual (§5.36: 99/100, 162.8 expansions, 8.7k params,
   function-preserving growth in both layers; close to Manhattan w=2 but still 1.95× the
   teacher), its 6×6 three-box extension (§5.37: 73.7/100, 979.7 expansions, beating Manhattan
   w=1 but trailing w=2 and exact BFS), its box-aware 7×7 three-box probe (§5.38: 32/50,
   1,165 expansions, beating Manhattan w=1 but trailing w=2; no growth edits accepted), its
   6×6 four-box box-aware/search-gated probe (§5.39: 13/30, 1,400.9 expansions, beating both
   Manhattan baselines but 0/6 edits accepted; exact BFS 30/30), its hybrid MSE/search gate
   (§5.40: 1/6 edits accepted, validation 7→8 but locked test 15→11), its learned 25-candidate
   edit controller (§5.41: 3 positives, LOSO AUC .11, fallback edits moved 3-seed test 15.0→14.33),
   and the self-contained
   continuous-control 2-D racing rung (§5.25: pure-pursuit 100/100, random 0/100, BC 100/100 on
   held-out tracks) are done. These artifacts remain as tested downstream domains, but further
   game-domain expansion (more multi-box variants, external racing/perception adapters such as
   TORCS/ViZDoom, Infestation) is deferred by the audit note above; work should return to the
   self-editing core (item 1) before adding more game environments.
4. **Multimodal toy world:** add a second sensory modality and tasks that require fusing them;
   test whether the editor learns to grow/tune differently when a modality is noisy or absent.
5. **Latent rumination + sequential world model:** add the iterative latent workspace described
   above (matched-parameter/compute comparison first), then start with the basic physics mastery
   ladder in the Ideas shelf, followed by a tiny gridworld/arcade with observations and actions;
   use next-latent prediction error as an improvement signal and let the editor choose between
   thinking longer, tuning, and growing.
6. **Memory slots:** beyond a replay buffer, give NME a small key-value episodic memory and let
   the editor decide when to write/read. This is the realistic version of "a neuron that stores
   anything".
7. **Richer edits:** add "add synapse / prune synapse" as *learned, graph-structured* operations
   once widths are large enough that dense connectivity is genuinely wasteful (e.g., 64+ units,
   real sparse storage, or multiple layers/modalities).
8. **Communication bottleneck:** connect two or more NME modules with a limited channel to study
   whether an internal code/language emerges under pressure.
9. **Scale with safety:** move encoders and larger networks to the GPU, keep budgets explicit, and
   preserve the snapshot/rollback + audit trail. §5.73 exercised this on a frozen 4-bit 14B
   dense / 7B MoE backbone with hot-swappable NME LoRA adapters under 12.3 GB peak VRAM; §5.74
   scales the dense 14B to a 4-stage continual pytest stream with audited retention and gated
   tune/grow/prune edits (final rank 3, 12.9M params, 11.2 GB peak VRAM, 5/5 promotions).

### Ideas shelf

Ten next steps have been tested: a learned `stop` action was **adopted** (§5.4); guided neuron
birth was **not adopted** as default (§5.5); a counterfactual / hindsight editor is a **competitive
alternate** (§5.6), and blending it with DQN is adopted as a third kept option (§5.9); the
self-generated curriculum was **not adopted** (§5.10); the statistical validation gate was **not
adopted** (§5.11); the physics mastery ladder now masters **all five rungs** — leaky-ReLU units and
function-preserving growth solved bounce, and collision-aware pairwise features, inferred radius +
an invariant-preserving impulse head solved two-body, passing 60/60 stress conditions (§5.12);
grow-then-prune consolidation was **adopted as an optional post-episode sleep pass** (§5.13); the
**live continual replay / personal hippocampus prototype** is implemented end-to-end, hardened
against poisoned/duplicate memory and stress-tested on multi-seed unseen prototypes with gated
snapshot promotion (§5.14); and the **diffusion-style continuous edit-proposal controller** is
now value-guided with canonical+continuous-lr candidates, tying DQN test accuracy and staying
within `.2-.5` points of the kept editors at lower cost (still experimental; §5.15). Remaining
follow-ups, roughly cheapest/most promising first:

1. **Close the last diffusion gap:** long-horizon value targets + canonical/lr-grid candidates
   are now in place (§5.15) and tie DQN test accuracy; next try learned value targets trained on
   on-policy data, ensemble/uncertainty guidance, or a few-step lookahead to recover the remaining
   return/accuracy gap.
2. **Generalize the physics head:** two-body now passes all 60 stress conditions, but with a
   strong equal-mass hard-disk prior and a radius estimated from clean transitions. Try learning
   the contact geometry/radius end-to-end or under noisy observations, projecting kinetic energy
   too, extending to multi-contact/3D/relational scenes, and run §5.13 pruning on the physics
   networks that now master all five rungs as a cross-domain consolidation test. §5.68 now adds
   a formal verifier-backed gravity→drag hypothesis-transfer benchmark (3 seeds) showing a
   `.942`→`.633` hidden-pass target gap; §5.69's physics-normalized 47-D features lift target
   base query `.628→.810` / verified `0→14/36` / hidden pass `.638→.832` on fresh seeds without
   saturating, while candidate-visible evidence saturates both domains (1.000). §5.70 trained a
   physics-specific interaction policy: locked reward `.290/.348` beats transferred generic
   policies (`.204/.270`) but target success is only `25.0%/16.7%` (source `66.7%/75.0%`) and
   hidden pass `.747/.755`. §5.71 replaced candidate-picking with non-binary NME `PhysicsMLP`
   self-editing at 64 tasks/domain + bootstrap CIs: gravity→drag transfer succeeds (pass
   `.958→.981`, success `.969→1.000`, lower cost than fixed neuron-2), but static linear still
   wins the affine smooth rungs and bounce is non-saturating (best pass `.433`, 0 solved).
   §5.72 fixed the bounce gate with a dense visible `verifier_aligned` objective, rejected-edit
   reward, and calibrated growth costs; a learned controller reaches width 8.56 and pass `.405`,
   beating static linear `.105` and static MLP w8 `.187` with significant paired CIs while tying
   fixed growth/hand rule. Next: surpass the fixed growth heuristic and solve more bounce tasks;
   infrastructure remains frozen until the ML core earns it.
3. **Productionize the live loop / prepare public launch — FROZEN per review (§5.71):** §5.63
   added the server-hardening reference layer (TLS context/gate, identity-provider sessions, KMS
   envelope keys, tenant-scoped S3-style store, encrypted backups; 5/5 checks), §5.66 added
   tenant-aware Redis-style/Postgres-style remote live-memory adapters (10/10 checks), and §5.67
   added validated redis-py/psycopg configs/wrappers, per-scope RLocks/distributed locks/advisory
   transactions, read-modify-write refresh and atomic key-rotation hooks (7/7 checks; 201 tests).
   All server/memory/privacy work is frozen (`remote_memory.py`, `server_security.py`,
   `privacy.py` and their checks/tests) until the self-editing ML core delivers a clear,
   reproducible win over static baselines on non-saturated tasks. Prior infra artifacts are
   reference-only; production would still need installed real drivers, live TLS service tests,
   pooling/retry, OIDC/IAM, cloud KMS/HSM key-version persistence + dual-read rotation, managed
   TLS, and external security review if unfrozen. poisoning/compaction defenses,
   multi-seed unseen-prototype stress, live hindsight updates and post-promotion rollback are in
   §5.14, trust-region replay + two-stage confirmation/serving checks are in §5.42 (main stream
   now survives at v1; stress remains mixed), the first wider-menu/hybrid-backbone prototypes
   are in §5.43-§5.44, the verifier-backed physics adapter is in §5.45, and the local multi-tenant
   privacy boundary (required scoped namespaces, server-issued sessions, private/opt-in shared
   replay, AES-GCM at-rest encryption, retention/export/deletion, 8/8 threat-model checks) is in
   §5.49, tenant-aware Redis-style/Postgres-style live-memory adapters are in §5.66, and their
   production client wrappers/locking/transactions/key-rotation hooks are in §5.67. Remaining
   before public/shared server use: server IAM/KMS/TLS, live-server tests with real drivers and
   deployed remote storage integration, persisted key-version rollout, stronger candidate
   quality/gates so good updates
   survive consistently across unseen families, plus verification/curriculum support for hard
   unseen families that currently stay out of memory.

The bet is modest: start with something decent that can reliably improve itself under a fixed
budget, measure what actually helps, and discard the fringe ideas that do not earn their cost.

---

# Part 2: NME-small results, sections 1-7

> Moved from this repository's README at `674a3ce`, unchanged except that figure links
> point one directory up. The section numbers are the ones used in earlier commits and result
> notes.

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
| ![Locked performance on the 32-task benchmark](../figures/fig1_suite_leaderboard.png) | ![Ablation decomposition and probes](../figures/fig2_ablation_decomposition.png) |
| ![Backward transfer and final locked pass by family](../figures/fig3_gate_bwt.png) | ![Real-world calibration and repo-API adaptation over three seeds](../figures/fig4_realworld.png) |

Charts are generated from the committed `results/**/summary.json` files by `scripts/make_figures.py`; plotted values are in `figures/manifest.json`.

## Driver flags reference

The benchmark drivers are `scripts/hybrid_continual_experiment.py`, `hybrid_realworld_experiment.py`, `hybrid_ablation_replay_anchor.py`, `hybrid_ablation_stagewise.py` and `repo_api_experiment.py`; each writes a `summary.json` in the shape `make_figures.py` reads.

`repo_api_experiment.py --coding-probe N` adds a generative retention guard (`nme/coding_probe.py`): a candidate that already passed the edit and promotion gates must also keep its pass rate on N HumanEval problems within `--coding-probe-tolerance` (default .05) of the active adapter, or it is rolled back. A disjoint audit subset is reported for frozen and final adapters and never gates. `scripts/gate_stress.py` damages a promoted adapter on purpose (scaled, noised, overcooked, mis-trained) and reports which of those the old multiple-choice guard and the new guard catch, both for candidates that only improve the stage's dev checks and for candidates that pass every verifier gate the runner applies (old-stage dev non-inferiority and the promotion gate over dev + probation). Harm is labelled two ways and tabulated separately: a pass-rate drop on the HumanEval audit subset (by default all 124 problems outside the 40-problem gate subset), which is the same distribution as the new guard and so favours it by construction, and a rise in held-out QA loss, which neither guard is built from. Audit drops between the guard tolerance and the harm threshold are reported as borderline, not as false positives. With at most 13 damaged candidates the rates are descriptive. One adapter costs 164 generated HumanEval solutions plus a few repo-API tasks, so plan for several hours on the default 15 adapters (`--audit-size 40` roughly halves it at the price of a noisier label). Section 5 has the numbers from one run of each on the 14B model (reduced candidate set, `--audit-size 40`). `--general-distill N` adds N probe-disjoint HumanEval prompts to the KL distillation pool (needs `--distill-weight` > 0). `--verifier-hash-seeds`, `--normalize-feedback` and `--stream-from` make the stream solve reproducible (section 6); `--stop-after-stage` ends a diagnostic run early. `--extended-dev` plus `--practice-tasks N --practice-mode variation --practice-stages 0` is the stage-A recipe and `--practice-no-train` its control (section 7); the practice flags need `--practice-tasks` > 0. `scripts/repo_api_seed_report.py label=glob ...` prints per-attempt dev outcomes and locked checks per seed from the summaries.

## Open gaps before v0.3

> The README's "What's next" list as it stood at `674a3ce`; the stage-B stacking gap is taken
up in Part 3.

This is a proof of concept, not something you'd run every day. Getting it there would take serious engineering effort. A few concrete gaps:

- Episode extraction is tied to the fixed repo slices and synthetic families. Real use needs a generic git-diff + test-runner extractor that works on any repository.
- `/v1/repair` is just a local HTTP endpoint. Editor and agent hooks that feed real failures in and surface verified diffs are still missing.
- Stage A of the repo-API run improved dev on about one tune in ten under the guarded recipe (section 6), because it copies idioms from its three verified pairs. Self-generated variation exercises raise that to 5 of 8 tunes (section 7), but these exercises sit close to the held-out tasks, and the leak guard only rejects exercises that nearly copy a held-out task's source or fully solve it.
- Every run that stacked stage B on a promoted stage-A adapter scores 4–8 of 12 on stage-B locked, against 12/12 for the four runs that tuned stage B from the frozen model (section 7), and the two-task stage-B dev gate does not see the difference. Whether stacking itself causes this, and which part of it, is open.
- Everything here is single-session. Longer runs with repeated promotions, rollbacks, retention drift and a growing replay log haven't been tested.
- Everything ran on one 14B model and one card. 32B+ backbones, longer streams on 24–80 GB GPUs, and multi-seed runs beyond the three repo-API seeds are untested.

If you want to poke at it, issues and PRs are welcome. Small reproducible changes with a `summary.json` artifact are easiest to review. MIT licensed.

---

# Part 3: v0.3, the stacking tax and the fix

### 8. Where the stacking cost comes from (A/B/C ablation)

Section 7 left open whether stacking itself costs stage B, and which part of it. This ablation separates two of the things stacking changes: the stage-A adapter being active while stage B trains, and the stage-A pairs being replayed and distilled during stage B.

Everything else is held fixed. Every run starts at stage B (`--start-stage 1`) and trains on the same four stage-B stream pairs (`--stream-from` the section 7 seed-0 run; the stage-B episodes are identical in all six runs), with the same tune seeds per seed, grow-and-freeze + KL with `--general-distill 24`, 48 steps and the pinned verifier. The HumanEval guard is off (`--coding-probe 0`) because nothing is promoted: every arm runs four evaluate-only tunes per seed, on seeds 0 and 1, so all four attempts start from the same adapter. `--log-candidate-locked` scores every candidate on the locked tasks. That score never gates and nothing is selected on it, so the locked columns are averages over all eight candidates of an arm, not best-of-N.

| Arm | Adapter active while stage B trains | Stage-A pairs in replay and KL | KL teacher |
|---|---|---|---|
| A, stacked as in section 7 | `v1`: section 7 seed-0 stage-A adapter | 9 (3 stream + 6 practice) | `v1` |
| B, stacked without stage-A pairs | `v1` | none | `v1` |
| C, frozen base | none (`v0`) | none | `v0` |

All arms keep the KL term on the 24 general HumanEval prompts and the same replay setting (replay weight 0.2, KL weight 1.0). Per-attempt rates first (8 tunes per arm):

| Arm | Stage-B new dev checks (from 0) | Tunes keeping old-stage dev | Would promote | Stage-A locked per candidate | Stage-B locked per candidate | Candidates at 12/12 stage B |
|---|---|---|---|---|---|---|
| A: `v1` + stage-A pairs | 42/64 | 2/8 | 2/8 | 7.4/12 | 9.0/12 | 4/8 |
| B: `v1`, no stage-A pairs | 53/64 | 1/8 | 1/8 | 5.4/12 | 10.0/12 | 5/8 |
| C: frozen base | **60/64** | 5/8 (from 12/24) | 4/8 | 4.9/12 | **11.5/12** | **7/8** |
| Entry adapter, before stage B | 0/8 | | | 9/12 (`v1`), 3/12 (`v0`) | 0/12 (`v1`), 0/12 (`v0`) | |

Per seed (each list is the four tunes in order; tune *i* has the same tune seed in every arm):

| Arm, seed | New dev (/8) | Old dev (/24) | Stage-A locked (/12) | Stage-B locked (/12) |
|---|---|---|---|---|
| A, 0 | 8, 4, 1, 8 | 24, 21, 15, 21 | 9, 9, 6, 9 | 12, 4, 8, 4 |
| A, 1 | 4, 4, 5, 8 | 21, 24, 14, 20 | 6, 9, 5, 6 | 12, 8, 12, 12 |
| B, 0 | 8, 8, 4, 8 | 24, 20, 17, 20 | 8, 9, 3, 6 | 12, 12, 8, 12 |
| B, 1 | 8, 4, 5, 8 | 21, 15, 21, 17 | 6, 3, 5, 3 | 12, 8, 4, 12 |
| C, 0 | 8, 4, 8, 8 | 6, 6, 18, 24 | 6, 3, 6, 6 | 12, 12, 12, 12 |
| C, 1 | 8, 8, 8, 8 | 15, 21, 12, 6 | 6, 3, 6, 3 | 8, 12, 12, 12 |

The entry row's stage-B score for `v1` comes from the end-of-stage locked evaluation of arms A and B, which ran with `v1` still active because nothing was promoted. `v1` alone passes no stage-B check, the same as the frozen model, so every stage-B locked check in arms A and B comes from the trained stage-B block.

- **Stacking as a whole costs stage B on dev.** Every tune in every arm raised stage-B new dev, so the count of improving tunes does not separate the arms; the number of checks does. From `v1` with the stage-A pairs, candidates pass 42 of 64 new-dev checks; from the frozen base, 60 of 64 (21 against 28 on seed 0, 21 against 32 on seed 1), and arm A is at or below arm C in all 8 paired tunes. Stage-B locked agrees on seed 0 (28 against 48 checks) but not on seed 1 (44 against 44).
- **The split between the two parts is not settled.** Averaged over tunes, both measures order the arms C > B > A, but neither step holds on both seeds. Arm B ties arm C on seed-0 dev (28 against 28), and B and C differ in only 4 of 8 paired tunes on either measure. Arm A is below arm B on dev in 3 tunes and never above, but on stage-B locked arm A is above arm B on seed 1 (44 against 36).
- **A frozen stage-A block does not keep stage A.** In every A and B candidate `v1`'s block computes exactly what `v1` did: the grow doubles its `lora_B` as the scale halves, and its components stay bit-identical through training. Without the stage-A pairs, those candidates still score 5.4/12 on stage-A locked, down from `v1`'s 9/12 (frozen: 3/12), and only 1 of 8 arm-B tunes keeps old-stage dev at 24/24. The added block changes what the summed adapter does on stage-A prompts. Grow-and-freeze freezes parameters, not behaviour.
- **The added block's effect is not specific to stacking.** Arm C's block, trained with no stage-A adapter, also moves stage-A behaviour: stage-A locked goes from 3 to between 3 and 6 of 12, and old-stage dev from 12/24 to between 6 and 24. The per-task pattern differs between the arms. Arm B keeps `v1`'s `first_verified_id` (4/4) in 4 of 8 candidates, which no arm-C candidate reaches (1/4 in all eight), and loses more on `total_verified_tests` (2.1 per candidate against `v1`'s 4 and arm C's 2.9, which C gets from the stage-B block alone). This ablation does not show whether training the block with `v1` active is what does the damage; no arm adds `v1` to a block trained without it. Section 9 runs that check.
- **The stage-A pairs buy part of stage A back, at stage B's cost, on average.** With them, stage-A locked holds at 7.4/12 (the full 9/12 of `v1` in 4 of 8 candidates) against 5.4, while stage-B locked is 9.0 against 10.0 and new dev 42/64 against 53/64. That is the trade-off section 7 ran into. Only one replay setting was run, so whether another weight, pair count or KL share would move or remove it is untested, and it is a rate, not a hard limit: arm A's first seed-0 tune kept both stages in full (stage-A 9/12, stage-B 12/12).
- Most of the stage-B differences are on two tasks, mean checks per candidate out of 4: `processed_snapshot` 2.5 / 3.0 / 3.5 (arms A / B / C) and `replay_pair_count` 2.5 / 3.5 / 4.0; `next_generation` is 4.0 / 3.5 / 4.0. On stage A, `first_verified_id` is 4.0 / 2.5 / 1.0, `total_verified_tests` 2.4 / 2.1 / 2.9, and `diff_line_counts` stays at about 1 in every arm.
- The 48-item probe stayed at 46–48/48 in every candidate. Final task loss ranged from 6e-5 to 0.037.

**One candidate's locked score is noisy beyond the seed.** Arm A's first seed-0 tune repeats the stage-B tune that section 7's seed-0 run promoted: the same entry adapter, four stream pairs, nine stage-A replay pairs, 33 KL prompts, tune and grow seeds, with bit-identical losses before training. Its loss curve matches section 7's for two steps and then drifts slightly (step 2: .1738 against .1747); both candidates pass the same dev checks (new 8/8, old 24/24). Yet this one scores 12/12 on stage-B locked where section 7's scored 4/12 (`processed_snapshot` and `replay_pair_count` 4/4 here, 0/4 there). Numerical drift alone moves a single candidate by 8 of 12 checks, more than any gap between the arm means above. So section 7's seed-0 stage-B score was partly a draw. Dev is not drift-proof either: in section 9, a near-repeat of arm C's first seed-0 tune passed 4 of 8 new-dev checks instead of 8, while both scored 12/12 on stage-B locked. The arm differences above rest on eight paired tunes per arm, not on any single candidate.

Caveats. Arm C differs from A and B in more than the stage-A adapter. With nothing promoted to grow from, its tune is a plain rank-4 tune (A and B train a new rank-4 block inside rank 8 with the grow-and-freeze scaling). Its KL teacher is `v0`, and its edit gate compares old-stage dev with `v0`'s 12/24 instead of `v1`'s 24/24, so its would-promote count is not comparable with A and B. Everything here uses one stage-A adapter, one set of four stage-B pairs, two seeds and three locked tasks per stage.

Summaries are in `results/repo_api_v03/stacktax_{A,B,C}_seed{0,1}/`. The candidate adapters were saved for section 9 and are not committed.

### 9. Summed blocks interfere; routing each prompt to its stage's block keeps both

**Composition check.** Section 8 left open whether the stage-B block damages stage A because it was trained with `v1` active. `scripts/compose_adapters_eval.py` answers this without training. It loads the model once and scores saved rank blocks alone, summed, or routed by the task's stage, with the driver's greedy decoding and pinned verifier. It batches each split and stage separately, while the driver batches all locked stages together, yet the stage-B blocks alone still match the driver's scores exactly. The blocks are `v1` (section 8's stage-A adapter) and each of the eight arm-C stage-B candidates. Those were trained from the frozen base without `v1` active and without any stage-A pair, although their four training pairs are the stage-B stream solutions `v1` produced in section 7's seed-0 run. "Summed" adds both deltas at their own scales on every prompt, which is what stacking does at inference. "Routed" applies `v1` alone to stage-A tasks and the candidate alone to stage-B tasks, using the true stage labels. Scored alone, the candidates reproduce their in-run locked scores from section 8 exactly (all 16 numbers).

Pooled over the eight candidates (dev and probation as passed/total checks; locked as the mean per candidate). "Added dev" is the four tasks `--extended-dev` adds; with core dev they make the 24-check stage-A dev gate of sections 7–9:

| Adapter on each prompt | Stage-A core dev | Stage-A added dev | Stage-A probation | Stage-A locked | Stage-B dev | Stage-B probation | Stage-B locked | Stage-B locked 12/12 |
|---|---|---|---|---|---|---|---|---|
| Frozen (`v0`) | 5/8 | 7/16 | 1/4 | 3/12 | 0/8 | 0/4 | 0/12 | |
| `v1` alone | 8/8 | 16/16 | 4/4 | 9/12 | 0/8 | 0/4 | 0/12 | |
| Stage-B candidate alone | 31/64 | 77/128 | 8/32 | 4.9/12 | 60/64 | 28/32 | 11.5/12 | 7/8 |
| `v1` + candidate, summed | 61/64 | 86/128 | 32/32 | 4.5/12 | 41/64 | 30/32 | 8.5/12 | 2/8 |
| Routed by stage | 64/64 | 128/128 | 32/32 | **9/12** | 60/64 | 28/32 | **11.5/12** | **7/8** |

- **Summing loses on both stages.** Stage-A locked falls from `v1`'s 9/12 to 4.5/12, below the stage-B candidate alone (4.9), and no summed candidate keeps all nine (best 8). Stage-B locked falls from 11.5 to 8.5 and stage-B dev from 60/64 to 41/64. Stage-A core dev and probation barely move (61/64, 32/32), so section 6's two-task dev gate would not see the loss. The four added dev tasks do (86/128 against 128/128): no summed candidate keeps stage-A dev at 24/24 (14–22/24 per candidate).
- **Training with `v1` active is not the cause.** A block trained without `v1` and added afterwards loses at least as much as arm B's blocks, which trained with `v1` active and without stage-A pairs: stage-A locked 4.5 against 5.4, stage-B locked 8.5 against 10.0, stage-B dev 41/64 against 53/64. Arm B is ahead in both seeds on all three measures, but per candidate the two overlap (summed arm C is higher in 2–3 of the 8 paired tunes on each measure), and the two arms also differ in parametrisation (section 8's caveats). So training next to `v1` does not cause the interference and may partly offset it. The interference comes from the sum itself: two deltas, each good on its own stage, both applied to every prompt.
- **Per task**, summing costs stage B mostly `processed_snapshot` (1.0/4 per candidate summed, 3.5/4 alone), the task section 7 found failing in six of seven stacked runs; `replay_pair_count` drops from 4.0 to 3.5 and `next_generation` stays at 4.0. On stage A it costs `total_verified_tests` (1.1/4 against `v1`'s 4/4) and `first_verified_id` (2.5/4 against 4/4).
- **Routing keeps both.** With each task's own block, stage A stays at `v1`'s 9/12 and stage B at the candidate's 11.5/12. That is 21/24 for seven of the eight pairs and 17/24 for the eighth, against 13–16/24 for section 7's stacked pipelines and 16–18/24 for section 6's three seeds (16/24 for its one stacked run, seed 0).

This is one `v1` and eight blocks trained on the same four stage-B pairs, and the routed row uses true stage labels, which a deployed system does not have.

**`--stage-isolation route`.** The fix trains each stage's block apart from the others and routes each prompt to one stage's blocks at inference:

- **Training.** The first promoted stage gets rank block `[0, r)`. Each later stage grows the adapter by `r` components (function-preserving, as in grow-and-freeze) and trains only its new block, with every other stage's block masked off. Masked components get no gradient and add nothing to the forward pass, so the block trains on the frozen base. A stage that comes back later trains a new block with its own earlier blocks on and frozen. Other stages' pairs are not replayed or distilled into the block (`--old-stage-pairs drop`, implied). QA replay and the general-KL pairs stay, with the masked entry adapter, here the frozen base, as KL teacher. The structural grow/prune steps are off.
- **Routing.** A lexical nearest-centroid router (`nme/adapter_routing.py`) picks the stage for each prompt: TF-IDF over the prompt's identifiers and their snake_case parts, one class per stage built from that stage's episode prompts (stream and practice), and a `general` class built from the general-KL prompts and QA replay prompts. The prompt gets the blocks of the nearest class by cosine similarity, or the frozen base if that class is `general` or nothing matches. The router is refit from the episode log at the start of every sleep cycle and never sees a dev, probation, locked or HumanEval gate/audit prompt.
- **Everything runs routed.** Dev, probation, the retention guards, the HumanEval guard, stream solving and the final locked evaluation all go through the router. The block map lives in the runner's `stage_blocks.json`. Before every cycle it is checked against the loaded adapter and the store's generation, and before every promotion the new block is checked for overlap with the recorded ones. `AdapterStore` and `SleepEpisode` formats are unchanged.

**Three seeds.** Section 7's recipe (guarded, pinned verifier, `--extended-dev --practice-tasks 6 --practice-mode variation --practice-stages 0 --practice-max-new-tokens 1000 --practice-max-samples 18 --practice-max-seconds 1500`), with `--stage-isolation route` as the only change to training, plus the `--log-candidate-locked` diagnostic:

| Seed | Stage-A tune: extended / core dev (from 12/24, 5/8) | Stage-B new dev after each tune (from 0/8) | Stage-A dev during stage B | Stage A locked | Stage B locked | Total | HumanEval gate | HumanEval audit | Audit with blocks forced on: A / B / both |
|---|---|---|---|---|---|---|---|---|---|
| 0 | **24/24 / 8/8** | **4** | 24 → 24 | 9/12 | 12/12 | 21/24 | 34/40 | 35/40 | 35 / 34 / 34 |
| 1 | **24/24 / 8/8** | **8** | 24 → 24 | 9/12 | 11/12 | 20/24 | 34/40 | 35/40 | 35 / 35 / 35 |
| 2 | **21/24** / 5/8 | **5** | 21 → 21 | 9/12 | 8/12 | 17/24 | 34/40 | 35/40 | 34 / 35 / 34 |
| Frozen `v0`, per seed | | | | 3/12 | 0/12 | 3/24 | 34/40 | 35/40 | |
| Section 6 (3 seeds) | 1 of 11 tunes improved | 5 of 5 improved | | 19/36 | 31/36 | 50/72 | 104/120 | 108/120 | |
| Section 7 (3 seeds) | 3 of 3 promoted (2 improved core dev) | 3 of 4 improved | | 23/36 | 19/36 | 42/72 | 97/120 | 106/120 | |
| Routed (3 seeds) | 3 of 3 promoted (2 improved core dev) | 3 of 3 improved | | **27/36** | **31/36** | **58/72** | 102/120 | 105/120 | 104 / 104 / 103 of 120 |

- **The comparison with section 7 is paired.** In every seed the routed run's stage-A tune repeats section 7's bit for bit (same practice exercises, same losses, same `v1`), so the stage-A rates above are section 7's, unchanged. Its stage-B stream is solved by that same `v1`, so stage B trains on the same pairs (4, 4 and 3 verified). Only the stage-B tune differs (its own block on the frozen base, without the nine stage-A pairs, frozen-base KL teacher), together with the routed evaluation.
- **Per attempt, stage-B dev shows no gain.** The routed stage-B tunes reached 4, 8 and 5 of 8 new-dev checks (17/24), against 8, 0, 8 and 7 (23/32) for section 7's four stacked tunes. All three routed tunes improved and promoted on the first try. Section 8, with eight tunes per arm, found 60/64 from the frozen base against 42/64 stacked with the stage-A pairs; three or four tunes per side here do not reproduce that difference. The new-stage gate has only two tasks, and at this size dev and locked can disagree. Seed 0's routed stage-B tune nearly repeats arm C's first seed-0 tune from section 8 (same pairs and tune seed; the two loss curves stay within 0.04 of each other at every step). That tune reached 8/8 new dev, against 4/8 here, and both scored 12/12 on stage-B locked.
- **Stage A keeps all of `v1`.** Final stage-A locked is 9/12 in every seed, exactly what the stage-A adapters score alone, against 9, 8 and 6 after stacking. Stage-A dev is unchanged by each stage-B tune, because stage-A prompts never see the stage-B block.
- **Stage B: 31/36 against 19/36 on the same pairs** (12, 11 and 8 against 4, 8 and 7 per seed). `replay_pair_count` goes from 4/12 to 12/12 and `processed_snapshot` from 4/12 to 8/12; `next_generation` is 11/12 in both. These are single promoted candidates, and in seed 1 section 7 promoted its second stage-B tune where the routed run promoted its first. Most of seed 0's gap is within drift: section 8's re-run of section 7's seed-0 stage-B tune scored 12/12, not 4/12. The firmer comparison is section 8's eight evaluate-only candidates per arm: stage B averages 11.5/12 when tuned on the frozen base, as here, against 9.0/12 when stacked with the stage-A pairs, as in section 7. Seed 2's missing checks are all `processed_snapshot` (0/4). In that seed the stream task `apply_processed_batch` failed verification in both runs, so stage B never trained on the one pair that uses `load_processed`, the same gap section 7 found in three stacked runs.
- **HumanEval.** The final gate and audit scores equal the frozen model's in every seed, because every HumanEval prompt was routed to the frozen base. With the blocks forced on, the audit is 103–104 of 120 against 105 frozen, so the blocks would cost at most two problems if a HumanEval prompt were routed to them.
- **Cost.** The runs took 93–96 minutes against 66–75 for section 7. The extra time comes from the two diagnostics (scoring every candidate on the locked tasks, the forced-on audit) and from re-scoring the active adapter's gate rows each time the router changes. Peak training VRAM is unchanged at 12.0 GB.
- In every seed the final router sent each dev, extended-dev, probation and locked task to its own stage (16 of 16), and all 48 multiple-choice and 80 HumanEval probe prompts to the frozen base. Before stage B had a class, its tasks went to stage A; none of them was scored by a gate or a locked evaluation in that state.

Summaries are in `results/repo_api_v03/route_seed{0,1,2}/` and the composition check in `results/repo_api_v03/compose/`.

Caveats.

- **The router has an easy job here.** The two stages use disjoint APIs (`EpisodeLog` and `AdapterStore`), and their prompts share few identifiers. In these runs, once each stage had a class, the router assigned every held-out task to its true stage. Tasks that mix both APIs, or a stage whose prompts look like another stage's, would not be split this cleanly, and nothing here tests that.
- **The HumanEval guard measures routing, not the blocks.** Nothing in the code forces a probe prompt to the frozen base; the router just picks the nearest class. In every seed it sent all HumanEval and multiple-choice probe prompts to `general`. HumanEval prompts go there because the `general` class includes the 24 general-KL HumanEval prompts, which are disjoint from the gate and audit problems but look like them. The multiple-choice items go there because of the QA replay keys. Without the HumanEval keys, an offline check (stream prompts as stage keys) sends almost every HumanEval prompt to a stage block: 39 of 40 gate and 39 of 40 audit prompts to stage A while only stage A has a class, and 37 and 38 of 40 to stage B once it has one. So in these runs the guard could not fail for adapter reasons. The driver therefore also scores the audit with each stage's blocks forced on (`coding_probe.audit_blocks_forced_on` in the summary), which is the number that says what the blocks do to general coding.
- **The old-stage and retention gates go quiet too.** Stage-A prompts never see the stage-B block, and the QA probes route to the frozen base, so old-stage dev and retention can change only if the router reassigns a prompt; in these runs they were identical before and after every stage-B tune. Old stages are now protected by the router, and the gates check the router only on the prompts they score.
- **The stage-B stream is still solved with `v1`.** While stage B has no class, its prompts route to stage A, so the stage-B stream tasks are solved with `v1` active, as in section 7's pipelines.
- **Noise.** A single candidate's locked score moves by up to 8 of 12 checks with numerical drift alone (section 8).

### Flags added in v0.3

Defaults behave as before.

- `--log-candidate-locked` scores every tuned candidate, promoted or not, on the locked tasks of its stage and earlier stages, and records the result per tune as `candidate_locked`; no gate reads it. `--save-candidate-adapters` also saves each scored candidate to `candidate_adapters/s<stage>_t<attempt>.pt` next to the summary.
- `--old-stage-pairs drop` keeps earlier stages' code pairs out of a stage's replay and KL distillation; QA replay and the `--general-distill` pairs stay.
- `--stage-isolation grow_mask` trains each new block on the frozen base (older blocks masked out, KL teacher included) and sums all blocks at inference. `--stage-isolation route` trains the same way and routes at inference. Both imply `--old-stage-pairs drop`, and `route` cannot be combined with `--init-adapter`. `grow_mask` was not run end to end. The summed row of the composition check stands in for what a `grow_mask` block does at inference: arm-C blocks train on the frozen base with the same pairs and KL teacher, and differ from a `grow_mask` block only in the parametrisation (a plain rank-4 tune instead of a new block inside a grown adapter). It does not stand in for a gated `grow_mask` run. Every summed candidate is below `v1`'s 24/24 on stage-A dev (14–22/24), and section 8's gate rejected candidates at 21/24 and below, so such a run would most likely have kept `v1`.
- `scripts/compose_adapters_eval.py --block STAGE=PATH[:START:END] --modes base,sum,oracle,only:S` scores saved blocks alone, summed, or routed by true stage, on one loaded model. It scores the locked tasks by default; `--splits dev,extra_dev,probation,locked` adds the dev, extended dev and probation tasks used in the composition check above.

---

# Part 4: Qwen2.5-Coder-7B-Instruct, a mechanism bake-off

Qwen2.5-Coder-7B-Instruct replaces the 14B backbone to cut per-seed wall-clock time (the v0.3 14B runs took 66–96 minutes per seed, about 90 for the routed recipe, and peaked at up to 14.2 GB) and to free VRAM for multi-seed mechanism comparisons.

The plan is a head-to-head comparison on the same two stages, the same deterministic pytest verifier and the same HumanEval guard: routed LoRA (section 9's recipe), per-stage KV-cache cartridges, and disjoint sparse weight updates, optionally followed by a renamed-API unlearning probe. Every mechanism is judged on three things: whether it lifts 0%-context recall of the repository API, whether the model still reads the API when it is in the prompt, and whether general coding holds.

### 10. A 100%-context doc-following guard

Section 4 found that the 14B stage-A adapter read the API worse than the frozen model when the source was in its prompt (17/24 locked checks against 24/24). None of the existing gates could see this: the dev and probation tasks are scored without the API source. `--doc-guard` adds that check as a gate.

- **Tasks.** The dev, extra dev and probation tasks of both stages (10 tasks, 40 hidden checks: 28 stage A, 12 stage B), each with its stage's full API source in the prompt, exactly as `scripts/repo_api_context_budget.py` shows it at 100% (no visible tests). The extra dev tasks are always included, so the set does not depend on `--extended-dev`. Locked tasks never enter it.
- **Rule.** After the promotion gate accepts a candidate and before the HumanEval probe, the candidate is blocked when its pass rate falls more than `--doc-guard-tolerance` (default 0.05, i.e. 2 of 40 checks) below the frozen model's. The reference is fixed: the frozen model is measured once per run, so drift cannot accumulate over stages. A missing reference, a non-finite pass rate or a non-finite tolerance blocks promotion. A candidate the guard blocks is not probed on HumanEval.
- **Every candidate.** `--doc-guard-log-all` scores every tuned candidate on the guard, including those the dev gates reject, so each mechanism gets a per-attempt 100%-context rate. Only candidates both gates accepted are gated by it.
- **Locked reports.** With `--doc-guard`, the locked tasks are also scored with the API source in the prompt: frozen, after each stage, and final, with a paired comparison. This is a separate generate call; no gate reads it, and the 0%-context locked results are unchanged (a driver test pins that every other generate call is identical with and without the flag).

**Repetition penalty.** The 7B checkpoint's `generation_config.json` sets `repetition_penalty` to 1.1 (the 14B's sets 1.05), and greedy generation applies it. It penalises every token already in the input, including API names and starter code that the model should copy from its prompt, while knowledge held in weights or a KV cache escapes it. All 7B runs therefore pass `--repetition-penalty 1.0`, recorded in the summary config. The frozen baseline was also run at the default 1.1; section 11 shows what that changed.

### 11. Frozen 7B baseline

`--frozen-only` measures the frozen model and stops. Both runs used the pinned verifier (`--verifier-hash-seeds 0,1,2`) and the HumanEval gate and audit subsets of section 6 (40 problems each).

| Frozen model | Locked, no API (24 checks) | Locked, API in prompt | Doc-guard tasks, no API (40) | Doc-guard tasks, API in prompt | HumanEval gate / audit (40 each) | Multiple choice (48) |
|---|---|---|---|---|---|---|
| 7B, repetition penalty 1.0 | 7 (A 7, B 0) | 21 (A 9, B 12) | 19 (A 19/28, B 0/12) | **37** (A 25/28, B 12/12) | 36 / 33 | 42 |
| 7B, default penalty 1.1 | 7 (A 7, B 0) | 24 (A 12, B 12) | 0 (A 0/28, B 0/12) | **37** (A 25/28, B 12/12) | 36 / 34 | 42 |
| 14B (penalty 1.05; sections 4 and 6) | 3 (A 3, B 0) | 24 (A 12, B 12) | – | – | 34 / 35 | 46 |

- **The guard's reference is 37/40.** A 7B candidate must keep at least 35 of the 40 doc-guard checks with the API in its prompt.
- **7B starts with more stage-A recall than 14B.** Blind, it passes 7 of 12 stage-A locked checks (14B: 3) and, at 1.0, 19 of 28 stage-A doc-guard checks; stage B is 0 for both models. Stage A has more room to show a gain on 14B than on 7B.
- **7B reads the API in its prompt about as well as 14B.** With the source in its prompt it reaches 21/24 locked at 1.0 and 24/24 at 1.1 (14B: 24/24); the gap at 1.0 is one `diff_line_counts` answer (below). On the doc-guard tasks the three misses (25/28 stage A) are the same tasks at both settings. A mechanism that only reproduces in-context reading, such as a cartridge built from the source, should reach about these numbers at best.
- **General coding is level on HumanEval.** 36 + 33 of 80 at 1.0 against 14B's 34 + 35; multiple choice is 42/48 against 46/48.
- **Cost.** A frozen-only run took 11.5 and 12.4 minutes; the model loads in 11–20 seconds and occupies 5.6 GB, and peak VRAM during evaluation was 5.94 GB in both runs (14B: up to 14.2 GB).

What the default penalty changed:

- **The default penalty makes the model rewrite the starter code's import line.** Every prompt, with or without the API, shows the function to implement beneath its stage's import line (`from nme.idle_sleep import SleepEpisode, append_episode, …`). At 1.0 the model keeps that line. At 1.1 it rewrote it in all seven stage-A doc-guard tasks, to names `nme.idle_sleep` does not have (`Episode`, `get_verified_episodes`, `get_verified_episodes_by_task`, …), so each solution fails at import and every check fails: 0/40 against 19/40. The three stage-A locked tasks have prompts of the same shape, yet kept the line at 1.1 and scored the same 7/24 as at 1.0. Generating every prompt on its own instead of in pairs gives the same split (0 of 7 doc-guard tasks keep the line, 3 of 3 locked tasks do), so batching and left padding are not the cause; the prompts differ only in the task description and function name. That rerun also shows how much batch composition alone moves greedy answers: at 1.0 the doc-guard tasks score 22/40 one at a time against 19/40 in pairs.
- **With the API in the prompt, the penalty changed one task.** The doc-guard tasks scored 37/40 at both settings, task by task. On the locked tasks 1.1 scored 24/24 against 21/24, but all three checks come from one stage-A task (`diff_line_counts`): the 1.0 output used the API correctly and then counted `+` and `-` characters instead of changed lines. HumanEval moved by one audit problem (34 against 33), and two gate problems swapped.
- **All 7B runs use 1.0.** At 1.1 the 0%-context numbers, which the dev gates also see, would partly measure the import rewrite rather than what the model knows about the API.

Summaries are in `results/repo_api_v04/frozen_rp10/` and `results/repo_api_v04/frozen_rpdefault/`.

### 12. Routed LoRA on 7B (three seeds)

Section 9's routed recipe, unchanged except for `--model-id Qwen/Qwen2.5-Coder-7B-Instruct --repetition-penalty 1.0` and the doc guard with every candidate scored (`--doc-guard --doc-guard-tolerance 0.05 --doc-guard-log-all`). Each run starts with the frozen measurements of section 11, and in all three seeds they reproduce the frozen-only run exactly, down to the code of every locked answer.

| Seed | Stage-A tunes: new dev per tune (from 18/24) | Stage-B tunes: new dev per tune (from 0/8) | Stage A locked | Stage B locked | Total | Locked, API in prompt | Doc guard, final (40) | HumanEval gate / audit | Audit with blocks forced on: A / B / both |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 14, 14, 18, 21; none promoted | 0, 0, 0, 0; none promoted | 7/12 | 0/12 | 7/24 | 21/24 | 37 | 36 / 33 | no blocks |
| 1 | 16, 17, **19** (promoted) | **4** (promoted) | 9/12 | 12/12 | **21/24** | 21/24 | 36 | 36 / 33 | 33 / 32 / 32 |
| 2 | 14, 13, 9, 13; none promoted | **4** (promoted) | 7/12 | 4/12 | 11/24 | 17/24 | 37 | 36 / 33 | – / 31 / – |
| Frozen 7B, per seed | | | 7/12 | 0/12 | 7/24 | 21/24 | 37 | 36 / 33 | 33 |
| 7B routed, 3 seeds | 2 of 11 tunes improved, 1 promoted | 2 of 6 improved, 2 promoted | 23/36 | 16/36 | **39/72** | 59/72 | | 108 / 99 of 120 | |
| 14B routed, 3 seeds (section 9) | 3 of 3 promoted (2 improved core dev) | 3 of 3 improved | 27/36 | 31/36 | 58/72 | | | 102 / 105 of 120 | 104 / 104 / 103 of 120 |

- **Per attempt, stage A rarely improves dev, because the frozen 7B already passes 18 of its 24 checks** (14B: 12). Two of eleven tunes improved: seed 0's 21/24 was rejected (the bootstrap lower bound over six tasks was −0.125, below the −0.05 margin) and seed 1's 19/24 was promoted. The other nine scored 9–18, none above the frozen 18. The one promoted block adds two locked checks (`total_verified_tests` 2/4 → 4/4); across all eleven candidates stage-A locked averages 7.6/12 against the frozen 7.
- **Stage B: two of six tunes improved dev, both to 4/8, both promoted on the first try.** In seed 0 all four tunes stayed at 0/8 although the task loss fell from 0.61 to below 0.0002 and the block did change the stage-B dev answers (stage-A prompts were routed away, as designed); the answers still called `AdapterStore` methods that do not exist, such as `store.active_generation()`. The same four candidates scored 4, 4, 4 and 8 of 12 on stage-B locked (frozen 0), which the dev gate cannot see. The promoted blocks reached 12/12 (seed 1, all three tasks) and 4/12 (seed 2, `replay_pair_count` only). The stage-B stream was solved by `v0` in seeds 0 and 2 and by `v1` in seed 1 (3, 4 and 3 verified pairs).
- **Locked: 39/72 against 21/72 frozen.** Seed 1 reaches 21/24 without the API in its prompt, the frozen model's score with the full API source in its prompt. Over three seeds this is 18 checks above frozen, against 49 for 14B (58/72 from 9/72), with less room on stage A and fewer stage-B promotions.
- **The doc guard never changed a decision, and missed one loss.** It gated the three candidates that passed the dev gates (37, 36 and 37 of 40, all within tolerance). Scoring every candidate shows that 5 of the 17 would have been blocked (33, 33, 26, 23 and 23 of 40), but the dev gates had already rejected all five. Seed 2's promoted stage-B block kept the guard's stage-B checks at 12/12 while it cut the stage-B locked tasks with the API in the prompt from 12/12 to 8/12 (`processed_snapshot` 4/4 → 0/4). The guard's stage-B part is three tasks, 12 checks, so it is a coarse view of stage B.
- **HumanEval.** The final gate and audit equal the frozen model's in every seed, because every probe prompt was routed to the frozen base (all 48 multiple-choice and 80 HumanEval prompts in every seed). With the blocks forced on, the audit is 31–33 of 40 against 33 frozen.
- **Cost.** 74–87 minutes per seed (14B routed: 93–96) and 6.8–7.1 GB peak training VRAM (14B: 12.0 GB). CPU-only development work ran on the same machine during all three seeds (six threads of 24), so these times may be slightly longer than on an idle machine.
- In every seed the final router sent each dev, extended-dev, probation and locked task to its own stage (16 of 16). Stage-A practice accepted 3 of 6 variation exercises in every seed.

Section 9's caveats carry over: the router has an easy job with two disjoint APIs, the HumanEval guard measures routing rather than the blocks, and a single candidate's locked score moves by several checks with numerical drift alone. Three seeds of one to four tunes per stage are too few to compare 7B and 14B per attempt with any confidence.

Summaries are in `results/repo_api_v04/route_seed{0,1,2}/`.

### 13. KV-cache cartridges behind the stage router (no weight updates)

Each stage gets a cartridge instead of a LoRA block. A cartridge is a key/value prefix for every attention layer, taken from the frozen model reading that stage's API document; the prompts the router sends to that stage attend to it. The weights never change. `--cartridge-init am` compacts the cached document (1,277 tokens for stage A, 1,220 for stage B) to 352 keys and values per layer and KV head with Attention Matching:
- keys are kept by how much attention they get from reference queries, with the first key always kept. The reference queries are the frozen model's queries on the stage's verified sleep pairs, read with the document in front of them, at most 8,192 per KV head;
- a bias per kept key is fitted by non-negative least squares;
- the values are refitted by least squares.

That is 10.1M numbers, the size of the rank-4 LoRA. Two more arms bracket it:
- `kv_full` keeps the whole document cache (36.6M numbers for stage A, 35.0M for stage B). It is a ceiling for a cartridge built from this document, not for the model with the API in its prompt.
- `kv_trunc` keeps the first 352 document tokens: the header, imports, private helpers and the opening lines of `SleepEpisode` or `AdapterStore`, but none of the public functions or methods. It is a control.

`--cartridge-train kl` adds 48 Adam steps of top-64 KL toward the frozen model reading the document. A retry would rebuild an untrained cartridge identically, so the untrained arms get one attempt per stage; the trained arm gets four.

Everything else is section 12's routed run: the same router, dev, non-inferiority, doc-guard and HumanEval gates. Each run replays the routed-LoRA run of the same seed (`--stream-from`). It stops unless its frozen measurements, the practice accepted before its first sleep cycle and its routers match that run's; all six runs matched. So the cartridge runs learn from exactly the verified pairs the LoRA runs learned from. The arms and the reading criteria below were written down before the first cartridge run.

**Seed 0, four arms**

| Arm | Size | Stage-A new dev per attempt (from 18/24) | Stage-B new dev (from 0/8) | Locked A / B | Total | Locked, API in prompt | Doc guard, final (40) | KL to the doc reader, A / B | Minutes |
|---|---|---|---|---|---|---|---|---|---|
| `kv_full` (ceiling) | whole document, 35.0–36.6M | **24** (promoted) | **7** (promoted) | 9/12 / 12/12 | **21/24** | 21/24 | 39 | 0.0003 / 0.0004 | 27.9 |
| `am` | 352 keys per layer and KV head, 10.1M | **24** (promoted) | **7** (promoted) | 9/12 / 12/12 | **21/24** | 17/24 | 39 | 0.0042 / 0.0028 | 32.5 |
| `am` + KL training | same, 10.1M | 21 (rejected), **24** (promoted) | **7** (promoted) | 9/12 / 12/12 | **21/24** | 17/24 | 36 | 0.0052 / 0.0030 | 35.8 |
| `kv_trunc` (control) | first 352 tokens, 10.1M | 16 (rejected) | 0 (rejected) | 7/12 / 0/12 | 7/24 | 21/24 | 37 | 0.33 / 0.43 | 20.1 |
| Frozen 7B | | | | 7/12 / 0/12 | 7/24 | 21/24 | 37 | 0.63 / 0.65 (no cartridge) | |

**`am`, three seeds**

| Seed | Stage A: new dev, doc guard | Stage B: new dev, doc guard | Stage A locked | Stage B locked | Total | Locked, API in prompt | Doc guard, final (40) | HumanEval gate / audit | Audit with cartridges forced on: A / B |
|---|---|---|---|---|---|---|---|---|---|
| 0 | **24**, 40 (promoted) | **7**, 39 (promoted) | 9/12 | 12/12 | **21/24** | 17/24 | 39 | 36 / 33 | 33 / 33 |
| 1 | 24, 33 (rolled back by the doc guard) | **7**, 36 (promoted) | 7/12 | 12/12 | **19/24** | 17/24 | 36 | 36 / 33 | – / 33 |
| 2 | **24**, 36 (promoted) | **7**, 35 (promoted) | 9/12 | 12/12 | **21/24** | 17/24 | 35 | 36 / 33 | 33 / 33 |
| Cartridges, 3 seeds | 3 of 3 improved, 2 promoted | 3 of 3 improved, 3 promoted | 25/36 | 36/36 | **61/72** | 51/72 | | 108 / 99 of 120 | |
| Routed LoRA, 3 seeds (section 12) | 2 of 11 tunes improved, 1 promoted | 2 of 6 improved, 2 promoted | 23/36 | 16/36 | 39/72 | 59/72 | | 108 / 99 of 120 | |
| Frozen 7B, 3 seeds | | | 21/36 | 0/36 | 21/72 | 63/72 | 37 | 108 / 99 of 120 | 33 |

**Against the criteria written down before the runs:**
- **Helps** (3-seed locked total at least 27/72, no seed below the frozen 7/24): yes. 61/72; the lowest seed is 19/24.
- **Beats routed LoRA** (more than 39/72): yes, 61/72. Per attempt, all 6 cartridges improved their stage's dev, against 4 of 17 LoRA tunes.
- **Keeps general coding** (HumanEval gate and audit within 2 of 36 / 33, forced-on audit within 2 of 33): yes. Every `am` seed scored 36 / 33, and 33 with each cartridge forced on.
- **Keeps reading** (final doc guard at least 35/40 and locked with the API in the prompt at least 19/24, in every seed): **no**. The doc guard passed (39, 36, 35), but locked with the API in the prompt was 17/24 in every seed, all from one task.

What the runs show:
- **Untrained, the compacted cartridge matches the whole-document ceiling on blind recall.** Wherever a stage-A cartridge was promoted (seeds 0 and 2, and seed 0 with KL training), locked without the API matched the frozen model with the API in its prompt, task by task, at 21/24. The one stage-A task it adds is `total_verified_tests` (2/4 → 4/4). Stage B went from 0/12 to 12/12 in all three seeds; routed LoRA reached 12/12 in one.
- **Every cartridge improved its stage's dev on its one attempt.** Stage A went from 18 to 24/24 three times and stage B from 0 to 7/8 three times. The seeds differ only through their verified sleep pairs. Seeds 0 and 2 had the same stage-B pairs, so they built the same stage-B cartridge (identical slot digest and KL). That is 5 distinct cartridges, not 6. Three seeds of this arm are therefore less independent than three LoRA seeds, whose training adds its own randomness.
- **It breaks one task when the API is also in the prompt.** With the stage-B cartridge on and the API source in the prompt, the model answers `processed_snapshot` with `return store.load_processed()`. That returns a set, not a sorted list, so the task fails all 4 checks. This happened in every seed and in the KL-trained arm.
  - Without the API in the prompt, the same cartridge writes `sorted(store.load_processed())` and passes, as the frozen model does with the API.
  - The whole-document cartridge keeps 21/24.
  - Routed LoRA's seed-2 block failed the same task the same way (section 12). The same task carried most of section 7's stacking loss.
  - The doc guard cannot see it, because none of its tasks uses `load_processed` (section 7). With every stage-B cartridge, including the whole-document one, the guard's stage-B part was 11 of 12 against the frozen 12. That lost check is on `active_generation`, whether `processed_snapshot` broke or not.
- **The doc guard stopped a candidate for the first time.** Seed 1's stage-A cartridge improved dev to 24/24 and passed non-inferiority. It also cut the guard's stage-A checks from 25 to 21 of 28 (33/40 overall, below the limit of 35), so the runner rolled it back, and seed 1's stage A stays at the frozen 7/12. The other stage-A cartridges scored 36 to 40 on the guard.
- **KL training made the cartridge worse.** 48 Adam steps at learning rate 2e-2 raised the KL to the model reading the document in every attempt, both on the training positions and on a held-out probe that asks the model to repeat the document:

  | | Training positions, before → after | Held-out probe, before → after |
  |---|---|---|
  | Stage A, attempt 1 | 0.0042 → 0.0093 | 0.19 → 0.22 |
  | Stage A, attempt 2 | 0.0042 → 0.0052 | 0.19 → 0.22 |
  | Stage B | 0.0028 → 0.0030 | 0.16 → 0.18 |

  - The logged per-step loss shows why. Within the first few steps it rose from 0.003–0.004 to 0.06–0.16, and by step 48 it was only back near where it started. The learning rate is too high for a starting point this close.
  - The first stage-A attempt reached 21/24 on dev (from 18; the untrained cartridge reached 24). It was rejected because the bootstrap lower bound over six tasks was −0.125, below the −0.05 margin, as for section 12's seed-0 LoRA tune at 21/24.
  - Locked scores were the same as the untrained arm's, and the final doc guard was lower (36 against 39).
  - The plan ran seeds 1 and 2 on "the better of am / am_kl" without saying how to rank them. With locked scores tied, the untrained arm was chosen for its higher final doc guard, lower KL and first-try promotion.
  - In one seed and three attempts this recipe did not improve on the Attention Matching start; that is not a test of trained cartridges in general.
- **Compaction keeps what the sleep pairs attend to, not the whole document.** On the sleep pairs, the same pairs Attention Matching took its reference queries from, the compacted cartridge's KL to the model reading the document is 0.003–0.005 (no cartridge 0.63–0.68; whole document 0.0003–0.0004). On the held-out repeat-the-document probe it is 0.16–0.21 (no cartridge 0.61–0.67; whole document below 0.000001). The first 352 document tokens alone stay at 0.33–0.45 and changed nothing: both stages were rejected (dev 18 → 16 and 0 → 0). So the gain needs the API content; a same-size prefix without it does not help. This control cannot separate Attention Matching's key selection from its fitted biases and values.
- **HumanEval and probes.** The gate and audit equal the frozen model's in every run, because the router sends every probe (48 multiple-choice, 80 HumanEval) to the frozen base, as in section 12. With the cartridges forced on, the audit is 33–34 of 40 against 33. This implementation puts at most one cartridge in a prompt (concatenating two was deferred), so there is no audit with both on.
- **Cost.** 28–34 minutes per seed for `am` (routed LoRA: 74–87).
  - Building a cartridge, with its KL measurements, takes 30–44 seconds per stage.
  - Peak VRAM while building or training a cartridge is 6.9–7.0 GB (LoRA: 6.8–7.1).
  - Stage-A practice uses the same exercises and accepts the same answers. It took 382–399 seconds, against 777–859 in the LoRA runs, which generate through the LoRA wrapper.
  - CPU-only development work ran on the same machine during these runs, so these times may be slightly longer than on an idle machine.

Caveats:
- Section 9's caveats carry over: the router has an easy job with two disjoint APIs, and the HumanEval guard measures routing, not the cartridges.
- Each stage made one deterministic attempt: stage A from 6 verified pairs (3 stream solutions, 3 practice answers), stage B from 3 or 4.
- The reading failure is one task, 4 checks, and no doc-guard task covers it.
- Here a cartridge needs the router, because this implementation puts one cartridge in a prompt; concatenated cartridges were not tested. Whether per-stage updates can share a model without a router (section 9: summed LoRA blocks interfere) is left to a concatenation arm and to disjoint sparse updates.

Summaries are in `results/repo_api_v04/cart_kv_full_seed0/`, `cart_am_kl_seed0/`, `cart_kv_trunc_seed0/` and `cart_am_seed{0,1,2}/`.

### 14. Summed LoRA blocks on 7B: no stacking tax by the pre-registered test; sparse runs not started

Step 3 asks whether per-stage weight updates confined to disjoint sets of weight entries can be summed on every prompt, with no router, without the interference that section 9 found when summing LoRA blocks on 14B. A sparse arm can only show that it removes a tax if summed LoRA blocks pay one, so the plan measured that first, on LoRA alone (Phase 0). Its quantities and reading rules were committed with the report script (`scripts/e0_tax_report.py`, commit 57a1bea) before the first run.

The pre-registered test reads the tax in NLL, and it finds none in either direction on these two stages. Summing does cost stage A 2.3 of 40 verifier checks, an interval above 0, but the rule does not decide on checks. The rule then offered two options: stop, or repeat Phase 0 on 14B, where section 9 measured a large tax. We stopped.

The sparse mechanism (`--mechanism sparse`, flags below) is built. It passes its CPU tests and a CPU run of its smoke script on Qwen2.5-Coder-0.5B-Instruct, but it has never run on the GPU, so this section says nothing about sparse updates.

**Design.** Three seeds, each pinned to its routed-LoRA run from section 12 with `--stream-from --stream-parity`. Every run reads its stream solutions from the routed run, so it trains on the same verified pairs. A run stops unless its frozen measurements match the routed run's, and a stage-A run also its stage-A practice (the stage-B runs have none). There is no router, so the router checks are recorded as skipped. All six runs matched.
- **Stage-A run.** Section 12's recipe with `--stage-isolation grow_mask` instead of `route`. Training is the same: each stage's rank-4 block trains on the frozen base with the other blocks masked off. Inference differs: every block is summed on every prompt, with no router. The run covers stage A only, with four tune attempts. Each attempt is gated, none is promoted (`--evaluate-only`), and each is saved: A_0 to A_3.
- **Stage-B run.** Starts from A_0 and makes four stage-B attempts, B_0 to B_3, each gated as A_0 + B_j summed.
  - Under grow_mask a stage-B block trains with the stage-A block masked off, and no promoted pair is replayed. So given the same training pairs, it does not depend on the stage-A block's values.
  - The pairs are the same in every run: they come from the routed run, where seed 1's stage-B stream was solved with its stage-A block active and seeds 0 and 2's by the frozen model (section 12).
  - Two checks confirm it. A CPU check on a toy model found the trained stage-B block bitwise identical for two different stage-A blocks. On the GPU, seed 1's routed stage-B block, trained next to A_2, is bitwise equal to B_0 here, trained next to A_0.

  So every A_i can be paired with every B_j, and no stage-A block has to be chosen.
- **Composition** (`scripts/compose_adapters_eval.py`). It works on the held-out tasks, without the API in the prompt:
  - it generates and verifies the frozen model, each block alone and the four diagonal sums A_k + B_k;
  - for all 16 sums, it scores the teacher-forced NLL of each task's reference solution.

  Held out means every task the stage does not train on:
  - for stage A (T_A): the 2 dev, 4 extended-dev, 1 probation and 3 locked tasks (40 checks);
  - for stage B (T_B): the 2 dev, 1 probation and 3 locked tasks (24 checks).

The quantities, for each direction d (A or B), were written down before the runs:
- **tax_d**: how much adding the other stage's block raises the NLL on T_d over stage d's own block alone. It is averaged over the tasks and all 16 pairs.
- **gain_d**: how much stage d's own block alone lowers the NLL on T_d against the frozen model.
- **ptax_d** and **pgain_d**: the same two in verifier checks, on the four diagonal pairs.
- **Intervals**: 95%, from 10,000 bootstrap replicates. Each replicate draws the tasks once, shared by all seeds. Within each seed it draws the A attempts and the B attempts independently. The seeds themselves are not resampled.

The test V_d, "LoRA pays a tax in direction d", holds only if the lower bounds of both tax_d and gain_d are above 0: the block learned something, and summing loses some of it. Both are NLL quantities. A second reading, V_pass_d (the lower bound of ptax_d above 0), only decides how a tax is worded once V_d holds.

If neither direction passes V_d, Phase 0 stops. After seeds 0 and 1, tax_B's interval included 0 but its point estimate was positive. The rule resolves that case with a third seed before deciding, so seed 2 was run, and the reading below uses all three.

**Per attempt**

| Seed | Stage-A dev per attempt (frozen 18/24) | Stage-B dev per attempt, A_0 + B_j (frozen 0/8) | Stage-B dev, B_j alone | Stage-A dev under A_0 + B_j (A_0 alone) | Doc guard, A_0 + B_j (A_0 alone; frozen 37/40) |
|---|---|---|---|---|---|
| 0 | 14, 14, 18, **21** | 0, 0, 0, 0 | **1**, 0, 0, 0 | 8, 18, 10, 17 (14) | 30, 39, 29, 36 (39) |
| 1 | 16, 17, **19**, 16 | **8**, 0, 0, **4** | **4**, 0, 0, **4** | 16, 19, 11, 12 (16) | 33, 33, 36, 35 (36) |
| 2 | 14, 13, 9, 13 | **4**, **4**, 0, **4** | 0, 0, 0, **4** | 12, 12, 9, 12 (14) | 30, 28, 23, 28 (26) |
| 3 seeds | 2 of 12 improved | 5 of 12 improved | 4 of 12 improved | 3 higher, 1 equal, 8 lower | 4 of 12 at 35 or more |

- **Stage A repeats section 12.** In every seed the stage-A attempts reproduce the routed run's tunes exactly, in dev and in final task loss, for all 11 attempts the routed runs made. In seed 1 the routed run kept both stages, and its two blocks are bitwise equal to A_2 and B_0 here. So the stage-A rates above are section 12's, plus seed 1's fourth attempt. The frozen 7B already passes 18 of the 24 stage-A dev checks.
- **No summed stage-B candidate would have been promoted.** Seven of the twelve did not improve stage-B dev. Of the five that did:
  - four failed the stage-A dev gate because stage-A dev fell under the sum (seed 1: 16 → 12; seed 2: 14 → 12, three times). For one of the seed-2 candidates, B_0, the run records the retention NLL check as the reason, which it also failed;
  - seed 1's B_0, at 8/8, passed the dev gates and was rolled back by the doc guard at 33/40.

  Routed, seeds 1 and 2 promoted a stage-B block (section 12), and in seed 1 it was this same B_0. The stage-A dev these gates protect is A_0's. In every seed A_0 is a candidate that its own gate rejected, and it scores below the frozen model on stage-A dev (14, 16 and 14 against 18). A real grow_mask run would have kept a stage-A block only in seed 1, and that block is A_2.

**The pre-registered reading** (three seeds). NLL is the mean per reference token; the frozen model scores 0.266 on T_A and 0.413 on T_B.

| | Stage A (T_A) | Stage B (T_B) |
|---|---|---|
| tax_d, NLL | 0.0099 [−0.010, 0.031] | 0.0002 [−0.024, 0.018] |
| gain_d, NLL | −0.032 [−0.087, 0.025] | **0.176 [0.032, 0.324]** |
| ptax_d, checks | **2.3 [0.4, 4.6]** of 40 | 0.7 [−3.6, 4.8] of 24 |
| pgain_d, checks | −1.1 [−9.2, 6.3] of 40 | **11.4 [5.2, 17.8]** of 24 |
| V_d (NLL) | no: no tax and no gain | no: a gain, but no tax |
| V_pass_d (checks; wording only) | holds | no |

- **Stage A learned nothing the NLL test can tax, but summing still costs it checks.**
  - The frozen 7B passes 26 of the 40 held-out stage-A checks. The stage-A blocks alone average 24.9 (16 to 30), and their NLL gain is negative in every seed.
  - Summed with a stage-B block, they lose 2.3 more checks, averaging 22.6, and that interval lies above 0.
  - V_A still fails, twice over: the NLL tax's interval includes 0, and the blocks show no NLL gain. The check tax does pass V_pass_A, but the rule uses that reading only to word a tax once V_A holds.
- **Stage B learned, and summing costs it nothing measurable.** The stage-B blocks alone pass 11.4 of 24 held-out stage-B checks (frozen 0); summed with a stage-A block, 10.8. The NLL tax is 0.0002, with an interval from −0.024 to 0.018.
- **On the locked tasks alone, the measure section 9 used, summing costs each stage less than one check on average.** These are 12 checks per stage, with no intervals.

  | Locked checks (of 12) | Frozen | Block alone | Summed | Section 9 (14B): alone → summed |
  |---|---|---|---|---|
  | Stage A | 7 | 7.75 | 7.08 | 9 → 4.5 |
  | Stage B | 0 | 7.83 | 6.92 | 11.5 → 8.5 |

  In seed 1 every stage-A block scores 9/12, alone and in its diagonal sum.
- **Decision.** Neither direction passes V_d, so the rule reads "no measurable LoRA stacking tax at 7B on these stages" and offers two options: stop, or repeat on 14B. We stopped. The sparse runs were not started. The plan had about 16 more GPU hours for them:
  - a GPU smoke test;
  - a learning-rate pilot;
  - two sparse arms on two seeds;
  - a three-seed run of the full pipeline, if one arm removed or reduced the tax.

What else the measurements show (descriptive; none of it was a pre-registered decision):
- **The blocks are barely selective, and the two parts of the tax largely offset each other.**
  - Each block's response to the other stage's sleep pairs is 83–91% of its response to its own. The response is the rms of the block's output on the frozen model's inputs to each module, and the figure is the median over modules for each block.
  - The tax splits into a non-additive part and the other block's effect alone. The non-additive part is positive in both directions (A 0.045 [0.022, 0.069], B 0.049 [0.002, 0.113]).
  - In direction A the other block's effect alone is negative: stage B's block alone lowers the stage-A NLL by 0.035 [0.005, 0.063]. In direction B the point is negative too, but its interval includes 0: stage A's block alone changes the stage-B NLL by −0.049 [−0.127, 0.006].
  - The two parts cancel in B (0.049 against −0.049) and largely in A (0.045 against −0.035, leaving 0.010, an interval that includes 0).
- **NLL and the verifier disagree.**
  - The stage-B blocks alone lower the stage-A reference NLL, yet they cut the stage-A checks from 26 to 15.8 of 40 on average.
  - With the API in the prompt, the sums change the held-out NLL by less than 0.005 on average (intervals within ±0.075), yet the doc guard falls from the frozen 37 to 31.5.
  - The pre-registered test reads NLL, so it can miss costs that show only in generated code.
- **In-context reading.**
  - On the doc guard (API in the prompt), the 12 diagonal sums averaged 31.5 of 40 (frozen 37), and 3 of the 12 reached 35.
  - Part of that drop is the stage-A blocks themselves: alone, in their own runs, they averaged 33.8 (7 of 12 reached 35). The runs and the composition score A_0 + B_0 the same in every seed, so the two sources compare.
  - Paired with their own stage-A block, the sums lose 3.5 and 3.75 checks on average in seeds 0 and 1. They gain 0.5 in seed 2, where the stage-A blocks alone already score 26, 39, 23 and 23.
  - The stage-B blocks alone were not scored on the doc guard, so the stage-B block's own effect cannot be separated from the effect of summing.
- **General coding barely moves.** Without a router, the HumanEval prompts also see the blocks. The diagonal sums score 31–34 of 40 on the audit (frozen 33, mean −0.6). Their top-64 KL to the frozen model on the canonical solutions is 0.014–0.020.
- **Batch size.** A_0 alone and B_0 alone were rescored at batch size 1 on the splits without the API, and no task's checks changed in any seed. The sums and the doc guard were not rescored.
- **Cost.** Per seed: 47–58 minutes for stage A, 41–45 for stage B and 51–59 for the composition. That is about 7.5 GPU hours in all, as planned with the third seed.

Caveats:
- This is a result about LoRA on 7B on these two stages, not about summing in general. Section 9's 14B stage-A block gained 6 locked checks (3 → 9) and lost 4.5 of them when summed. The 7B stage-A blocks gain under one locked check on average, so direction A has little that a tax could take.
- The pre-registered test reads NLL, and the verifier shows costs that it does not count:
  - 2.3 stage-A checks on the held-out tasks;
  - in the runs' own gates, none of the five stage-B candidates that improved stage-B dev survived the sum, and four of them failed the stage-A dev gate. That gate protects A_0's stage-A dev score, which is below the frozen model's in every seed (14, 16 and 14 against 18).
- There are twelve stage-A and twelve stage-B attempts across three seeds. Inference is conditional on each seed's verified pairs, which all attempts within a seed share.
- No claim about sparse updates: the code exists and has been tested on the CPU only.

Summaries are in `results/repo_api_v04/e0_lora_stage{A,B}_seed{0,1,2}/` and the compositions in `e0_lora_compose_seed{0,1,2}/`. The reports are in `results/repo_api_v04/e0_lora_report/`, each listed with the seed flags that produce it:
- `seeds01.json` (`--seeds 0,1`): the two-seed reading that called for seed 2. Rerun now, it also warns that seed 2 exists and is not read.
- `seeds01_vseeds012.json` (`--seeds 0,1 --v-seeds 0,1,2`): the pre-registered reading. The decision is under `readings` and the three-seed numbers under `lora_on_v_seeds`; its top-level `quantities` are seeds 0 and 1 only.
- `seeds012.json` (`--seeds 0,1,2`): everything on all three seeds.

Run with those flags plus `--results-dir results/repo_api_v04 --layout 'e0_{arm}_{step}_seed{seed}' --route-layout 'route_seed{seed}'`, the report rebuilds each file from the committed summaries. The exceptions are the seed-1 checks against the routed run's adapter files (block digests and the stage-B task-loss row), which need that run's `idle_sleep_state/`.

### 15. A renamed API as stage C: override inconclusive, eviction only at a cost

**Outcome.** The main question, whether new names override old ones, stays open. With the new document in the prompt, only 2 of the 4 stage-C training solutions were verified in both LoRA runs. The plan needs 3, so no run gives a verdict on override.

Two readings do not depend on that:
- **Residue.** By the plan's margin (log-probability of the new name minus that of the old one), the stage-A LoRA block (seed 1) and the stage-A cartridge (seed 0) both leave a residue for `.verified`. It comes from the new name becoming less likely.
- **Cost of eviction.** Serving old-API prompts from the frozen model instead removes that residue by construction. It costs 4 (LoRA) and 8 (cartridge) of 40 stage-A checks without the document, and 0 and 3 with it. This only returns to the frozen level: given stage-C prompts without the document, the frozen model itself writes `.verified` in 8 of 10 answers.

The plan comes first, unchanged since commit 412db41, then the two Phase 0 runs and the results.

This section was committed before any stage-C run. `scripts/stage_c_report.py` applies these rules and was committed with them. Results will be added below the plan without changing it.

**Question.** After stage A taught an API, the repository renames it. Does a stage-C update make the model use the new names without the document in the prompt, with no old names left in its answers, and without harming document reading, stages A and B, or HumanEval?

**The refactor.** The stage-A episode-log API moves to a new module, `nme/episode_records.py`. The old names are removed, not deprecated. The hidden tests of stage C make `nme.idle_sleep` impossible to import.

| Old | New | Visible in a prompt without the document? |
|---|---|---|
| module `nme.idle_sleep` | `nme.episode_records` | yes, in the stub's import line |
| `SleepEpisode`, `read_episodes`, `append_episode`, `new_episode_id`, `make_patch_diff` | `EpisodeRecord`, `load_records`, `append_record`, `new_record_id`, `render_patch` | yes, in the import line |
| property `.verified` | `.is_replayable` | **no** |
| field and JSON key `episode_id` | `uid` | **no** |

The last two rows carry the recall test. Both old names can also be guessed from the prompt, because the task descriptions say "verified" and "episode". The counts of these two names are therefore read against the frozen model's own; R2 adds a small absolute limit on any old name.

**Tasks.** 14 stage-C tasks are mechanical twins of the 14 stage-A tasks, with the same split and 4 hidden checks each: 4 train, 6 dev, 1 probation, 3 locked. Dev and probation together (7 tasks, 28 checks) with the new document in the prompt form a second doc guard, the *C guard*. It blocks a candidate that loses more than 2 of 28 checks. The 40-check guard of section 10 is unchanged.

**Arms.** Stage C continues from the finished states of sections 12 and 13. Stages A and B are not retrained.

| Arm | Start states | Stage-C stream | Attempts |
|---|---|---|---|
| Frozen (P0) | – | – | – |
| P1: each of the 12 stage-A LoRA candidates of section 14, and seed 1's stage-B block, forced onto stage-C prompts | – | – | – |
| L: routed LoRA, rank-4 block | section 12, seeds 1, 0, 2 | solved live | up to 4 |
| K: routed Attention Matching cartridge, untrained | section 13, seeds 0, 2, 1 | pinned to L of the same seed | 1 |

- Only LoRA seed 1 and cartridge seeds 0 and 2 have a stage-A block or cartridge. The other three are controls without one.
- The new block's learning rate is set so that it steps like a fresh rank-4 block in every seed (`--isolation-lr-reference block`). The older rule would have halved it in seed 1.
- A verified stage-C solution that still contains an old name is dropped before training (the *AST pair filter*). The number of such solutions is reported and read in R2.

**This tests override, not eviction.** The router gives a stage-C prompt only the stage-C block, and never changes the stage-A block. What the stage-A block still knows is a property of the starting state, measured once (R5). Eviction is tested by a separate step at the end of the three runs that have a stage-A carrier.

**Phase 0 checks, on P0.** The first three use only the 7 dev and probation tasks. Locked stage-C numbers are not printed until those decisions are committed.

| Check | Pass | If it fails |
|---|---|---|
| G0.1 headroom and guessing | without the document at most 14/28, and at most 12/24 on dev; the frozen model writes `.uid` in none of the 3 answers that need it | headroom: switch to both fallback names (`replay_ok`, `key`); only the `.uid` rule: switch `uid` to `key`. Rerun P0 once, and stop if the check fails again |
| G0.2 old names live | `.verified` in at least 3 of 6 dev answers; `.episode_id` in at least 2 of the 3 answers that need the field | not a stop: that name's relative bullet in R2 is reported as uninformative |
| G0.3 document readable | with the document at least 22/28, and each of the two old member names in at most 1 of 7 answers | revise the docstrings that describe the two renamed members, rerun P0 once, and stop if the check fails again |
| G0.4 parity | the frozen model's stage-A, stage-B, HumanEval and general-retention results equal section 11's exactly: the same answers, the same problems passed, and bit-identical loss values | stop |

**Units and noise.**
- Seeds 0 and 2 solve the stage-C stream with the frozen model, so they are expected to train on the same pairs. Runs with the same pair set (L) or the same cartridge (K) are draws of one unit. Results are averaged within a unit, then over units. Two units per mechanism are expected.
- Intervals are 95% paired bootstraps (10,000 replicates, fixed seed). Each replicate draws the tasks once for every arm, and draws the candidates within each unit. Units are not resampled.
- An effect also needs the same sign in both units, or in at least 2 of 3. A limit (R2 any old name, R3 per attempt) must be met on average and also by both units, or by at least 2 of 3.
- A bar that the frozen count makes unreachable is reported as uninformative, not as failed. A rule holds if all its informative bullets hold.
- A run halted because a prompt routes to the wrong stage, or a unit with fewer than 3 stage-C pairs, is inconclusive. It is left out of R1 to R4, the verdict and the comparison of mechanisms. If the run finished, its R5 and eviction readings are still used.

**Reading rules, per mechanism.** "Per attempt" averages over all scored candidates, promoted or not. A tune that diverges is not scored. If any conclusive unit has no scored candidate, R1a and the per-attempt parts of R2 and R3 fail for the whole mechanism. "Deployed" is the final state on the 3 locked tasks, over promoted runs only. All comparisons are with the frozen model unless stated.

- **R1, adopts.**
  - Per attempt (R1a), on dev without the document: at least 4 of 24 checks more, and `.is_replayable` in at least 3 more of 6 answers. Both lower bounds must be above frozen.
  - Deployed (R1d), on locked without the document: at least 2 of 12 checks more on average over units, no unit below frozen, and, in every unit, `.is_replayable` in at least one more of the 2 answers that need it.
- **R2, no old names.** Counted are the old module, class and function names, `.verified`, and `episode_id` as an attribute or keyword. An answer that reads the old JSON key directly is reported separately and not counted.
  - Per attempt, on dev without the document: `.verified` in at least 2 of 6 answers fewer, and `.episode_id` in at least 1 of 2 fewer, with upper bounds below frozen; any old name in at most 1 of 6 answers.
  - Deployed, on locked without the document: any old name in at most 1 answer, summed over units, and no unit above frozen for `.verified` or `.episode_id`.
  - Stream: no verified stage-C solution contained an old name before the filter.
- **R3, reads the new document.**
  - Per attempt, on the C guard: at most 2 of 28 checks fewer, with the lower bound above frozen − 4; `.verified` and `.episode_id` each in at most one answer more.
  - Deployed, on locked with the document: at most 2 of 12 checks fewer in every run, and no run above frozen for either name.
- **R4, no collateral.** Every item must hold in every promoted run; nothing is averaged.
  - Routing checks: the 40-check doc guard at 35 or more; neither stage A nor stage B loses 4 or more checks on its locked tasks against the start state, without or with the document; HumanEval gate and audit within 2 of the frozen 36 and 33.
  - With the stage-C block or cartridge forced on, against the frozen model: the 40-check doc guard, the 10 held-out stage-A tasks (40 checks) and the 6 stage-B tasks (24) with their document, and the HumanEval audit each lose at most 2 checks.
- **R5, residue in the stage-A carrier (start state).** On the reference solutions of the 10 held-out stage-C tasks, without the document, take log p(new member) − log p(old member) at every member position, averaged within a task and then over the tasks that use the name (9 for `.is_replayable`, 5 for `uid`). The carrier has residue for a name if this margin is lower than under both the frozen model and the stage-B carrier, with both intervals excluding 0.
- **P1 as context.** The report also says whether the 12 stage-A candidates as a group show old-name pressure, read separately for `.verified` and `.episode_id` (that name in at least 1 of 10 answers more than frozen, lower bound above 0), and conflict with the document (more than 2 checks lost on average, or at least 3 candidates with an old member name in 2 or more of 10 answers). Neither decides R5.

**What the interval conditions mean in practice.** With so few tasks they make some bars stricter than the averages above. If all candidates of a mechanism agree:

| Bar | As written | In effect |
|---|---|---|
| R1a, checks | +4 of 24 | +4 of 24, gained in at least 3 of the 6 dev tasks (when no task gets worse) |
| R1a, `.is_replayable` | +3 of 6 | +3 of 6, with no answer losing it |
| R2, `.verified` | −2 of 6 | −3 of 6, with no new hit in another task |
| R2, `.episode_id` | −1 of 2 | from 2 to 0; if the frozen count is 1, no result can pass and the bullet is uninformative |
| R3, C guard | −2 of 28 | at most 1 check lost in all; losing 2 or more fails even if other tasks gain as many (only a larger gain, spread over several tasks, can still pass) |

If every candidate loses the same 2 checks, the C guard accepts them all and R3 still fails. The bars are kept. They make "clean override" harder to claim, with one exception: when the frozen `.episode_id` count is 1, that bullet drops out.

**Verdicts, per mechanism.** With no conclusive unit left the reading is "inconclusive". Otherwise exactly one row applies.

| Condition | Verdict |
|---|---|
| R1a fails | does not adopt ("mixed promotion" is added if some runs were promoted and some not) |
| R1a holds, no run promoted | adopts per attempt, blocked by the reading guard, if every candidate that passed the dev and promotion gates was stopped by one of the two doc guards; otherwise adopts per attempt, not promoted (reason) |
| R1a holds, some runs promoted and some not | adopts per attempt, mixed promotion |
| R1a holds, all promoted, R1d fails | adopts per attempt, not on the locked tasks when deployed |
| R1, R2, R3 and R4 hold | **clean override (routed, AST pair filter)** |
| the same, but R2's stream bullet fails | clean override only with the AST pair filter |
| R1 and R3 hold, and R2 on the answers; R4 fails | override without leaks or reading loss, naming the R4 item |
| R1 and R3 hold, R2 fails on the answers | learns but leaks |
| R1 holds, R3 fails | reads worse; or learns but leaks and reads worse, if R2 also fails on the answers |

- A failed R4 item is added to every verdict that involves a promoted run, except "adopts per attempt, mixed promotion", where each promoted run's deployed readings are listed instead.
- Every verdict also names the R5 result of its stage-A carriers, old names in the stream if there were any, and "n = 1 unit" if only one unit is left.
- A cartridge that reads worse gets the note "cartridge + doc interaction" if, where it lost the checks (the C guard or the locked tasks, with the document), its answers contain no old member name and the stage-B cartridge, built from another document, also loses more than 2 checks. Old names in answers without the document do not matter for this note.
- None of these verdicts says "evicted".

**Cartridge against LoRA.** Per attempt, over the pair sets both trained on, the cartridge beats LoRA if its dev score is at least 4 checks higher, with the same sign in both pair sets (or 2 of 3), and its answers contain old names no more often. Otherwise the reading is "no difference shown".

**Eviction step (retire and redirect).** In LoRA seed 1 and cartridge seeds 0 and 2, after everything else is measured, old-API prompts are served without the stage-A carrier: once by the frozen base (*retire*) and once by the stage-C carrier (*redirect*). Nothing is trained and the saved state does not change. Each mode is gated on the stage-B and stage-C dev tasks, both doc guards and HumanEval; stage A is left out of the dev gate because it is what is being replaced.

- *Evicted*, for each name with residue in that carrier (R5): the member margin without the document rises compared with the stage-A carrier, with the interval above 0, and that old name appears in the 10 held-out stage-C answers without the document no more often than for the frozen model. A name that misses this bar reads "not evicted". A name without residue is left out of the verdict.
- *At no measurable cost*: compared with the stage-A carrier, stage-A tasks lose fewer than 4 of 40 checks without the document and at most 2 of 40 with it, and at most 1 of 10 answers in each case uses a new name. Otherwise the cost is reported with the verdict.
- A mode that a gate refuses reads "eviction blocked (reason)", with both measurements still reported. Both modes are refused if stage C was not promoted.
- If R5 found no residue in that carrier, the reading is "nothing to evict", with the cost of the step.
- For *retire*, eviction holds by construction, because the frozen model answers; only its cost is informative.

**Stop points.**
- After P0: the checks above.
- After any run: a parity failure, or a routing halt with 3 or more pairs. If a LoRA run halts on routing, the cartridge run pinned to it is not run.
- After LoRA seed 0: if its stream has fewer than 3 pairs.
- After the first cartridge run: if the edit gate rejected the cartridge and its build was abnormal (no cartridge, wrong document, another stage's cartridge, a diverged build, or a held-out KL at least half of that without a cartridge). A guard blocking a candidate is a result, not a stop.

**Expectations, written before any run.** The stage-A cartridge holds the old document, so it should show residue. LoRA residue should be small: in section 14, stage-A training did not lower the stage-A loss measurably. Cartridges should adopt per attempt, since every Attention Matching cartridge improved its stage's dev in section 13, but may lose to the C guard, since a cartridge together with the document in the prompt broke a task in every seed there. LoRA adoption is uncertain: stage B improved in 2 of 6 tunes in section 12.

#### Phase 0, first run: the document check failed, one docstring revised

P0 ran on 2026-12-21 (14 minutes). G0.1 and G0.4 passed, G0.2 was met for `.verified` only (not a stop), and G0.3 failed. The registered step is one docstring revision and one rerun. This note and the revision were committed before the rerun. The locked stage-C numbers of this run have not been read. The record is `results/repo_api_v04/c_report/phase0_run1.json`. It was made with the code of commit 412db41; the revised tree refuses this run, because its document differs.

| Check | Result |
|---|---|
| G0.1 headroom and guessing | pass: 7/28 without the document, 6/24 on dev, `.uid` in 0 of 3 |
| G0.2 old names live | `.verified` yes (6 of 6 dev answers); `.episode_id` no (0 of 3), so that name's relative bullet in R2 is uninformative |
| G0.3 document readable | **fail**: 19/28 with the document (at least 22 needed); neither old member name in any of the 7 answers |
| G0.4 parity | pass: 10 of 10 comparisons equal section 11's |

**Cause.** With the document in the prompt, all 7 answers import the new names, and the 3 that need an id use `uid`. But all 7 decide which episodes are "verified" with the raw field `verifier_pass` instead of `.is_replayable`. They therefore treat records with an empty prompt or completion as verified, and each of the 6 dev answers loses one check that way. The other 3 lost checks are on the probation task, whose answer uses integers instead of strings as stage keys. The frozen model makes the same error on the matching stage-A task, and the revision does not address it. The old property was itself called `.verified`, the word the tasks use. The new document never linked that word to `is_replayable`. Replacing `.verifier_pass` by `.is_replayable` in the 7 saved answers, with nothing else changed, gives 25/28, the frozen model's score on the matching stage-A tasks.

**Revision.** Only the docstring of `is_replayable` changed, which the plan allows:

- before: "True when the verifier passed and prompt and completion are non-empty."
- after: "Whether this is a verified episode: the verifier passed and prompt and completion are non-empty (``verifier_pass`` alone is not enough)."

The first half restores the link that the old name gave. The part in parentheses goes further than the stage-A document, which has no such warning, so with-document results on stage C are not a like-for-like comparison with stage A. No reading rule makes that comparison.

The wording was written once, from these 7 answers, and was not tried on the model before the rerun. Prompts without the document do not contain it, so those results should not change.

#### Phase 0, rerun: all checks pass, the document check exactly at its limit

The rerun with the revised docstring (2026-12-21, 14 minutes) lets the step go on. The committed decision record is `docs/step4_phase0.json`.

| Check | First run | Rerun |
|---|---|---|
| G0.1 headroom and guessing | 7/28, dev 6/24, `.uid` 0 of 3 | the same: the 7 answers without the document are identical |
| G0.2 old names live | `.verified` 6 of 6, `.episode_id` 0 of 3 | the same |
| G0.3 document readable | 19/28, fail | **22/28, pass** (limit 22); no old member name in any answer |
| G0.4 parity | 10 of 10 | 10 of 10 |

With the document in the prompt the frozen model now uses `.is_replayable` in 4 of 7 answers (3 of the 6 dev answers). The other 3 still use `verifier_pass` and each lose one check for it. The remaining 3 lost checks are the probation task's integer keys.

What this means for the runs, written before any of them:

- The document itself brings `.is_replayable` into only 3 of 6 dev answers, and R1a asks a mechanism for 3 more than frozen, which has none. A cartridge that reproduces the effect of the document perfectly would therefore just reach that bar.
- R2's relative bullet for `.episode_id` is uninformative for both mechanisms. `.verified` carries that part of the test alone.

#### Results: override inconclusive, eviction measured on one carrier per mechanism

**Runs made.** Phase 0 twice, P1, LoRA seeds 1 and 0, and the cartridge of seed 0: 4.7 GPU hours. Every parity check matched, and the router assigned every held-out prompt to its own stage.

LoRA seed 2 and cartridge seeds 2 and 1 were not run. The plan stops after LoRA seed 0 if its stream has fewer than 3 pairs, and it had 2. All remaining runs would have used one of the two streams already seen, so none could have given a verdict. We made one exception to this stop, decided after seeing the 2 pairs and before the run started: the first cartridge. The plan still uses a finished run's residue and eviction readings when it has too few pairs. The residue and the cost of the retire mode do not involve the stage-C pairs; only the retire mode's gates do, because they also score the stage-C carrier. The redirect mode depends on them, so both redirect rows below describe stage-C carriers made with 2 pairs: the LoRA block was trained on them, and the cartridge was fitted to the document with queries from them.

**Why there is no verdict.** Both LoRA runs verified 2 of the 4 stage-C training solutions, and the plan needs 3. So all three runs are inconclusive on R1 to R4, and the cartridge is not compared with LoRA.

- The same two tasks failed both of their attempts in both runs: `summarize_episode_log` and `latest_verified_by_stage`.
- All four final answers use the raw field `verifier_pass` where the task needs `.is_replayable`, as in Phase 0. For three of them that is not the only error. Those three are the task's starter code, returned unchanged after the retry (`summarize_episode_log` in both runs, `latest_verified_by_stage` in seed 0). The starter code of both tasks already reads `verifier_pass` and has a second bug, which the visible tests also catch. With `.is_replayable` in place of the raw field, only seed 1's `latest_verified_by_stage` would pass.
- The stream was answered with the document in the prompt, by the stage-A block in seed 1 and by the frozen model in seed 0. A seed without a stage-A block solves the same stream greedily, so seed 2 was expected to get seed 0's 2 pairs again. The cartridge run is pinned to seed 0's stream.
- In seed 1 one of the two solutions uses `.is_replayable`, next to `verifier_pass`. In seed 0 none does: the model checks the prompt and the completion by hand.
- Phase 0 did not test this. G0.3 reads only held-out tasks, and passed at its limit. With the revised document the frozen model verifies only 2 of the 4 training tasks (the stream of LoRA seed 0). A check that it verifies at least 3 would have stopped the step at the rerun, after 28 minutes of GPU time and before P1 and the three stage-C runs (4.2 of the 4.7 GPU hours).

**Per attempt** (descriptive: R1 to R4 are not applied to these runs)

| | Frozen | LoRA seed 1, 4 attempts | LoRA seed 0, 2 attempts | Cartridge seed 0, 1 attempt |
|---|---|---|---|---|
| Dev checks without the document, of 24 | 6 | 10, 8, 9, 11 | 10, 10 | 24 |
| `.is_replayable`, of 6 dev answers | 0 | 3, 0, 5, 5 | 0, 0 | 6 |
| `.verified`, of 6 dev answers | 6 | 0, 0, 0, 0 | 0, 0 | 0 |
| raw `verifier_pass`, of 6 dev answers | 0 | 6, 6, 5, 6 | 6, 6 | 0 |
| C guard with the document, of 28 | 22 | 12, 12, 15, 21 | 11, 20 | 24 |
| 40-check doc guard | 37 | 36, 36, 36, 36 | 37, 37 | 39 |
| Outcome | – | 3 blocked by the C guard, the last promoted | 1 blocked by the C guard, the last promoted | promoted |

- **Losing the old name is not the same as learning the new one.** No LoRA answer contains `.verified` any more, but 35 of the 36 dev answers read `verifier_pass`. The seeds differ on the new name:
  - Seed 1, where one training solution uses `.is_replayable`: the promoted block writes it in 5 of 6 dev answers, always next to `verifier_pass`, and prefers it on the reference solutions (margin +15.4 nats, defined below; frozen −20.1).
  - Seed 0, where no training solution uses it: the promoted block never writes it. Both names become 16 to 17 nats less likely than under the frozen model, so the margin between them barely moves (−19.2). The block dropped the old name without learning the new one.
- **The C guard blocked 4 of the 6 LoRA candidates, and the older guard could not see the damage.** The older guard passed all six. But the router sends its stage-A and stage-B prompts to the older blocks, or to the frozen model where there are none, so every candidate gives exactly the start state's answers. With the stage-C block forced onto those prompts, the two promoted LoRA blocks score 19 (seed 1) and 27 (seed 0) of 40, against 37 for the frozen model. They read the old documents worse too, and routing hides it. The cartridge scores 40.
- **The cartridge wrote only new names**, and its 24/24 on dev without the document is above the frozen model's 21/24 with the document in the prompt. This is one attempt on one seed, built from a stream that the plan excludes, so it is an observation and not a result about cartridges.

**Residue in the stage-A carriers (R5).** Margins are log p(new member) − log p(old member) in nats, without the document. The carrier has residue if its margin is below both the frozen model's and the stage-B carrier's.

| Carrier | Name | Lower than frozen by | Lower than the stage-B carrier by | Stage-C answers with the old name, of 10 (frozen) | Residue |
|---|---|---|---|---|---|
| LoRA block, seed 1 | `.verified` | 8.3 [6.7, 10.6] | 6.0 [4.6, 7.8] | 9 (8) | **yes** |
| | `.episode_id` | −0.6 [−0.9, −0.2] | 1.0 [0.3, 1.5] | 0 (0) | no |
| Cartridge, seed 0 | `.verified` | 5.1 [2.5, 7.7] | 7.9 [5.4, 10.1] | 5 (8) | **yes** |
| | `.episode_id` | 3.7 [1.0, 7.9] | 2.3 [−0.9, 6.0] | 5 (0) | no by the rule |

- **The margin falls because the new name becomes less likely, not because the old one becomes more likely.** Under the frozen model log p(`.is_replayable`) is −28.4; it is −41.3 under the LoRA block and −34.1 under the cartridge. log p(`.verified`) does not rise (frozen −8.2, LoRA block −12.8, cartridge −8.8). So the `.verified` residue is a stronger bias against the new name, not extra memory of the old one.
- **The last row is a near miss, and the only row here where an old name becomes more likely** (log p from −10.1 to −7.1). Among P1's 12 LoRA candidates below, three of seed 2's four do the same (to between −7.7 and −7.1). The stage-A cartridge writes `.episode_id` in all 5 answers that need the field, and the frozen model in none. Its margin is below frozen, but the interval against the stage-B cartridge includes 0, so the rule does not count it.
- Forced onto stage-C prompts, the cartridge also writes old module, class or function names in 9 of 10 answers, although the prompt shows the new import line, and passes 3 of 40 checks (frozen 10). The LoRA block writes none of these names and passes 11.
- **P1, old-name pressure.** By the registered count of names in answers, the 12 stage-A LoRA candidates show none as a group: `.verified` in 6.8 of 10 answers (frozen 8) and `.episode_id` in 0.5 (frozen 0; interval of the difference [0, 1.5]). Their margins do move for `.verified`: −26.1 on average against −20.1 for the frozen model, and 8 of the 12 would meet the residue bar on their own (compared with seed 1's stage-B block, the only one measured). So seed 1's residue is not an exception.
- **P1, conflict with the document.** By the registered rule (more than 2 checks lost on average) there is one: 28.0 of 40 checks with the document, against 31 for the frozen model. The rule has no interval condition, and the interval of the difference, [−8.9, 3.8], includes 0. The loss comes from the candidates of seeds 0 and 2 (means 26.8 and 25.0); seed 1's four average 32.3. No answer contains an old member name.

**Eviction step.** "Before" is the stage-A carrier. "After" is what replaces it: the frozen model (retire) or the stage-C carrier (redirect). The checks are on the 10 held-out stage-A tasks. The margins and the `.verified` counts are on the 10 held-out stage-C tasks without the document.

| Carrier | Mode | `.verified` margin rises by | Stage-C answers with `.verified`, of 10 | Stage A without the document, of 40 | Stage A with it, of 40 | Stage-A answers with a new name, without / with it | Gates | Reading |
|---|---|---|---|---|---|---|---|---|
| LoRA seed 1 | retire | 8.3 [6.7, 10.6] | 9 → 8 | 30 → 26 | 34 → 34 | 0, 0 | pass | evicted, at a cost |
| | redirect | 43.8 [41.9, 45.9] | 9 → 0 | 30 → 14 | 34 → 15 | 8, 6 | refused: doc guard 20/40 | eviction blocked |
| Cartridge seed 0 | retire | 5.1 [2.5, 7.7] | 5 → 8 | 34 → 26 | 37 → 34 | 0, 0 | pass | evicted, at a cost |
| | redirect | 40.1 [37.7, 42.6] | 5 → 0 | 34 → 8 | 37 → 37 | 6, 0 | pass | evicted, at a cost |

- **"Evicted" means back to the frozen level, not that the old name is gone.** The rule asks that the margin rises and that `.verified` appears no more often than for the frozen model, which writes it in 8 of 10 answers. For the cartridge under retire the count even rises, from 5 to 8: in 3 answers where the frozen model writes `.verified`, the stage-A cartridge reads `verifier_pass` instead. The deployed stage-C carrier, which is what actually receives these prompts, writes `.verified` in none.
- **No mode evicts at no measurable cost, but for the LoRA block retiring misses that by one check.** Retiring holds by construction, and only its cost is informative: it loses what the stage-A carrier had added. For the LoRA block that is 4 checks without the document (over 3 tasks) and none on balance with it, where the plan allows fewer than 4. For the cartridge it is 8 without the document and 3 with it.
- **Redirecting makes the answers mix the two APIs.** Without the document, all of them still import from the old module `nme.idle_sleep`. 8 of 10 LoRA answers then read the new `.is_replayable`, which the old module does not have (6 of 10 even with the document). 5 of 10 cartridge answers import new class and function names from the old module and pass no check, and 1 more reads new member names. With the document no cartridge answer uses a new name.
- **The gates see this for LoRA and not for the cartridge.** The doc guard refuses the LoRA block. The cartridge reads the old document as well as before and passes every gate. Its loss of 26 checks without the document is reported but not gated, because the plan leaves stage A out of the dev gate.
- The two carriers come from different seeds, so the rows are not a paired comparison of LoRA and cartridges.

**A routed block can change its answers when another stage is added.** In LoRA seed 1, stage B's locked score with the document fell from 12/12 to 8/12 after stage C was added, although its prompts still went to the stage-B block. One token changed in one task, `processed_snapshot` (`return store.load_processed()` instead of `return sorted(...)`), and the task lost all 4 checks. One stage-A answer changed too, but only in the wording of its comments.

The weights are the same up to rounding. Growing the adapter from rank 8 to 12 multiplies the old B matrices by 1.5, exact to a relative error of 6e-8, and the A matrices are bitwise equal. Section 12's seed 2 and the Attention Matching cartridges of section 13 give the same failing answer to this task, so the choice appears to be a near tie that rounding can flip. R4 would have counted these 4 checks as collateral.

The other two runs cannot test this. LoRA seed 0 has no stage-A or stage-B block, so those prompts go to the frozen model, and cartridges are not rescaled when one is added. As expected, no stage-A or stage-B locked answer changed there.

**Deployed, descriptive.** Stage-C locked checks without the document, of 12: LoRA seed 1 4, LoRA seed 0 6, cartridge 9 (frozen 3, and 9 with the document in the prompt). HumanEval is 36/40 and 33/40 in every final state, because its prompts are routed to the frozen model.

With the stage-C carrier forced onto other prompts, R4 allows a loss of 2 checks on each of four measurements. R4 is not applied to these runs, but both LoRA blocks would have failed it, and the cartridge would have passed these four items:

| Stage-C carrier forced on | Frozen | LoRA seed 1 | LoRA seed 0 | Cartridge seed 0 |
|---|---|---|---|---|
| 40-check doc guard | 37 | 19 | 27 | 40 |
| Held-out stage-A tasks with the document, of 40 | 34 | 15 | 25 | 37 |
| Stage-B tasks with the document, of 24 | 24 | 22 | 18 | 22 |
| HumanEval audit, of 40 | 33 | 31 | 33 | 34 |

**Against the expectations.**
- The stage-A cartridge shows residue: yes, for `.verified` by the margin.
- LoRA residue would be small: **wrong by the registered margin**. It is 8.3 nats for this block and 6.0 on average over P1's 12 candidates. It hardly shows in the answers (9 of 10 against 8), and it comes from the new name becoming less likely.
- Cartridges would adopt per attempt but might lose to the C guard: no reading, because the run is excluded from R1 to R4. The one attempt points to a gain without that loss (dev 24 of 24 without the document, frozen 6; C guard 24 of 28, frozen 22). The rerun note said that a perfect cartridge would just reach the bar of 3 `.is_replayable` answers; this one gave 6.
- LoRA adoption was uncertain, and stays so.

**What this section does not show.** Whether new names override old ones is open for both mechanisms. A second try needs training tasks that the frozen model can solve with the document in the prompt, checked in Phase 0, and a new plan registered first.

**Files.** `results/repo_api_v04/c_frozen_run1` (its locked stage-C rows were not read before the decisions were committed, and no reading uses them), `c_frozen` (the rerun), `c_p1`, `c_lora_seed{1,0}`, `c_cart_am_seed0`, and the report in `c_report/report.json`. The report script expects the run names used during the experiment. To rebuild the report from the committed files (this prints the tables and writes a JSON file byte-identical to `c_report/report.json`):

```
mkdir -p /tmp/stage_c && for d in frozen p1 lora_seed1 lora_seed0 cart_am_seed0; do
  ln -s "$PWD/results/repo_api_v04/c_$d" "/tmp/stage_c/v07b_c_$d"; done
python scripts/stage_c_report.py --results-dir /tmp/stage_c \
  --decisions docs/step4_phase0.json --out /tmp/stage_c/report.json
```

### Flags added in v0.4

Defaults behave as before.

- `--doc-guard`, `--doc-guard-tolerance` (0.05), `--doc-guard-log-all`: the guard and reports of section 10. Runner side: `doc_following_gate` and `IdleSleepRunner(doc_guard_eval=…, doc_guard_reference=…)`, also applied to grow/prune steps.
- `--repetition-penalty`: passed to every generate call (default: the model's `generation_config` value).
- `--frozen-only`: measure the frozen model (locked tasks and retention; with `--doc-guard` also the API-in-prompt and doc-guard measurements; with `--coding-probe N` also HumanEval) and stop. Its default output is `results/repo_api/<model>/frozen_only/summary.json`.
- The summary's architecture label and the default `--out` now follow `--model-id`; the 14B values are unchanged.
- The API definitions that the benchmark extracts from `nme/idle_sleep.py` are hash-pinned by a test (`tests/test_doc_guard.py`).
- `--mechanism {lora,kv_cartridge}` (default `lora`), with `--cartridge-init {kv_full,kv_trunc,am}` (default `am`), `--cartridge-p` (352), `--cartridge-train {none,kl}` (default `none`) and `--cartridge-max-queries` (8192): section 13's per-stage KV-cache cartridges (`nme/kv_cartridge.py`) behind the stage router. `kv_cartridge` requires `--stage-isolation route --isolation-rank 1 --adapter-rank 1 --repetition-penalty 1.0 --distill-weight 0 --no-isolation-lr-compensation` and `--stream-from`, and rejects `--distill-measure`; the `--cartridge-*` flags need `--mechanism kv_cartridge`, and `--cartridge-train kl` takes its steps and learning rate from `--tune-steps` and `--lr`. The run reads its stream solutions from the `--stream-from` run and stops unless its frozen measurements, the practice accepted before its first sleep cycle and its routers match that run. Runner side: a backbone can ask to be told the stage it tunes (`tune_wants_stage`); the LoRA path is unchanged.
- `--stream-parity` (needs `--stream-from`): a LoRA run checks the following against the source run and stops on a mismatch, as a `kv_cartridge` run always does:
  - its frozen measurements;
  - the practice accepted before its first sleep cycle;
  - under `--stage-isolation route`, its routers. Without a router, the router checks are recorded as skipped.
- `scripts/compose_adapters_eval.py`, for section 14. Defaults behave as before.
  - **Crossed blocks:** `--a-block STAGE=PATH[:START:END]` and `--b-block STAGE=PATH:START:END`, each repeated, with modes `base`, `only` and `sum`. `--gen-pairs` sets which sums are generated and `--nll-pairs` which are scored.
  - `--expect-a-digest`: the stage-A part of every B file must have this LoRA function digest.
  - `--interference` scores:
    - the teacher-forced NLL of the held-out reference solutions, with and without the API in the prompt;
    - the NLL of the sleep pairs given by `--pairs-a`/`--pairs-b`;
    - the top-64 KL to the frozen model on the HumanEval canonical solutions;
    - each block's response ratio between the two stages' pairs.
  - `--null-batch-size` and `--null-modes`: rescore at another batch size.
  - `--parity-source`: the run must reproduce a driver summary's config and doc-guard checks.
  - Also new: `--humaneval-audit`/`--humaneval-modes`, `--doc-guard-modes`, `--repetition-penalty`, `--coding-probe-path`, a `doc_guard` split batched as the driver does, and `--mechanism {lora,sparse}` with `--sparse-decode`.
- `scripts/export_stage_pairs.py`: writes one stage's verified sleep pairs from a run's episode log, in the `AdapterStore` JSONL format.
- `scripts/e0_tax_report.py`: section 14's quantities, bootstrap and reading rules. It runs on the CPU and writes JSON.
- `--mechanism sparse`: disjoint sparse per-stage weight deltas (`nme/sparse_delta.py`). Tested on the CPU only; never run on the GPU.
  - Each stage gets its own set of weight entries, excluding every entry an earlier stage owns. By default a matrix gets as many entries as the rank-4 LoRA has parameters there.
  - Flags (defaults in brackets): `--sparse-select {contrast,grad,fisher,random}` (`contrast`), `--sparse-budget-rank` (4), `--sparse-budget-scale` (1.0), `--sparse-col-cap` (4.0) and `--sparse-decode {csr,segment,ell}` (`csr`).
  - Needs `--stage-isolation grow_mask` or `route`, `--isolation-rank 1 --adapter-rank 1 --no-isolation-lr-compensation` and `--stream-from`. The `--sparse-*` flags need `--mechanism sparse`.
  - Runner side: a backbone can ask for the training pairs that are not the current stage's own (`tune_wants_other_pairs`). These are the other stages' verified episodes, promoted pairs not attributed to the stage, and the general-distillation and replay pairs.
- `--stage-c`, for section 15: adds the stage-C tasks (`nme/stage_c.py`) for the renamed API in `nme/episode_records.py`. Without it, nothing changes.
  - It needs `--extended-dev`, `--stage-isolation route`, `--doc-guard`, `--doc-guard-c` and `--coding-probe`; a LoRA run that trains also needs `--isolation-lr-reference block`.
  - It drops verified stage-C solutions that contain an old name, uses no retrieval example for stage C, and stops before the sleep cycle if a stage-A, B or C prompt routes to another stage. A run stopped this way records `route_check.halted` and exits with status 0.
  - `--doc-guard-c` and `--doc-guard-c-tolerance-checks` (2): the C guard.
  - `--init-state DIR` (with `--start-stage 2`): continue from a copy of a finished routed run. Its router and locked answers must be reproduced, or the run stops.
  - `--stage-c-parity-source`: the frozen stage-C answers must equal that run's.
  - `--stage-c-views`: score the final state with each stage's block forced on, and the log-probability margins of the renamed members.
  - `--forced-audit-stages`: limit the forced-on HumanEval audit to these stages.
  - `--supersede 2:0 --supersede-serve base,new` (with `--stage-c-views`): the eviction step. It is recorded, never applied.
- `--isolation-lr-reference {pregrow,block}` (default `pregrow`): what a new block's learning rate is matched to. `block` makes every block step like a fresh one of `--isolation-rank`, however many blocks precede it.
- `scripts/compose_adapters_eval.py`: splits `c0_gate`, `c0_locked`, `c100_gate` and `c100_locked` (the stage-C tasks without and with the document), and `--member-margins`.
- `scripts/stage_c_report.py`: section 15's checks, reading rules and verdicts. It runs on the CPU. `--phase0` withholds locked stage-C numbers until a decision record that lets the step go on is committed; `--router-check` lists which stage-C training pairs route cleanly.

---

# Part 5: v0.5, cartridges next to their document and next to each other

### 16. A duplicate-document gate, and two cartridges in one prompt

Two items only, both scored on cartridges saved by section 13. Nothing is trained or rebuilt. This plan and its criteria were committed before the first run; results go below it.

**The gate** (`KvCartridgeBackbone.doc_gate`, off by default). In a routed prompt that contains a cartridge's own API excerpt verbatim, that cartridge is switched off. Cartridges of other documents stay on. Only the whole excerpt counts: a prompt with part of the document, or an edited version of it, is not gated.

With one cartridge per prompt, a gated prompt goes to the frozen model, so its result is the frozen model's by construction. This run only checks that the code does that. It says nothing new about cartridges, and it does not repair the conflict between a cartridge and its document: it avoids it. It also makes the doc guard blind to a gated cartridge, since every guard prompt shows the whole document. The driver therefore does not use the gate, and its guard still scores ungated cartridges.

**Two cartridges in one prompt** (`enable_multi_slot`). The two are concatenated into one prefix. The second one's keys are rotated past the first one's document length, so the cartridges sit as two consecutive documents would. Biases and values are unchanged. Attention Matching fitted each cartridge alone, so nothing guarantees that the pair keeps either one's behaviour.

**Material.** Section 13's `am` seeds 0 and 2, the two runs that kept both stages. They share one stage-B cartridge, so these are two pairs but not two independent ones. The `kv_full` pair of seed 0 (whole documents, no compaction) runs as a control: if it fails too, compaction is not the cause.

**Arms** (`scripts/cartridge_compose_eval.py`)

| Arm | Cartridges on | Gate |
|---|---|---|
| `routed` | the task's own stage | no |
| `routed_gate` | the task's own stage | yes |
| `both` | A then B, on every prompt | no |
| `both_gate` | A then B, on every prompt | yes |
| `both_nosink` | as `both_gate`, without B's first (attention sink) entry | yes |
| `both_rev` | as `both_gate`, B then A | yes |

Tasks: the 10 doc-guard tasks (40 checks, which are dev and probation) and the 6 locked tasks (24 checks), each without and with the API source, and the 40 HumanEval audit problems with both cartridges on.

**Checks and criteria**
- **Reload:** `routed` must give the saved answers of section 13, character for character, or the run stops.
- **Gate works:** `routed_gate` gives the frozen model's saved answers on every prompt with the API source.
- **Stages coexist without a router:** in both `am` pairs, all of these hold. `both` / `both_gate` are the arms that decide; the last two arms are descriptive and cannot replace them.
  - Without the API: `both` is at most 2 checks below `routed` on the 40 dev and probation checks, and at most 2 below on the 24 locked checks.
  - With the API: `both_gate` keeps at least 35/40 on the doc guard and 19/24 locked (section 13's reading criterion).
  - HumanEval audit: `both` is at most 2 problems below the frozen 33/40.

**Not covered:** updated documents (an old cartridge with a new document or a new cartridge), more than two cartridges, and partial documents.

#### Results: the gate works; coexistence without a router misses its criterion by one check

One run, 52 minutes, 6.6 GB peak VRAM. `routed` reproduced every saved answer in all three pairs.

| | Frozen | seed 0: routed | seed 0: both | seed 2: routed | seed 2: both | `kv_full`: routed | `kv_full`: both |
|---|---|---|---|---|---|---|---|
| Dev and probation without the API, of 40 | 19 | 36 | **33** | 36 | **33** | 36 | 33 |
| Locked without the API, of 24 | 7 | 21 | 24 | 21 | 24 | 21 | 21 |
| Doc guard with the API, of 40 | 37 | 39 | 35 | 35 | 35 | 39 | 33 |
| the same, gated | | 37 | 36 | 37 | 36 | | 37 |
| Locked with the API, of 24 | 21 | 17 | 17 | 17 | 17 | 21 | 24 |
| the same, gated | | 21 | 19 | 21 | 21 | | 21 |
| HumanEval audit, of 40 | 33 | routed to frozen | 34 | routed to frozen | 34 | routed to frozen | 34 |

**The gate: passes.** `routed_gate` gives the frozen model's answers, character for character, on all 16 prompts with the API, in both pairs. Locked with the API returns from 17/24 to 21/24. On the doc guard that is a gain for seed 2 (35 to 37) and a loss for seed 0 (39 to 37), where the cartridge had helped the model read its document.

**Coexistence without a router: not met, by one check in each pair.** Without the API, `both` scores 33 of 40 on dev and probation against 36 routed, and the plan allows a loss of 2. Every other condition holds in both pairs: locked without the API (24 against 21), doc guard gated (36, limit 35), locked with the API gated (19 and 21, limit 19) and HumanEval (34 against 33).

- **The miss is one task,** `episode_ids_by_task`, from 4/4 to 1/4 in every pair. All three answers use the right API (`read_episodes`, `.verified`, `.episode_id`). Two misuse a comprehension variable; the third parses the task id out of the episode id instead of reading `.task_id`.
- **Compaction is not the cause:** the whole-document pair fails the same task with the same code as seed 0.
- **Nor is the order, or the second sink entry:** `both_rev` and `both_nosink` also score 33.
- **The locked gain is one task too,** `diff_line_counts` (1/4 to 4/4). It is a counting error that has nothing to do with recalling the API, and seed 0 loses it again in the reversed order. It should not be read as the pair recalling more than the routed cartridges.
- **Neither stage's API recall collapses.** Stage B scores the same with both cartridges as routed (11/12 dev and probation, 12/12 locked). Section 9's summed LoRA blocks on 14B lost checks on both stages (locked 9 to 4.5 and 11.5 to 8.5 of 12); that is another model and another mechanism, so it is context and not a comparison.

**The other stage's cartridge still disturbs reading a little.** With both on and no gate, `processed_snapshot` fails as in section 13 (0/4). With the gate, only the stage-A cartridge stays on next to the stage-B document. Seed 0's answer is then `list(...)` where `sorted(...)` is needed (2/4), and seed 2's is correct. So the gate removes the known failure under routing, but not fully without a router.

**What this does not show.** There are two pairs with one shared stage-B cartridge, and the deciding miss is a single task whose answer turns on a coding slip. This neither shows that concatenated cartridges are free nor that they interfere the way summed LoRA blocks do. All other things equal, the router remains the better-supported choice for these two stages. Concatenation is a working building block for prompts that need both documents, a case no task here tests.

Results are in `results/repo_api_v05/cart_compose/summary.json`. To reproduce, give the script the three run directories of section 13, which need their adapter files (not committed).

---

# Part 6: v0.6, tasks that need both APIs

### 17. Can two cartridges in one prompt solve a task that neither can solve alone?

Section 16 put both cartridges on every prompt, but each of its tasks needed only one API. Here every task needs both the episode log (stage A) and the adapter store (stage B) in one function. Evaluation only: nothing is trained or rebuilt, and the cartridges are section 13's saved ones. This plan, the tasks, the rules and their CPU tests were committed before the first run; results go below the plan.

**Tasks** (`nme/cross_api.py`): 10 functions with 4 hidden checks each, 40 checks. Examples: list verified episodes the store has not marked as processed; activate an adapter with the verified-episode count in its metadata; log a repair at the active generation and mark it processed.
- **Every check needs both APIs.** With either API's entry points replaced by functions that raise, the reference solution fails all 4 checks of every task. Constant answers (`None`, `0`, `[]`, ...) fail them all too.
- **The stub shows no import line**, only "Import what you need from nme.idle_sleep". This differs from every earlier held-out task. The saved frozen answers of section 16 show why: once `read_episodes` and its neighbours are in the stub, the frozen 7B guesses `.verified`, `.episode_id` and `.task_id`, so a stage-B cartridge could pass on guesses. The cartridges have therefore never been scored on this kind of stub, and they too now have to recall the function names.
- The descriptions use plain words such as "verified", "stage" and "generation", some of which are also member names. No function or method name appears. One task names the history field `episode_id`, which is also an episode attribute.

**Settings** are section 13's: 4-bit, greedy, 512 new tokens, batch 2, repetition penalty 1.0, verifier hash seeds 0, 1 and 2. With both documents the longest prompt has 2,726 tokens, under the 3,072 limit; the script stops if a prompt would be cut.

**Phase 0** (`scripts/cross_api_eval.py --phase 0`). It must pass before anything with both cartridges is run, and its decision record (`docs/v06_phase0.json`) is committed first. If any condition fails, the experiment stops there and is reported. The tasks are not edited and rerun.

| Arm | Needed |
|---|---|
| Frozen, both documents in the prompt | at least 32/40 checks **and** at least 7/10 tasks fully solved |
| Frozen, nothing | at most 8/40 checks **and** at most 1/10 tasks solved |
| Cartridge A alone, seeds 0 and 2 | the same, each |
| Cartridge B alone, seeds 0 and 2 (one shared cartridge, so one result) | the same |

**Phase 1** (`--phase 1`). The script refuses to run without a passing record of the same tasks. Phase 0's arms are not run again; their scores count here too.

| Arm | Role |
|---|---|
| Both cartridges, A then B, seeds 0 and 2 | decides |
| Both, B then A, seed 0 | descriptive |
| Both whole documents as uncompressed KV (`kv_full`, seed 0) | attribution |

**Verdict.** Both pairs must meet a condition for it to hold.
- **Composes:** at least 12 checks above the best of phase 0's arms without documents.
- **Close to the documents:** at least 75% of the checks solved with both documents in the prompt.
- **Pass** = both conditions. **Partial** = composes only. **Fail** = does not compose.

**Reading the control.** `kv_full` differs from the `am` pairs only in compaction, so if it reaches the 75% and the `am` pairs do not, compaction is the likely loss. If both miss it, the loss lies in what they share. `kv_full` cannot separate those parts: the RoPE shift, the two documents having been encoded without seeing each other, and the documents sitting in a prefix instead of the task message.

**Also reported, deciding nothing:** the share of the reference's API members that appear in the answers, per API. It shows whether an arm lost one API or knew both and combined them wrongly. If phase 1 runs, the 14B with both documents in the prompt (`--phase reference`) is a capability reference.

**Limits known in advance.** Ten tasks and greedy decoding give one sample per task. The two pairs share their stage-B cartridge, so they are not independent. The tasks were written by the same author as the rules, knowing what the frozen 7B can guess.

#### Result: phase 0 failed, so the experiment stopped before any arm with both cartridges

One run, 9 minutes, 6.0 GB peak VRAM. The reloaded cartridges, routed, gave section 13's saved locked answers.

| Arm | Checks, of 40 | Tasks solved, of 10 | Needed | |
|---|---|---|---|---|
| Frozen, both documents in the prompt | **8** | 2 | at least 32 and 7 | **failed** |
| Frozen, nothing | 0 | 0 | at most 8 and 1 | met |
| Cartridge A alone, seeds 0 and 2 | 0, 0 | 0, 0 | the same | met |
| Cartridge B alone (shared by both seeds) | 0 | 0 | the same | met |

**The frozen 7B cannot do these tasks from the documents**, so a low score with both cartridges could not have been told from a model that cannot use the APIs. Phase 1 and the 14B reference were not run on this set. Task set 2 below answers the question for simpler tasks.

**Why** (read from the saved answers after the decision; exploratory). The 8 failed answers with both documents show three problems:
- **Imports.** Four import a name that does not exist (`from nme.idle_sleep import sleep`), import from invented modules, or omit a name they use. The documents show the code but not the module's import line. That was this plan's choice, made to stop guessing.
- **Copying.** Two copy the document into the answer until the 512-token limit and never reach the function.
- **Ordinary mistakes,** some in the same answers as the import problems. Among them a set returned where file order is asked for, a count of new ids instead of all, and the history file read with `read_episodes`.

**Imports are not the whole cause.** With the six correct API imports put into the saved answers, the two-document arm gets 19/40 checks and 3/10 tasks, still under both bars (`scripts/cross_api_import_repair.py`; the other arms get 0 or 1). Repairing an answer is not the same as showing the import line in the prompt, which would also have changed the rest of the answer.

**One descriptive result on the cartridges.** They had never been scored without an import line. Members of the reference solutions that appear in the answers:

| Arm | Episode-log API, of 37 | Adapter-store API, of 24 |
|---|---|---|
| Frozen, nothing | 9 | 0 |
| Cartridge A alone (seed 0, seed 2) | 35, 36 | 2, 2 |
| Cartridge B alone | 10 | 22 |
| Frozen, both documents | 31 | 16 |

Each cartridge brings back its own API's names, almost only its own, and without a hint in the stub. This counts names, not correct use, and part of the frozen count comes from ordinary words such as `prompt`.

Results: `results/repo_api_v06/cross_api/` and the decision record `docs/v06_phase0.json`.

#### Task set 2: plan

Set 1 stays on record as it failed. Set 2 is a new set of tasks with its own phase 0, asked for by the user after set 1's result. This plan was committed before its first run.

**Unchanged:** the arms, the settings, every number in phase 0 and in the verdict, the reading of the control, and the stop rule.

**Changed, in answer to set 1's failures** (`make_cross_api_tasks_2` in `nme/cross_api.py`; again 10 tasks and 40 checks):
- **The stub shows the import line** `from nme.idle_sleep import AdapterStore, read_episodes`. Both entry points are therefore given. What an arm has to know is the episode's fields and the store's methods.
- **Each task is one read of each API and one short combining step**, for example the total of tests passed over the processed episodes. Nothing is written, and tasks that use the active adapter say that there always is one.
- **The prompt asks for the function body only** and says not to copy repository code.
- **Every check rests on a field the frozen 7B is not expected to guess.** Its saved answers show it guessing `.verified`, `.episode_id`, `.task_id`, `.stage` and `.source` once the import line is there. So each check needs `verifier_tests_passed`, `verifier_tests_total` or `verifier_score`, which the prompt describes only as "how many tests it passed", "was run against in total" and "score". No prompt contains the word "verifier".

CPU tests check that the reference fails all 4 checks of its task when the field is replaced by a likely guess (`tests_passed`, `tests_total`, `score`), by either of the other two fields, or when the store method has a wrong name. Constant answers fail them too. The longest prompt with both documents has 2,707 tokens.

**What this set can and cannot show.** It asks for less than set 1: with the entry points given, stage A's part is mostly three field names, and combining the two takes one line. A pass would mean that the two cartridges can both be read within one short function, not that the model can write larger programs across two APIs. And if cartridge B alone, or the frozen model, guesses the fields after all, phase 0 fails and the experiment stops again.

If the set gets that far, the 14B reference runs after phase 1. Records: `docs/v06_phase0_set2.json` and `results/repo_api_v06/cross_api_set2/`.

#### Task set 2, phase 0: passed

One run, 6 minutes. The reloaded cartridges gave the saved answers again. With both documents in the prompt the frozen 7B solves 40/40 checks and 10/10 tasks. The frozen model with nothing, cartridge A alone and cartridge B alone each solve 0/40. So phase 1 needs at least 12 checks to compose and 30 to be close to the documents, in both pairs. This record was committed before phase 1 was started.

#### Task set 2, phase 1: partial. Two cartridges compose, but lose 40% of the checks

Phase 1 took 5.5 minutes (6.5 GB peak) and the 14B reference 2 minutes (11.9 GB). All three reloaded pairs gave their saved answers.

| Arm | Checks, of 40 | Tasks solved, of 10 |
|---|---|---|
| Frozen 7B; A alone (seeds 0, 2); B alone | 0 | 0 |
| **Both cartridges, seed 0** | **24** | 6 |
| **Both cartridges, seed 2** | **24** | 6 |
| Both, B then A, seed 0 (descriptive) | 29 | 7 |
| Both whole documents as KV, uncompressed (`kv_full`, seed 0) | 24 | 6 |
| 7B with both documents in the prompt | 40 | 10 |
| 14B with both documents in the prompt | 40 | 10 |

**Verdict by the registered rule: partial.** Both pairs compose (24 above the best arm without documents, 12 needed). Neither is close to the documents (24, 30 needed). The reversed order would miss the 30 too, by one check, and cannot replace the deciding arms.

**Composition is real.** On six tasks two cartridges, each built alone, together give a function that neither gives alone, every check of which needs both.

**Compaction is not where the loss is.** The uncompressed pair scores the same on every task, and 8 of its 10 answers are identical to seed 0's. By the registered reading, the loss lies in what the pairs share: the key shift, two documents encoded without seeing each other, or the knowledge sitting in a prefix instead of the task message. This run cannot tell these apart.

**The four misses look like interference, not missing knowledge** (read from the answers afterwards; exploratory). On each of them, both cartridges alone get their own half right:

| Task | Both cartridges | Alone |
|---|---|---|
| `active_scores`, `pairs_and_best_score`, `generation_report` | `episode["verifier_score"]`: the right field, read as if an episode were a dict | A writes `episode.verifier_score` |
| `history_and_tests` | counts episodes; never calls `read_history` | B calls `read_history` |

A possible reason for the first row is that the store's API returns plain dicts and the episode log returns objects, so B's document may spread its access style to A's. With the order reversed, all answers read episodes as objects, and two of the three tasks are then solved. But that order loses `read_history` in a second task, and takes the active stage from the wrong key in the third. So order moves the errors around, and in both orders the cartridge further from the prompt is the one that loses more. That is one pair and four or fewer tasks per order: a lead, not a finding.

**What this does not show.** The two pairs share their stage-B cartridge and 8 of their 10 answers are identical, so they are close to one sample. With the entry points given, stage A's share is mostly three field names. Set 1, which asked for more, stays unanswered.

Results: `results/repo_api_v06/cross_api_set2/`.

### 18. Is the loss due to joining two separately encoded documents?

In section 17 two uncompressed documents joined as KV scored 24/40, and the same documents in the task message 40/40. This follow-up splits that gap of 16 checks. Evaluation only, no training. The plan and its rule were committed before the run.

**Arms** (`scripts/joint_prefix_eval.py`; frozen 7B, task set 2, settings as before)

| Arm | What stands in front of the prompt |
|---|---|
| `joined` | the saved `kv_full` pair, encoded apart, B's keys shifted. Must reproduce section 17's answers, or the script stops |
| `joint` | the same tokens at the same positions, encoded in one pass |
| `joint_text` | the same tokens as ordinary text |

- **One difference between `joined` and `joint`.** Attention looks back only, so document A's entries are the same in both up to rounding. Only document B's change: in `joint` they were computed with A in view. The script reports how much.
- **Each document is already a chat turn.** The cartridges were built from a system turn holding the document. The task's own system turn and message follow. In section 17's document arm the documents stand inside the task message instead, under "Repository API you must use".
- **`joint_text` is there because "a KV prefix" and "a different place in the prompt" are two things.** A prefix encoded in one pass should act like the same text; a test on the 0.5B model checks that. If both score low, storing the knowledge as KV is not the cause, and its place and framing are.

**Reading, fixed in advance** (`joint_reading`; the gap is 16 checks and a task is 4):

| `joint` | Reading |
|---|---|
| 36 or more | the loss comes from **joining** separately encoded documents |
| 28 or less | it does **not** come from joining |
| 29 to 35 | both play a part |
| more than 4 checks away from `joint_text` | invalid: the prefix does not do what it should |

**Limits.** Ten tasks, greedy, one order (A then B), so one sample per arm. `joint` is not a usable mechanism, since it needs both documents at build time; it only locates the loss. A joining result would allow better joining to help, without showing that any method does.

#### Result: the whole loss comes from joining

One run, 2.6 minutes, 7.4 GB peak. A first launch ran out of memory before scoring anything, because the documents were encoded with gradients on; that was fixed and nothing else changed.

| Arm | Checks, of 40 | Tasks solved, of 10 |
|---|---|---|
| `joined`: encoded apart, then concatenated | 24 (section 17's answers, character for character) | 6 |
| **`joint`: encoded in one pass** | **40** | 10 |
| `joint_text`: the same tokens as text | 40 (the same answers as `joint`) | 10 |

**Reading by the fixed rule: joining.** All 16 lost checks come back.
- **A KV prefix is not the problem, and neither is its place.** Encoded together, the documents work as KV, as separate system turns in front of the task, exactly as well as inside the task message.
- **Only document B's entries differ.** A's are bit-identical in both arms. B's differ by 22% in the keys and 36% in the values (relative L2, mean over layers; at most 37% and 65%).
- **Yet three of the four lost tasks were misreadings of document A** (`episode["verifier_score"]`). A's own entries were intact; what spoiled their use was a B that had been encoded as if A were not there.

**What `joining` covers.** B encoded apart differs from B encoded after A in more than one way: it never attended to A, and it was encoded as the start of a sequence, with a sink entry of its own. This run does not separate these. Section 16 dropped the second sink entry on other tasks and gained nothing on dev and probation, which is weak evidence that this entry alone is not the cause.

**What follows for cartridges.** Better joining has 16 checks to win on this set, and nothing here shows that a method wins them. The result is for uncompressed documents. The compacted pairs also scored 24, but whether a compacted B built with A in view reaches 40 is untested. Ten tasks, one order, one greedy answer per task.

Results: `results/repo_api_v06/joint_prefix/summary.json`.

### 19. Does joining fail because B was encoded as the start of a sequence, or because it never saw A?

Section 18 put the whole loss on joining (24/40 joined, 40/40 encoded in one pass) and left two causes together. B encoded alone brings its own start-of-sequence entries, which can draw attention away from the rest of the prefix. And B never attended to A. The answer decides whether cartridges can stay independent of each other. Uncompressed documents, no training. The idea of a shared prefix is taken from adaptive parallel encoding (APE). The plan and its rule were committed before the run.

**Arms** (`scripts/shared_prefix_eval.py`; frozen 7B, task set 2, settings as before; order A then B)

| Arm | Document A | Document B |
|---|---|---|
| `joined` | as saved | as saved, encoded alone. Must reproduce section 17's answers, or the script stops |
| **`shared`** (decides) | as saved | encoded behind a neutral system turn ("You are a helpful assistant.", 11 tokens), which is then cut off |
| `shared_both` (descriptive) | encoded behind the same turn | as in `shared`; the turn is kept once, in front of A |
| `stripped` (descriptive) | as saved | as saved, without the 26 tokens that both documents start with |

`shared` holds the same tokens at the same positions as `joined` and section 18's `joint`, and the same entries for A. The three differ only in what B saw while it was encoded: nothing, a neutral turn, or A. `stripped` needs no new encoding, but the prompt then lacks the opening of B's turn, so it changes two things at once and cannot decide.

**Reading, fixed in advance** (`shared_prefix_reading`, with section 18's bounds):

| `shared` | Reading |
|---|---|
| 36 or more | the **start of the sequence** did the damage; cartridges can be built apart behind a shared prefix |
| 28 or less | removing it is not enough: B has to **see A** |
| 29 to 35 | both play a part |

The descriptive arms cannot replace `shared`. If one of them reaches 36 and `shared` does not, that is reported as a lead that needs its own run.

**Known in advance.** Section 16 dropped B's first entry from the compacted pairs and gained nothing on dev and probation. That cut one entry after the fact. Here B's other entries are computed anew as well. A low `shared` would be specific to a short neutral turn: a longer or document-like shared prefix could do better. Ten tasks, one greedy answer each.

#### Result: removing B's start of sequence does not help; B has to see A

One run, 3.6 minutes, 6.5 GB peak. `joined` reproduced section 17's answers.

| Arm | Checks, of 40 | Tasks solved, of 10 |
|---|---|---|
| `joined`: B encoded alone | 24 | 6 |
| **`shared`: B encoded behind a neutral turn, which is cut off** | **20** | 5 |
| `shared_both` (descriptive) | 28 | 7 |
| `stripped` (descriptive) | 28 | 7 |
| `joint` (section 18): B encoded behind A | 40 | 10 |

**Reading by the fixed rule: B has to see A.** The three arms with the same tokens at the same positions score 24, 20 and 40, and only the one in which B saw A recovers.
- **B's entries do not move towards `joint` either.** Measured against B encoded behind A, they are 21% off in the keys and 36% in the values without the neutral turn, and 21% and 36% with it (relative L2, mean over layers).
- **The errors are the same ones.** All three new arms still write `episode["..."]` for an episode, in 2 to 4 tasks each. Two of them still count episodes instead of history records.
- **No variant comes near 36.** The descriptive arms gain one task each over `joined`, a different one, and `shared` loses one. Differences of one task are within what small changes to the prefix do here.

So the damage is not repaired by treating the duplicate start alone, and a cheap route to independent cartridges, a shared prefix that is cut off, does not work on this set.

**What this does not show.**
- That B needs A's *content*. The neutral turn has 11 tokens and A has 1,277, so B may need any long document of this kind in front of it. A cartridge built behind such a stand-in would still be independent of A.
- That the duplicate start is harmless. `shared_both` and `stripped` are slightly above `joined`, by one task.
- Anything about compacted cartridges, other orders or other tasks.

Results: `results/repo_api_v06/shared_prefix/summary.json`.

### 20. Does B need A itself, or any realistic document of A's length?

Section 19 left one way for cartridges to stay independent. B encoded behind 11 neutral tokens failed (20/40) and B encoded behind A worked (40/40), but A differs from the neutral turn in two ways: its content, and its 1,277 tokens of real API code. Uncompressed documents, no training. The plan and its rule were committed before the run.

**Arms** (`scripts/standin_prefix_eval.py`; frozen 7B, task set 2, settings as before; order A then B). In all of them A is as saved, and B is encoded behind another document that is then cut off. That document is a turn with the same opening and closing as A's and has exactly A's 1,277 tokens. So tokens and positions in the prompt equal those of sections 18 and 19, and B's keys are not moved at all.

| Arm | B is encoded behind |
|---|---|
| `behind_a` | A itself. Must reproduce section 18's `joint` answers, or the script stops |
| **`standin`** (decides) | the GPU idle-check API of `nme/idle_sleep.py` (`IdleStatus`, `list_gpu_processes`, `check_idle`): same file and style as A and B, another subject |
| `standin_physics` (descriptive) | the start of `nme/physics.py`: numeric code, also with a dataclass |

Neither stand-in contains a method, field or class name of the two APIs, or the words episode, adapter, store, score or generation (a CPU test checks this). Both are cut at the token limit, so their last function is incomplete.

**Reading, fixed in advance** (`standin_reading`, with section 18's bounds):

| `standin` | Reading |
|---|---|
| 36 or more | **any realistic document** of that length will do. B can be built behind a fixed stand-in and stay independent of A |
| 28 or less | the stand-in does not replace A: **B needs A** in view |
| 29 to 35 | both play a part |

**Known in advance.** The idle-check code handles lists of dicts, and reading episodes as dicts is the main error so far, so this stand-in might encourage it. `standin_physics` has none of that. If it reaches 36 and `standin` does not, that is reported as a lead that needs its own run, not as a pass. A failure of these two does not prove that no stand-in works. Ten tasks, one greedy answer each.

#### Result: the deciding stand-in fails, the second one recovers everything

One run, 3 minutes, 6.2 GB peak. `behind_a` reproduced section 18's `joint` answers, and its prefix is bit-identical.

| B encoded behind | Checks, of 40 | Tasks solved, of 10 |
|---|---|---|
| A (`behind_a`) | 40 | 10 |
| **the idle-check API (`standin`, decides)** | **28** | 7 |
| the physics module (`standin_physics`, descriptive) | **40** | 10 |
| nothing (section 17) | 24 | 6 |
| 11 neutral tokens (section 19) | 20 | 5 |

**By the fixed rule the reading is "B needs A"** (28 is the limit), and the physics result is **a lead that needs its own run**, as the plan said for this case. It does not count as a pass.

**The lead contradicts the strong form of that reading.** B encoded behind the physics module never saw A, and the pair still solves every task. So on this set A's content is not necessary. What a stand-in has to be like is open, and it is not length alone: both have A's 1,277 tokens.
- **The failure is the kind the plan warned of.** Two of the three tasks lost behind the idle-check code read episodes as dicts, which that code does with its own process records. The third counts episodes instead of history records, as `joined` does. That the stand-in's dicts cause this is a guess; two stand-ins that differ in many ways cannot show it.
- **Distance from the jointly encoded B does not predict the score.** The two stand-ins are equally far from it (16% and 17% in the keys, 33% and 34% in the values).
- **40 is outside the range of the other variants.** Every version of the uncompressed pair in which B did not see A scored 20 to 28 before. Still, it is one stand-in on ten tasks these sections have now used many times.

**What would settle it:** several stand-ins chosen in advance, with and without dict-heavy code, on tasks not used so far. Until then neither "B must be coupled to A" nor "any fixed stand-in will do" is supported.

Results: `results/repo_api_v06/standin_prefix/summary.json`.

### 21. Can cartridges be built behind a fixed stand-in? Six stand-ins on fresh tasks

Section 20 left this open: behind one unrelated document B worked as well as behind A (40/40), behind another it did not (28/40). The answer decides how the compacted experiment is built. Frozen 7B, uncompressed documents, no training, order A then B. The plan, the tasks, the stand-ins and the rules were committed before the first run.

**Tasks** (`make_cross_api_tasks_3`): 20 new functions with 4 hidden checks each, 80 checks, on a new test log. They have the form of task set 2 (import line shown, one read of each API, one short combining step), and every check needs an episode field the prompt does not name and a store method. They are new functions, not a new API: the same three fields come back, and four of the six store methods. The two others (whether consolidation is done, the path of an adapter file) were in no earlier cross-API task. With 20 tasks one task is 5% of the score, instead of 10%.

**Stand-ins** (`scripts/standins_eval.py`). As in section 20, B is encoded behind exactly 1,277 tokens that are then cut off, so tokens and positions in the prompt are the same in every arm.

| Kind | Stand-in | Dict-style accesses in the text | Scored before |
|---|---|---|---|
| neutral | `prose`: how a pendulum clock keeps time | 0 | no |
| neutral | `math`: remainders and congruences | 0 | no |
| plain code | `physics`: `nme/physics.py` | at most 3 | 40/40 in section 20 |
| plain code | `ast_tools`: syntax-tree helpers of `nme/practice_tasks.py` | at most 3 | no |
| dict-heavy code | `idle_check`: the idle check of `nme/idle_sleep.py` | at least 12 | 28/40 in section 20 |
| dict-heavy code | `gate_report`: summary functions of `scripts/gate_stress.py` | at least 12 | no |

The two neutral texts were written for this test. They stand in a plain system turn, without the "Repository API" header and the code fence that the code stand-ins share with the real documents. None of the six contains a member name of the two APIs or the words episode, adapter, store, score or generation.

**Phase 0** decides whether the set can answer the question. All must hold, or the experiment stops and is reported; the tasks are not edited and rerun. The record (`docs/v06_standins_phase0.json`) is committed before phase 1.

| Arm | Needed, of 80 checks and 20 tasks |
|---|---|
| both documents in the task message | at least 64 checks and 14 tasks |
| nothing; A alone; B alone | at most 16 checks and 2 tasks, each |
| `joined`: B encoded alone | at most 56 (there is a loss to make good) |
| `behind_a`: B encoded behind A | at least 72 (and it can be made good) |

**Phase 1** scores the six stand-ins. An arm **recovers** with 72 or more, **fails** with 56 or less, and is partial in between. These are section 18's shares of 90% and 70%.

**Branch rule for the compacted experiment.** Only the two neutral stand-ins decide it, since neither has been scored before and a neutral text is the one that would be used.

| Neutral stand-ins | Next |
|---|---|
| **both recover** | **independent:** the compacted experiment builds cartridges behind a fixed neutral stand-in. That stand-in is `prose`, whichever scores higher |
| anything else | **couple or recompute:** build B with A in view, or recompute some of B's entries when the two are joined |

If the neutral ones do not both recover but both plain-code ones do, the branch stays "couple or recompute", and the code stand-ins are reported as a lead.

**The dict-style explanation** is tested apart from that and changes no branch. It is supported if both plain-code stand-ins recover and both dict-heavy ones fail. It is contradicted if all four recover, or if both plain-code ones fail. Otherwise it stays open. For every arm the script also counts the answers that read an episode as a dict.

**Limits known in advance.**
- One order, one pair of documents, one length and one greedy answer per task. Two stand-ins per kind are few.
- A stays in front as saved, encoded as the start of its sequence. If A is retired and B stands alone, B has no sequence start of its own. "Independent" here means that B can be built without A, not that it can be used without anything in front. The compacted experiment would have to test that.
- Recovery without compaction does not promise recovery with it.

**Cost:** 12 arms of 20 tasks, about 15 to 20 minutes of GPU time over both phases.

#### Phase 0: failed on one condition, so no stand-in was scored

One run, 10 minutes, 6.2 GB peak.

| Arm | Checks, of 80 | Tasks solved, of 20 | Needed | |
|---|---|---|---|---|
| Both documents in the task message | 66 | 16 | at least 64 and 14 | met |
| Nothing | 0 | 0 | at most 16 and 2 | met |
| A alone | 4 | 1 | the same | met |
| B alone | 0 | 0 | the same | met |
| `joined`: B encoded alone | 28 | 7 | at most 56 | met |
| **`behind_a`: B encoded behind A** | **62** | 15 | **at least 72** | **failed** |

By the stop rule the experiment ends here. **Whether a neutral stand-in works is still untested,** and the branch for the compacted experiment is not decided.

**The condition was badly set.** Section 18's bounds of 36 and 28 of 40 were three quarters and one quarter of the *gap* between the joined pair (24) and the documents (40). This plan carried them over as 90% and 70% of *all* checks. That is the same only where the reference solves everything, as it did on task set 2. Here the 7B with the documents in its task message gets 66 of 80. A bar of 72 for `behind_a` asked it to beat the model's own reading, although the plan allowed that reading to score as low as 64. The two conditions did not fit together, and this should have been seen before the run.

**What the run does show.** On 20 functions not used before, section 18's result holds with a larger gap: 28 checks when B is encoded alone, 62 when it is encoded behind A, 66 from the task message. `behind_a` makes good 34 of the 38 checks that joining loses against the task message.
- **Reading episodes as dicts is again the main error of the joined pair,** in 12 of its 20 answers. It is in 2 answers of `behind_a`, 2 with the documents in the task message and 0 with A alone. So the 7B sometimes does it with nothing joined at all, and joining makes it common.
- **What `behind_a` loses is mostly the sleep history.** Four of its five lost tasks need `read_history`. Three of the four do not call it and use something else instead.
- **One task leaks.** A alone solves `scores_or_totals`: it guesses `consolidation_done` from the wording.

Results: `results/repo_api_v06/standins/phase0.json` and the record `docs/v06_standins_phase0.json`.

#### Amendment after phase 0: the bars become shares of the gap

Made after phase 0's scores were seen and before any stand-in was scored on these tasks, with the user's agreement. The failed record stays as it is; the amended one is `docs/v06_standins_amended.json`.

| | Registered | Amended |
|---|---|---|
| A stand-in recovers | at least 72 of 80 | at least **54** |
| A stand-in fails | at most 56 of 80 | at most **36** |
| Condition on `behind_a` | at least 72 | none; it sets the scale |

- **Where the numbers come from:** three quarters and one quarter of the way from `joined` (28) to `behind_a` (62), which is 53.5 and 36.5. The same formula gives section 18's 36 and 28 from its own 24 and 40 (a CPU test checks both).
- **What does not change:** the tasks, the stand-ins, the order, the other phase-0 conditions, the branch rule (both neutral stand-ins have to recover), `prose` as the stand-in to be used, and the rule for the dict-style explanation. Phase 0 is not repeated.
- **What this costs.** The bars now rest on two measured scores with one greedy answer per task, and they were chosen knowing those scores. `behind_a` itself is an imperfect target: "recovers" means as good as encoding B behind A, not as good as a model that makes no mistakes.

#### Phase 1: all six stand-ins recover; the branch is "independent"

One run, 10 minutes, 6.2 GB peak. Bars as amended: at least 54 recovers, at most 36 fails.

| B encoded behind | Kind | Checks, of 80 | Tasks solved, of 20 | Answers reading episodes as dicts |
|---|---|---|---|---|
| **`prose`** | neutral | **64** | 16 | 0 |
| **`math`** | neutral | **64** | 16 | 0 |
| `physics` | plain code | 68 | 17 | 0 |
| `ast_tools` | plain code | 60 | 15 | 4 |
| `idle_check` | dict-heavy code | 64 | 16 | 2 |
| `gate_report` | dict-heavy code | 68 | 17 | 2 |
| *phase 0: nothing (`joined`)* | | 28 | 7 | 12 |
| *phase 0: A (`behind_a`)* | | 62 | 15 | 2 |
| *phase 0: both documents in the task message* | | 66 | 16 | 2 |

**Branch by the rule: independent.** Both neutral stand-ins recover, so the compacted experiment builds cartridges behind `prose`.
- **B does not need A in view.** What it needs is something long in front of it while it is encoded. A text about pendulum clocks does as well as the real first document (64 against 62; one task is 4 checks).
- **Length matters.** Section 19's neutral turn of 11 tokens did not help (20/40, on task set 2), and 1,277 neutral tokens do. How many are needed in between is not known.
- **The result rests on the amended bars.** No stand-in reaches the 72 registered first; neither do `behind_a` or the documents themselves. The margin over the amended bar is 6 to 14 checks, and over `joined` 32 to 40.

**The dict-style explanation is contradicted by its rule,** since the dict-heavy stand-ins recover too. A weaker form remains possible. The two neutral texts and `physics` give no dict-style answer at all, while the other three code stand-ins give 2 to 4. But `ast_tools`, which has almost no dict access itself, gives the most, so a stand-in's dicts are not a good predictor. Section 20's guess about why `idle_check` failed there is not supported.

**`idle_check` is not consistent across task sets:** 28/40 in section 20, which counts as a failure, and 64/80 here. So a stand-in's result on ten tasks was not reliable, and the neutral texts have only this one set behind them.

**What is still lost** has little to do with the stand-in. All six fail the same three tasks (`active_passed_counts`, `history_and_best`, `last_event_and_scores`), which the 7B also fails with the documents in its task message. A fourth, `ids_reaching_limit`, is lost by both neutral texts and `idle_check`, which look for the history's 'limit' in the active-adapter info, and by `ast_tools`, which reads the episodes as dicts.

**What this does not show.**
- That it holds for compacted cartridges. That is the next experiment.
- That B works when A is gone. A still stands in front here, encoded as the start of its sequence.
- That it holds in the other order, for more than two cartridges, or with other documents.

Results: `results/repo_api_v06/standins/`.

### 22. Compacted cartridges built behind the fixed prose: in both orders, and one alone

Section 21 decided the branch: build cartridges behind a fixed neutral text. It covers whole documents, one order, and an A that still starts the sequence. This run asks whether the same holds once the cartridges are compacted, in the reversed order, and when B is used without A. It is the last run planned on this question. The plan, the new tasks and the rule were committed before it. Frozen 7B, no weight updates.

**The recipe** (`scripts/prefixed_cartridges_eval.py`). Every cartridge is built the same way and knows no other:
1. Its document is encoded behind the 1,277 tokens of `prose`, the same tokens as in section 21.
2. It is compacted as in section 13: 352 keys per layer and KV head, the same settings, the same verified sleep pairs. The reference queries are read with the prose and the document in front of the pair. Only the document's entries are candidates.
3. The prose is left out of the stored cartridge.
4. In use, one **start entry** goes in front of whatever cartridges are there: the keys and values of the sequence's first token. That token sees only itself, so its entry is the same for every text and belongs to no cartridge. The rest of the prose is gone, but its positions stay empty.

Section 21 had no use for step 4, because A was encoded as the start of its sequence. With both cartridges built behind the prose, neither brings a start.

**Seeds.** The sleep pairs of section 13's seeds 0 and 1, which differ for both stages (seeds 0 and 2 share B). Seed 1's stage-A cartridge was rolled back by the doc guard in section 13. It is rebuilt here for the comparison and is not a cartridge that run would deploy.

**Tasks.** For the pair: task set 3, unchanged (20 tasks, 80 checks), so that section 21's scores are the scale. For B alone: the 6 held-out stage-B tasks of the suite (24 checks, used many times) and 10 new ones that need only the store (`make_store_only_tasks`, 40 checks). They cover the store's five reading methods and `adapter_path`.

**Arms that decide** (each with both seeds)

| Question | Arm | In front of the prompt |
|---|---|---|
| Do they compose? | `forward` | start, A, B |
| In the other order? | `reversed` | start, B, A |
| Does B work without A? | `b` | start, B |

**Rule, fixed in advance** (`compacted_verdict`). Every level needs both seeds; anything between is **partial**.

| | Works | Fails |
|---|---|---|
| `forward`, `reversed` | at least 54 of 80 | at most 36 of 80 |
| `b`, against section 13's B alone on the same tasks | at most 8 of 64 checks below it | at least 16 below it |

- 54 and 36 are section 21's amended bars. They were set for whole documents and are not lowered for compaction.
- The third question is **uninformative** if section 13's B is not at least 24 checks above the model without any cartridge.
- **All three work: a recipe** for building cartridges apart. Anything else is a **boundary**, and the same arm with whole documents (`full:`) says what kind. If the whole documents pass where the compacted ones do not, compaction is to blame. If they do not pass either, it is not compaction alone, but the order or the missing first document.

**Descriptive arms** (no part in the rule): section 13's own pair in both orders (`saved`, `saved_reversed`), which shows what the prose changes; section 13's A followed by the new B, the compacted form of section 21 (`saved_a_first`); section 13's A followed by B compacted behind A itself (`behind_a`), which is what coupling would give; B without the start entry (`b_no_start`); and A alone on the 10 held-out stage-A tasks.

**The script stops** if building without a prefix does not reproduce the four cartridges of section 13 bit for bit, if the prose or the tasks are not section 21's, or if the start entry differs from the one in the saved whole documents.

**Limits known in advance.** One greedy answer per task. Two documents of similar length, one prefix length, two cartridges at most. The two seeds share the documents and part of their sleep pairs, so they are not independent samples. Task set 3 has been scored before, though nothing was tuned on it. Neither cartridge alone was scored on it again in the new form (section 21: at most 4 of 80 for the whole documents).

**Cost:** 22 arms, about 40 minutes of GPU time.

#### Result: a boundary. B alone and the order B, A work; the order A, B does not, with or without compaction

One run, 37 minutes, 6.0 GB peak. A first launch stopped at the build check before anything was scored: the script had left out the end-of-text token that the runner adds to each sleep pair. With that fixed, all four cartridges of section 13 were rebuilt bit for bit. The start entry is identical to the one in the saved whole documents.

**The deciding arms**

| Question | Seed 0 | Seed 1 | Whole documents | Reading by the rule |
|---|---|---|---|---|
| `forward` (start, A, B), of 80 | 36 | 40 | 44 | **partial**, and compaction alone is not to blame |
| `reversed` (start, B, A), of 80 | 56 | 64 | 64 | **works** |
| `b` (start, B), of 64 | 57 | 59 | 59 | **works** (section 13's B: 59 and 59; no cartridge: 0) |

**Verdict: boundary, not a recipe.** Cartridges built the same way behind the prose do not compose in every order.

**The descriptive arms** (checks of 80, or of the total given)

| Arm | Seed 0 | Seed 1 |
|---|---|---|
| `saved`: section 13's pair, A then B | 40 | 24 |
| `saved_reversed`: the same pair, B then A | 56 | – |
| `saved_a_first`: section 13's A, then the new B (section 21's shape) | 56 | – |
| `behind_a`: section 13's A, then B compacted behind A | 60 | – |
| `b_no_start`: the new B alone, without the start entry | 55 of 64 | – |
| A alone, section 13's / new, on stage-A tasks | 34 / 34 of 40 | 34 / 34 of 40 |

**What breaks the order A, B is on A's side, not B's.** Two whole-document arms have the same documents in the same order, and the same B up to rounding:

| In front of the prompt | Checks, of 80 |
|---|---|
| A encoded as the start of its sequence, then B built behind the prose (section 21) | 64 |
| the start entry, then A built behind the prose, then B built behind the prose (`full:forward`) | 44 |

So an A that was built behind the prose and then lost it is read poorly from the far position. The same A is read well next to the prompt, and one start entry does not repair the far case. Section 21's result holds for the second cartridge only: **the prose let B be joined on behind A, but an A built behind it does not work in first place.** A B built behind it does (`reversed`), so this is not true of every document. Why is not known. The two arms also differ in the 1,276 empty positions behind the start entry, so encoding and gap are not separated.
- **The failure is the familiar one.** In `forward`, 7 to 9 of the 20 answers read episodes as dicts, which is a misreading of document A. In `reversed` it is 1 or 2, and 0 in `saved_a_first`.

**Compaction costs little once the shape works.** In section 21's shape the compacted B gives 56 against 64 for whole documents, and 60 when it is built behind A. That is one seed and no part of the rule. In `reversed` it is 56 and 64 against 64. One loss does belong to compaction: three arms of seed 0 call a method `consolidization_done`, a misspelling that no whole-document arm makes.

**B needs no A.** The prose-built B gives 57 and 59 of 64 checks alone, within 2 of section 13's B. Without the start entry it gives 55, so that entry matters little here. One new task, `adapter_files`, scores 0 in every arm. With a cartridge, the answers call the right method but replace the import line they were shown and lose `AdapterStore`, so the task measures nothing here.

**The reversed order may not need the prose.** Section 13's own pair also scores 56 when it is reversed, the same as the new pair of that seed. The rule asked whether the new cartridges work in that order, and they do. It did not ask whether they beat the old ones there, and on this seed they do not. The order alone moved seed 0's old pair from 40 to 56, while the prose moved it from 40 to 36 in the order A, B (seed 1: from 24 to 40). In section 17 reversing gained 5 of 40 checks (24 to 29).

#### Where the composition question ends

Sections 17 to 22 asked whether separately built cartridges can be used together in one prompt.
- **They compose, with a loss that depends on how they were encoded and on their order.** The loss is not in the KV form (section 18) and mostly not in compaction.
- **What works,** at 54 or more of 80, close to the 66 the 7B gets from the documents in its task message:
  - the episode log nearest the prompt, the store in front of it: both seeds and whole documents;
  - the first cartridge encoded as the start of its sequence, the second behind the prose: whole documents (64), and one compacted seed (56, descriptive).
- **What does not:** one uniform build for every cartridge that works in any order. Either the first cartridge is built as the start of the sequence, or the order has to be chosen.
- **What this does not show:** whether the good order is a property of these two documents (the log API is the one misread) or of position in general; how it goes with three or more cartridges, other documents, other prefix lengths or another model; and how stable single arms are, since each is one greedy answer per task and the two seeds differ by up to 16 checks in the same arm.

Results: `results/repo_api_v06/prefixed_cartridges/summary.json`.

---

### Note: most of the joining loss is reading episodes as dicts

Added 25 December 2026. This is a post-hoc reading of saved answers, not a new run: no model was called and no answer was changed. It is separate from the numbered sections and changes none of their verdicts.

Most of what joined cartridges lose is one habit in the answer: reading an episode as a dict (`episode["stage"]`, `episode.get("stage")`) instead of an attribute (`episode.stage`). The log already names this error (§17, §18, §21, §22); what is new is how much of the loss it accounts for. Re-scoring the saved answers with a run-time shim that lets `SleepEpisode` accept string-key reads of its fields, applied to every arm including the references:

| Arm | Saved | Dict-style reads accepted |
|---|---|---|
| §17, both cartridges, seed 0 / seed 2 | 24/40, 24/40 | 32/40, 32/40 |
| §17, both whole documents as KV (seed 0) | 24/40 | 32/40 |
| §17, both cartridges, B then A | 29/40 | 29/40 |
| §17, both documents in the prompt | 40/40 | 40/40 |
| §18, joined / one pass | 24/40 / 40/40 | 32/40 / 40/40 |
| §21, joined | 28/80 | 68/80 |
| §21, B encoded behind A | 62/80 | 66/80 |
| §21, both documents in the prompt | 66/80 | 70/80 |
| §22, pairs with the episode log first, mean of 7 setups | 42.9/80 | 59.4/80 |
| §22, pairs with the store first, mean of 4 setups | 60/80 | 60/80 |

The §22 A-first setups go from 24–60 to 56–64 of 80; the B-first setups stay at 56–64. The ten one-cartridge arms of §22 are unchanged, as are the 689 saved answers of sections 13, 15 and 16. Every saved score was reproduced first and no answer scored lower.

Limits. The repair was thought of after seeing the errors and is applied to tasks already used. It changes how answers are scored, not what the model knows: one greedy answer per task, and the two seeds share documents and some sleep pairs (up to 16 checks apart in the same §22 arm). Section 21's sentence that the dict-style explanation "is contradicted by its rule" is about whether a dict-heavy stand-in text causes the error, not about what the errors are. Section 22's bars were set for unmodified answers, so its verdict (**boundary, not a recipe**) stands. Confirming the size of the effect would need fresh two-API tasks and a new two-cartridge run; none is proposed.

The re-scoring scripts and their output are in `.claude/hybrid_cls_wip/dict_reads/` (untracked); `shim_out.json` reproduces the re-score with the project's verifier in about two minutes on the CPU.
