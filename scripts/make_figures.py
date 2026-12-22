#!/usr/bin/env python3
"""Generate publication-style charts from committed result summaries.

Reads only the committed JSON artifacts under ``results/`` (no GPU, no model)
and writes PNG + SVG figures plus a small manifest to ``figures/``. All of them
are ``summary.json`` files except section 21's, which that run committed as
``standins/phase0.json`` and ``phase1.json``.

Figures 1-4 cover the 14B runs, 5 and 6 the 7B runs.

    uv sync --dev --extra figures
    .venv/bin/python scripts/make_figures.py
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
OUT = ROOT / "figures"

# Palette
INK = "#111827"
MUTED = "#6b7280"
GRID = "#e5e7eb"
SLATE = "#64748b"
BLUE = "#2563eb"
TEAL = "#0d9488"
PURPLE = "#7c3aed"
RED = "#dc2626"
AMBER = "#d97706"
GREEN = "#059669"
LIGHT_GREEN = "#ecfdf5"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 11.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "axes.edgecolor": "#9ca3af",
        "axes.linewidth": 0.8,
        "axes.facecolor": "white",
        "figure.facecolor": "white",
        "xtick.color": INK,
        "ytick.color": INK,
        "text.color": INK,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.7,
        "legend.frameon": False,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.14,
        "savefig.transparent": False,
        "savefig.facecolor": "white",
        "savefig.edgecolor": "white",
        "svg.hashsalt": "nme-small",
    }
)


def _load(rel: str) -> dict:
    return json.loads((ROOT / rel).read_text())


def _clean_axis(ax, *, ygrid: bool = True) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_axisbelow(True)
    if ygrid:
        ax.yaxis.grid(True, color=GRID, linewidth=0.7)
        ax.xaxis.grid(False)
    else:
        ax.xaxis.grid(True, color=GRID, linewidth=0.7)
        ax.yaxis.grid(False)


def _titles(ax, title: str, subtitle: str) -> None:
    ax.set_title(title, pad=24)
    ax.text(0.0, 1.014, subtitle, transform=ax.transAxes, fontsize=8.2,
            color=MUTED, va="bottom", ha="left")


def _save(fig, name: str) -> list[str]:
    OUT.mkdir(parents=True, exist_ok=True)
    # Opaque white canvas in both PNG and SVG so charts stay readable on dark pages.
    fig.patch.set_facecolor("white")
    fig.patch.set_alpha(1.0)
    paths = []
    for ext in ("png", "svg"):
        p = OUT / f"{name}.{ext}"
        fig.savefig(
            p,
            dpi=180,
            facecolor="white",
            edgecolor="none",
            transparent=False,
            metadata={"Date": None} if ext == "svg" else None,
        )
        paths.append(str(p.relative_to(ROOT)))
    plt.close(fig)
    return paths


def _families_passed(rows: list[dict]) -> dict[str, tuple[int, int]]:
    out: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for row in rows:
        fam = str(row["family"])
        out[fam][0] += 1 if row["passed"] else 0
        out[fam][1] += 1
    return {k: (v[0], v[1]) for k, v in out.items()}


def task_stage(family: str) -> int:
    from nme.hybrid_continual import STAGE_OF_FAMILY

    return int(STAGE_OF_FAMILY.get(family, -1))


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
V74 = _load("results/hybrid_continual/qwen25_coder_14b/summary.json")
ABL_J = _load("results/hybrid_ablation_replay_anchor/summary.json")
ABL_S = _load("results/hybrid_ablation_stagewise/summary.json")
V75 = _load("results/hybrid_realworld/qwen25_coder_14b/summary.json")
API_CTX = _load("results/repo_api_seeds/frozen_api_context/summary.json")


def _stage_checks(rows: list[dict]) -> dict[int, tuple[int, int]]:
    out: dict[int, list[int]] = defaultdict(lambda: [0, 0])
    for row in rows:
        out[int(row["stage"])][0] += int(row["tests_passed"])
        out[int(row["stage"])][1] += int(row["tests_total"])
    return {k: (v[0], v[1]) for k, v in sorted(out.items())}


def _load_seed_runs() -> list[dict]:
    """Repo-API runs of the same recipe over seeds (results/repo_api_seeds/seed*/)."""
    from scripts.repo_api_seed_report import run_row

    runs = []
    for path in sorted((ROOT / "results" / "repo_api_seeds").glob("seed*/summary.json")):
        raw = json.loads(path.read_text())
        run = run_row(path)
        run["stage_checks"] = _stage_checks(raw["nme"]["rows"])
        run["frozen_rows"] = raw["frozen_locked"]["rows"]
        runs.append(run)
    return sorted(runs, key=lambda r: r["seed"])


SEED_RUNS = _load_seed_runs()


def _suite_row(label: str, summary: dict, retention: dict, *, kind: str) -> dict:
    return {
        "label": label,
        "pass": float(summary["task_pass_rate"]),
        "score": float(summary["mean_task_score"]),
        "checks": float(summary["test_check_pass_rate"]),
        "capability": int(retention.get("capability_correct", summary.get("capability_correct", 0))),
        "cap_nll": float(retention.get("capability_correct_nll", float("nan"))),
        "heldout": float(retention.get("heldout_qa_loss", float("nan"))),
        "kind": kind,
    }


def build_suite_rows() -> list[dict]:
    stages = V74["stages"]
    ra = V74["retention_audit"]
    rows = [
        _suite_row("Frozen zero-shot", stages["frozen_zero_shot"]["summary"], ra["frozen_zero_shot"], kind="frozen"),
        _suite_row("Retrieval / retry", stages["frozen_retrieval_retry"]["summary"], ra["frozen_zero_shot"], kind="retrieval"),
        _suite_row("Static sequential LoRA", stages["static_sequential"]["summary"], ra["static_sequential_final"], kind="baseline"),
        _suite_row("Static joint LoRA", stages["static_joint"]["summary"], ra["static_joint_final"], kind="baseline"),
        _suite_row("Static joint + Replay/Anchor", ABL_J["locked"]["summary"], ABL_J["locked"]["retention"], kind="ablation_bad"),
        _suite_row("Stage-wise + Replay/Anchor, ungated", ABL_S["locked"]["summary"], ABL_S["locked"]["retention"], kind="ablation_good"),
        _suite_row("NME sleep distillation", stages["nme_sleep_distill"]["summary"], ra["nme_final"], kind="nme"),
    ]
    for r in rows:
        r["pass_count"] = int(round(r["pass"] * 32))
        r["check_count"] = int(round(r["checks"] * 184))
    return rows


def fig1_leaderboard(rows: list[dict]) -> list[str]:
    labels = [r["label"] for r in rows]
    pass_v = [r["pass"] * 100 for r in rows]
    score_v = [r["score"] * 100 for r in rows]
    check_v = [r["checks"] * 100 for r in rows]
    n = len(rows)
    y = [n - 1 - i for i in range(n)]
    h = 0.25
    fig, ax = plt.subplots(figsize=(9.6, 5.6))
    _clean_axis(ax, ygrid=False)
    ax.axhspan(y[-1] - 0.44, y[-1] + 0.44, color=LIGHT_GREEN, zorder=0)
    bars_p = ax.barh([v + h for v in y], pass_v, height=h, color=PURPLE, label="Pass rate (%)", zorder=2)
    bars_s = ax.barh(y, score_v, height=h, color=TEAL, label="Score × 100", zorder=2)
    bars_c = ax.barh([v - h for v in y], check_v, height=h, color=BLUE, label="Checks × 100", zorder=2)
    for bars, fmt in ((bars_p, "{:.1f}%"), (bars_s, "{:.1f}"), (bars_c, "{:.1f}")):
        for b in bars:
            ax.text(b.get_width() + 0.8, b.get_y() + b.get_height() / 2, fmt.format(b.get_width()),
                    va="center", ha="left", fontsize=7.4, color=INK)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.8)
    for tick, r in zip(ax.get_yticklabels(), rows):
        if r["kind"] == "nme":
            tick.set_fontweight("bold")
            tick.set_color(GREEN)
        elif r["kind"] == "ablation_bad":
            tick.set_color(RED)
        elif r["kind"] == "ablation_good":
            tick.set_color(AMBER)
    ax.set_xlim(0, 108)
    ax.set_xlabel("Percent / scaled metric")
    _titles(ax, "Locked performance on the 32-task continual bug-fix benchmark",
            "32 locked tasks · 184 hidden pytest checks · score = mean fraction of checks passed")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=3, fontsize=8.4)
    return _save(fig, "fig1_suite_leaderboard")


def fig2_decomposition(rows: list[dict]) -> list[str]:
    keys = ["Frozen zero-shot", "Static joint LoRA",
            "Static joint + Replay/Anchor",
            "Stage-wise + Replay/Anchor, ungated",
            "NME sleep distillation"]
    sub = [next(r for r in rows if r["label"] == k) for k in keys]
    short = ["Frozen", "Static\njoint", "Joint +\nRA", "Stage-wise\n+ RA", "NME\n(gated)"]
    colors = [SLATE, BLUE, RED, AMBER, GREEN]
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.2, 5.2), gridspec_kw={"width_ratios": [1.35, 1.0, 1.0]})

    # (a) pass rate chain
    _clean_axis(ax1)
    vals = [r["pass"] * 100 for r in sub]
    bars = ax1.bar(range(len(sub)), vals, color=colors, width=0.62, zorder=2)
    for b, r in zip(bars, sub):
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 2.0,
                 f"{r['pass']*100:.1f}%\nscore {r['score']:.3f}", ha="center", va="bottom", fontsize=8.0)
    ax1.set_xticks(range(len(sub)))
    ax1.set_xticklabels(short, fontsize=8.0)
    ax1.set_ylim(0, 140)
    ax1.set_yticks([0, 20, 40, 60, 80, 100, 120])
    ax1.set_ylabel("Locked pass rate (%)")
    _titles(ax1, "(a) Ablation chain: locked pass rate (single seed)",
            "32 locked tasks / 184 checks · RA = Replay/Anchor · paired-bootstrap deltas above")
    ax1.text(1.5, 131, "−25.0pp", color=RED, ha="center", fontsize=8.8, fontweight="bold")
    ax1.text(1.5, 122.5, "Static joint →\nJoint + RA", color=RED, ha="center", va="center", fontsize=6.9)
    ax1.text(2.5, 131, "+40.6pp", color=AMBER, ha="center", fontsize=8.8, fontweight="bold")
    ax1.text(2.5, 122.5, "Joint + RA →\nStage-wise + RA", color=AMBER, ha="center", va="center", fontsize=6.9)
    ax1.text(3.5, 131, "+3.1pp (n.s.)", color=MUTED, ha="center", fontsize=8.4, fontweight="bold")
    ax1.text(3.5, 122.5, "Stage-wise + RA →\nNME (gated)", color=MUTED, ha="center", va="center", fontsize=6.9)

    # (b) capability
    _clean_axis(ax2)
    caps = [int(r["capability"]) for r in sub]
    bars2 = ax2.bar(range(len(sub)), caps, color=colors, width=0.62, zorder=2)
    for b, r in zip(bars2, sub):
        x = b.get_x() + b.get_width() / 2
        ax2.text(x, b.get_height() + 1.0, f"{r['capability']}/48", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
        ax2.text(x, b.get_height() + 4.6, f"NLL {r['cap_nll']:.4f}", ha="center", va="bottom", fontsize=7.3, color=INK)
    ax2.set_ylim(0, 64)
    ax2.set_yticks([0, 10, 20, 30, 40, 50, 60])
    ax2.set_ylabel("Capability probe correct (/48)")
    ax2.set_xticks(range(len(sub)))
    ax2.set_xticklabels(short, fontsize=8.0)
    _titles(ax2, "(b) Capability probe (at ceiling)",
            "48-item never-trained MC probe · correct-option NLL labeled")

    # (c) held-out QA
    _clean_axis(ax3)
    qa = [r["heldout"] for r in sub]
    bars3 = ax3.bar(range(len(sub)), qa, color=colors, width=0.62, zorder=2)
    for b in bars3:
        ax3.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.05,
                 f"{b.get_height():.2f}", ha="center", va="bottom", fontsize=8.4)
    ax3.set_ylim(0, 3.2)
    ax3.set_yticks([0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0])
    ax3.set_ylabel("Held-out QA loss")
    ax3.set_xticks(range(len(sub)))
    ax3.set_xticklabels(short, fontsize=8.0)
    _titles(ax3, "(c) QA style loss (not a retention measure)",
            "12-item disjoint open-ended probe · never trained on")
    fig.tight_layout(w_pad=2.4)
    return _save(fig, "fig2_ablation_decomposition")


def fig3_bwt_and_families() -> tuple[list[str], dict]:
    nme_hist = V74["nme_sleep_distill"]["stage_history"]
    traj: dict[int, list[float]] = {i: [] for i in range(4)}
    for entry in nme_hist:
        rows = entry["locked"]["rows"]
        for s in range(4):
            sub = [r for r in rows if task_stage(r["family"]) == s]
            traj[s].append(sum(1 for r in sub if r["passed"]) if sub else float("nan"))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.8))
    _clean_axis(ax1)
    xs = [0, 1, 2, 3]
    labels = ["after A", "after B", "after C", "after D"]
    colors = [BLUE, TEAL, PURPLE, AMBER]
    stage_names = ["A: numeric/intervals", "B: text parsing", "C: sequences/words", "D: expressions/nested"]
    for s in range(4):
        ys = traj[s]
        start = next(i for i, y in enumerate(ys) if y == y)
        ax1.plot(xs[start:], ys[start:], marker="o", lw=1.8, ms=6, color=colors[s], label=stage_names[s])
        ax1.annotate(f"{int(ys[-1])}/8", (xs[-1], ys[-1]), textcoords="offset points",
                     xytext=(8, -3), fontsize=8.2, color=colors[s], fontweight="bold")
    ax1.set_xticks(xs)
    ax1.set_xticklabels(labels)
    ax1.set_ylim(0, 9)
    ax1.set_yticks(range(0, 9, 2))
    ax1.set_ylabel("Locked tasks passed (of 8 per stage)")
    ax1.set_xlim(-0.2, 3.45)
    _titles(ax1, "(a) NME compact locked trajectory (BWT)",
            "mean BWT +4.17pp pass / +5.24pp score · stages A and C each lose 1/8 by final")
    ax1.legend(loc="lower left", fontsize=7.8, ncol=1)

    _clean_axis(ax2)
    rows_frozen = V74["stages"]["frozen_zero_shot"]["rows"]
    rows_sj = V74["stages"]["static_joint"]["rows"]
    rows_nme = V74["nme_sleep_distill"]["rows"]
    fam_order = ["clamp_value", "merge_intervals", "parse_duration", "rle_encode",
                 "rotate_list", "word_counts", "eval_rpn", "flatten_dict"]
    fam = _families_passed(rows_frozen)
    f_fr = [fam[f][0] for f in fam_order]
    sj = _families_passed(rows_sj)
    f_sj = [sj[f][0] for f in fam_order]
    nm = _families_passed(rows_nme)
    f_nm = [nm[f][0] for f in fam_order]
    x = range(len(fam_order))
    w = 0.26
    b1 = ax2.bar([v - w for v in x], f_fr, width=w, color=SLATE, label="Frozen")
    b2 = ax2.bar(list(x), f_sj, width=w, color=BLUE, label="Static joint")
    b3 = ax2.bar([v + w for v in x], f_nm, width=w, color=GREEN, label="NME (final)")
    for bars in (b1, b2, b3):
        for b in bars:
            h = b.get_height()
            ax2.text(b.get_x() + b.get_width() / 2, h + 0.06, f"{int(h)}", ha="center", va="bottom", fontsize=6.9)
    ax2.set_xticks(list(x))
    ax2.set_xticklabels([f.replace("_", "\n") for f in fam_order], fontsize=7.4)
    ax2.set_ylim(0, 4.9)
    ax2.set_yticks(range(0, 5))
    ax2.set_ylabel("Locked tasks passed (of 4 per family)")
    _titles(ax2, "(b) Final locked pass by family",
            "4 unseen two-fault locked tasks per family (32 tasks total)")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3, fontsize=8.0)
    fig.tight_layout(w_pad=2.2)
    manifest = {
        "bwt_trajectory": {f"stage_{s}": traj[s] for s in range(4)},
        "final_family_pass": {f: {"frozen": a, "static_joint": b, "nme": c}
                              for f, a, b, c in zip(fam_order, f_fr, f_sj, f_nm)},
    }
    return _save(fig, "fig3_gate_bwt"), manifest


def fig4_realworld() -> tuple[list[str], dict]:
    fr75 = V75["frozen_locked"]["summary"]
    sj75 = V75["static_joint_locked"]["summary"]
    nme75 = V75["nme"]["summary"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.0), gridspec_kw={"width_ratios": [1.0, 1.25]})
    _clean_axis(ax1)
    labels1 = ["Frozen v0", "Static joint", "Idle loop (v0)"]
    vals = [[fr75["task_pass_rate"], sj75["task_pass_rate"], nme75["task_pass_rate"]],
            [fr75["mean_task_score"], sj75["mean_task_score"], nme75["mean_task_score"]],
            [fr75["test_check_pass_rate"], sj75["test_check_pass_rate"], nme75["test_check_pass_rate"]]]
    metrics = [("Pass rate", PURPLE), ("Score × 100", TEAL), ("Checks × 100", BLUE)]
    x = range(len(labels1))
    w = 0.24
    for j, ((mname, color), series) in enumerate(zip(metrics, vals)):
        heights = [v * 100 for v in series]
        bars = ax1.bar([v + (j - 1) * w for v in x], heights, width=w, color=color, label=mname)
        for b in bars:
            ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.2, f"{b.get_height():.1f}",
                     ha="center", va="bottom", fontsize=7.4)
    ax1.set_xticks(list(x))
    ax1.set_xticklabels(labels1)
    ax1.set_ylim(0, 116)
    ax1.set_yticks([0, 20, 40, 60, 80, 100])
    ax1.set_ylabel("Percent / scaled metric")
    _titles(ax1, "(a) Real repo-slice calibration",
            "8 locked tasks / 42 checks · 0/8 tunes promoted → gates keep v0 (do-no-harm)")
    ax1.legend(loc="upper right", fontsize=7.9, ncol=1)
    ax1.text(0.02, 0.965, "Static joint score −.1125 [−.200,−.008] vs frozen\nIdle loop = frozen v0 (no harmful update kept)",
             transform=ax1.transAxes, va="top", ha="left", fontsize=7.8,
             bbox=dict(boxstyle="round,pad=0.35", facecolor="#f9fafb", edgecolor="#d1d5db", linewidth=0.7))

    # (b) repo-API adaptation: three seeds of the same recipe, split by stage,
    # between the blind frozen model and the frozen model given the API source.
    _clean_axis(ax2)
    seeds = SEED_RUNS
    blind = _stage_checks(seeds[0]["frozen_rows"])
    ctx = _stage_checks(API_CTX["results"]["frozen/api_100/locked"]["rows"])
    bars_data = [("Frozen v0\n(no API)", blind)]
    for run in seeds:
        promoted_at = [a["stage"] for a in run["attempts"] if a["status"] == "promoted"]
        origin = " + ".join("AB"[st] for st in promoted_at) if promoted_at else "none"
        bars_data.append((f"NME seed {run['seed']}\n(promoted: {origin})", run["stage_checks"]))
    bars_data.append(("Frozen v0\n+ API in prompt", ctx))
    x2 = list(range(len(bars_data)))
    for j, (stage, color, name) in enumerate(((0, PURPLE, "Stage A (episode log)"), (1, GREEN, "Stage B (adapter store)"))):
        passed = [d[stage][0] for _lab, d in bars_data]
        total = [d[stage][1] for _lab, d in bars_data]
        heights = [100.0 * p / t for p, t in zip(passed, total)]
        bars = ax2.bar([v + (j - 0.5) * 0.36 for v in x2], heights, width=0.34, color=color, label=name)
        for bar, p, t in zip(bars, passed, total):
            ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.8, f"{p}/{t}",
                     ha="center", va="bottom", fontsize=8.2)
    ax2.axvspan(0.5, len(seeds) + 0.5, color=LIGHT_GREEN, zorder=0)
    ax2.set_xticks(x2)
    ax2.set_xticklabels([lab for lab, _d in bars_data], fontsize=8.4)
    ax2.set_ylim(0, 128)
    ax2.set_yticks([0, 20, 40, 60, 80, 100])
    ax2.set_ylabel("Locked hidden checks passed (%)")
    nme_passed = sum(r["locked_checks"] for r in seeds)
    nme_total = sum(r["locked_checks_total"] for r in seeds)
    blind_passed = sum(v[0] for v in blind.values()) * len(seeds)
    ctx_passed = sum(v[0] for v in ctx.values())
    ctx_total = sum(v[1] for v in ctx.values())
    _titles(ax2, "(b) repo-API adaptation: 3 seeds vs in-context upper bound",
            f"6 locked tasks / 24 hidden checks per run · NME {nme_passed}/{nme_total} over seeds "
            f"· frozen blind {blind_passed}/{nme_total} · frozen + API {ctx_passed}/{ctx_total}")
    ax2.legend(loc="upper left", fontsize=8.0, ncol=2)
    att = [a for r in seeds for a in r["attempts"]]
    a_att = [a for a in att if a["stage"] == 0]
    b_att = [a for a in att if a["stage"] == 1]
    b_first = [a for a in b_att if a["attempt"] == 0]

    def _improved(rows):
        return sum(1 for a in rows if a["new_dev_after"] > a["new_dev_before"])

    stage_tot = {
        st: (sum(r["stage_checks"][st][0] for r in seeds), sum(r["stage_checks"][st][1] for r in seeds))
        for st in (0, 1)
    }
    b_promoted = [r for r in seeds if any(a["stage"] == 1 and a["status"] == "promoted" for a in r["attempts"])]
    gate_note = (
        f"Same recipe, seeds {', '.join(str(r['seed']) for r in seeds)} (the seed only changes tune sampling and bootstraps).\n"
        f"Stage A overfits its 3 verified pairs: train loss falls below 1e-3 but only {_improved(a_att)}/{len(a_att)} tunes improve dev; "
        f"locked {stage_tot[0][0]}/{stage_tot[0][1]}.\n"
        f"Stage B generalizes: {_improved(b_first)}/{len(b_first)} first tunes improve dev (0/8 → 8/8); promoted in "
        f"{len(b_promoted)}/{len(seeds)} runs, each {b_promoted[0]['stage_checks'][1][0] if b_promoted else 0}/12 locked; "
        f"locked {stage_tot[1][0]}/{stage_tot[1][1]}.\n"
        f"Old-stage guard rejected {sum(1 for a in b_att if a['status'] != 'promoted' and a['old_dev_after'] < a['old_dev_before'])} "
        f"stage-B tunes that broke stage-A dev checks. Totals: {len(att)} tunes · "
        f"{sum(r['promotions'] for r in seeds)} promotions · 0 rollbacks.\n"
        f"Frozen v0 with the API source in its prompt passes {ctx_passed}/{ctx_total}: the adapter does not beat in-context use."
    )
    ax2.text(0.0, -0.27, gate_note, transform=ax2.transAxes, va="top", ha="left", fontsize=7.5,
             bbox=dict(boxstyle="round,pad=0.45", facecolor="#f9fafb", edgecolor="#d1d5db", linewidth=0.7))
    fig.tight_layout(w_pad=2.2)
    manifest = {
        "realworld_calibration": {
            "frozen": [fr75["task_pass_rate"], fr75["mean_task_score"], fr75["test_check_pass_rate"]],
            "static_joint": [sj75["task_pass_rate"], sj75["mean_task_score"], sj75["test_check_pass_rate"]],
            "nme": [nme75["task_pass_rate"], nme75["mean_task_score"], nme75["test_check_pass_rate"]],
        },
        "repo_api_locked": {
            "checks_by_stage": {lab.replace("\n", " "): {str(k): list(v) for k, v in d.items()} for lab, d in bars_data},
            "nme_seeds": {
                str(r["seed"]): {
                    "final_adapter": r["final_adapter"],
                    "passed_checks": r["locked_checks"], "total_checks": r["locked_checks_total"],
                    "passed_tasks": r["locked_tasks_passed"], "tasks": r["locked_tasks"],
                }
                for r in seeds
            },
            "nme_total": {"passed_checks": nme_passed, "total_checks": nme_total},
            "frozen_blind": {"passed_checks": blind_passed // len(seeds), "total_checks": nme_total // len(seeds)},
            "frozen_api_in_context": {"passed_checks": ctx_passed, "total_checks": ctx_total},
            "stage_a_tunes_improving_dev": [_improved(a_att), len(a_att)],
            "stage_b_first_tunes_improving_dev": [_improved(b_first), len(b_first)],
        },
    }
    return _save(fig, "fig4_realworld"), manifest


# ---------------------------------------------------------------------------
# 7B: mechanisms (sections 11-13, 16) and composition (sections 21-22)
# ---------------------------------------------------------------------------
V04 = "results/repo_api_v04"
COMPOSE = "results/repo_api_v05/cart_compose/summary.json"
STANDINS = "results/repo_api_v06/standins"
PREFIXED = "results/repo_api_v06/prefixed_cartridges/summary.json"


def _pool(parts: list[dict[int, tuple[int, int]]]) -> dict[str, list[int]]:
    """Sum per-stage (passed, total) over runs; stage 0 is A, stage 1 is B."""
    out = {name: [sum(p[st][i] for p in parts) for i in (0, 1)] for st, name in ((0, "A"), (1, "B"))}
    out["all"] = [out["A"][i] + out["B"][i] for i in (0, 1)]
    return out


def mechanism_data() -> dict:
    """The same 24 held-out checks per run, with and without the API source in the prompt."""
    lora = [f"{V04}/route_seed{s}/summary.json" for s in (0, 1, 2)]
    cart = [f"{V04}/cart_am_seed{s}/summary.json" for s in (0, 1, 2)]
    lora_runs, cart_runs = [_load(p) for p in lora], [_load(p) for p in cart]
    compose = _load(COMPOSE)["runs"]
    # The gate was only scored on the two saved compacted pairs, seeds 0 and 2.
    gated = [compose[k]["arms"]["routed_gate"]["calls"]["ab100_locked"]["by_stage"] for k in ("am_seed0", "am_seed2")]

    def rows(runs: list[dict], *keys: str) -> dict[str, list[int]]:
        parts = []
        for run in runs:
            for key in keys:
                run = run[key]
            parts.append(_stage_checks(run["rows"]))
        return _pool(parts)

    return {
        "sources": lora + cart + [COMPOSE],
        "without_source": {
            "Frozen model": rows(cart_runs, "frozen_locked"),
            "Routed LoRA": rows(lora_runs, "nme"),
            "KV cartridges": rows(cart_runs, "nme"),
        },
        "with_source": {
            "Frozen model": rows(cart_runs, "frozen_locked_api100"),
            "Routed LoRA": rows(lora_runs, "nme", "locked_api100"),
            "KV cartridges, ungated": rows(cart_runs, "nme", "locked_api100"),
            "KV cartridges, gated (2 seeds)": _pool([{int(k): v for k, v in g.items()} for g in gated]),
        },
    }


def fig5_mechanisms() -> tuple[list[str], dict]:
    data = mechanism_data()
    left, right = data["without_source"], data["with_source"]
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.9), sharey=True,
                             gridspec_kw={"width_ratios": [len(left), len(right)]})
    for ax, arms, title, subtitle in (
        (axes[0], left, "(a) No API source in the prompt", "what the update itself recalls"),
        (axes[1], right, "(b) API source also in the prompt", "whether the update gets in the way of reading"),
    ):
        _clean_axis(ax)
        for x, (name, arm) in enumerate(arms.items()):
            total = arm["all"][1]
            a, b = (100.0 * arm[st][0] / total for st in "AB")
            for st, color, bottom, height in (("A", PURPLE, 0.0, a), ("B", GREEN, a, b)):
                if not height:
                    continue
                ax.bar(x, height, bottom=bottom, width=0.5, color=color, edgecolor="white", linewidth=1.5, zorder=2)
                ax.text(x, bottom + height / 2, f"{st} {arm[st][0]}/{arm[st][1]}", ha="center", va="center",
                        fontsize=8.2, color="white", zorder=3)
            ax.text(x, a + b + 1.8, f"{arm['all'][0]}/{total}", ha="center", va="bottom",
                    fontsize=10.5, fontweight="bold")
        ax.set_xticks(range(len(arms)))
        ax.set_xticklabels([n.replace("KV cartridges, ", "KV cartridges,\n").replace(" (", "\n(") for n in arms],
                           fontsize=9)
        ax.set_xlim(-0.55, len(arms) - 0.45)
        ax.set_ylim(0, 108)
        ax.set_yticks([0, 20, 40, 60, 80, 100])
        _titles(ax, title, subtitle)
    axes[0].set_ylabel("Held-out checks passed (%)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (PURPLE, GREEN)]
    fig.legend(handles, ["Stage A (episode log)", "Stage B (adapter store)"], loc="upper center",
               bbox_to_anchor=(0.5, 0.035), ncol=2, fontsize=8.8)
    fig.text(0.5, -0.045,
             "Qwen2.5-Coder-7B · the same 6 tasks / 24 checks in every run, 3 seeds unless noted · "
             "the frozen model gives the same answers in all 3.\n"
             "Ungated, one stage-B task breaks in every seed. The gate switches a cartridge off when its document "
             "is in the prompt, so gated equals frozen by construction;\nit was scored on seeds 0 and 2 only.",
             ha="center", va="top", fontsize=8, color=MUTED, linespacing=1.5)
    fig.tight_layout(rect=(0, 0.03, 1, 1), w_pad=2.4)
    return _save(fig, "fig5_7b_mechanisms"), data


def composition_data() -> dict:
    """Two cartridges in one prompt on task set 3 (20 tasks, 80 checks); A is the log, B the store."""
    p0, p1, pre = _load(f"{STANDINS}/phase0.json"), _load(f"{STANDINS}/phase1.json"), _load(PREFIXED)
    if len({d["tasks_sha256"] for d in (p0, p1, pre)}) != 1:
        raise ValueError("sections 21 and 22 were not scored on the same tasks")
    phase0, phase1, pair = p0["arms"], p1["arms"], pre["pair"]

    def row(order: str, build: str, whole: dict | None, seed0: str, seed1: str | None = None) -> dict:
        return {"order": order, "build": build,
                "whole_documents": whole["passed"] if whole else None,
                "compacted_seed0": pair[seed0]["passed"],
                "compacted_seed1": pair[seed1]["passed"] if seed1 else None}

    arms = [
        row("log, store", "Each built on its own", phase0["joined"], "s0:saved", "s1:saved"),
        row("log, store", "Store built behind the log", phase0["behind_a"], "s0:behind_a"),
        row("log, store", "Only the store built behind prose", phase1["prose"], "s0:saved_a_first"),
        row("log, store", "Both built behind prose", pair["full:forward"], "s0:forward", "s1:forward"),
        row("store, log", "Each built on its own", None, "s0:saved_reversed"),
        row("store, log", "Both built behind prose", pair["full:reversed"], "s0:reversed", "s1:reversed"),
    ]
    totals = {a["total"] for a in (*phase0.values(), *phase1.values(), *pair.values())}
    if len(totals) != 1:
        raise ValueError(f"arms with different totals: {totals}")
    return {"sources": [f"{STANDINS}/phase0.json", f"{STANDINS}/phase1.json", PREFIXED],
            "total_checks": totals.pop(),
            "works_bar": p1["bars"]["recovers_at_least"],
            "both_documents_in_prompt": phase0["docs"]["passed"],
            "no_documents": phase0["frozen"]["passed"],
            "all_six_standins_whole_documents": {k: v["passed"] for k, v in sorted(phase1.items())},
            "arms": arms}


def fig6_composition() -> tuple[list[str], dict]:
    data = composition_data()
    arms, bar, docs = data["arms"], data["works_bar"], data["both_documents_in_prompt"]
    series = (("whole_documents", "Whole documents", "D", TEAL, 0.24),
              ("compacted_seed0", "Compacted cartridges, seed 0", "o", BLUE, 0.0),
              ("compacted_seed1", "Compacted cartridges, seed 1", "^", BLUE, -0.24))
    # Leave a gap between the two orders for their headings.
    ys, y = [], 0.0
    for i, arm in enumerate(arms):
        if i:
            y -= 1.0 if arm["order"] == arms[i - 1]["order"] else 1.75
        ys.append(y)
    fig, ax = plt.subplots(figsize=(10.6, 6.2))
    _clean_axis(ax, ygrid=False)
    for y, arm in zip(ys, arms):
        scores = [arm[key] for key, *_ in series if arm[key] is not None]
        if max(scores) < bar:
            ax.axhspan(y - 0.44, y + 0.44, color="#fef2f2", zorder=0)
            ax.text(79.3, y, "✕ below the bar\nin every build", ha="right", va="center", fontsize=8.6,
                    fontweight="bold", color=RED)
        for key, _label, marker, color, dy in series:
            if arm[key] is None:
                continue
            ax.plot(arm[key], y + dy, marker=marker, ms=8.5, color=color, mec="white", mew=1.2, ls="none", zorder=3)
            left = docs - 4 < arm[key] <= docs  # keep the number off the reference line
            ax.text(arm[key] + (-1.1 if left else 1.1), y + dy, str(arm[key]), va="center",
                    ha="right" if left else "left", fontsize=8.6, zorder=4)
    top, bottom = ys[0] + 1.05, ys[-1] - 0.55
    for x, label, ha in ((bar, f"bar for\n“works”: {bar}", "right"), (docs, f"both documents\nin the prompt: {docs}", "left")):
        ax.plot([x, x], [bottom, top], color=MUTED, lw=1.5, ls=(0, (4, 2.7)), zorder=1)
        ax.text(x, top + 0.05, label, ha=ha, va="bottom", fontsize=8.4, color=MUTED)
    for i, heading in ((0, "Order: log, then store (store nearest the prompt)"),
                       (4, "Order: store, then log (log nearest the prompt)")):
        ax.text(0.8, ys[i] + 0.62, heading, fontsize=9.4, fontweight="bold", va="center", ha="left",
                bbox=dict(facecolor="white", edgecolor="none", pad=1.5), zorder=2)
    ax.set_yticks(ys)
    ax.set_yticklabels([a["build"] for a in arms], fontsize=9.2)
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(bottom, top + 0.65)
    ax.set_xlim(0, data["total_checks"])
    ax.set_xlabel(f"Checks passed, of {data['total_checks']}")
    _titles(ax, "Two separately stored cartridges in one prompt: tasks that need both APIs",
            "Qwen2.5-Coder-7B · 20 tasks / 80 checks · no weight updates · one greedy answer per task")
    handles = [plt.Line2D([], [], marker=m, ms=8.5, color=c, mec="white", mew=1.2, ls="none") for _, _, m, c, _ in series]
    ax.legend(handles, [s[1] for s in series], loc="upper center", bbox_to_anchor=(0.42, -0.1), ncol=3, fontsize=8.8)
    fig.text(0.5, 0.0,
             "“Behind prose”: encoded after 1,277 tokens of unrelated text that is then cut off. With no documents the model "
             f"passes {data['no_documents']}.\nMissing markers were not run. The bar was amended after the reference arms were "
             "scored and before any prose arm was (§21).",
             ha="center", va="top", fontsize=8, color=MUTED, linespacing=1.5)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    return _save(fig, "fig6_composition"), data


def main() -> None:
    rows = build_suite_rows()
    manifest: dict = {"suite_rows": rows, "figures": {}}
    manifest["figures"]["fig1_suite_leaderboard"] = fig1_leaderboard(rows)
    manifest["figures"]["fig2_ablation_decomposition"] = fig2_decomposition(rows)
    fig3_paths, fig3_data = fig3_bwt_and_families()
    manifest["figures"]["fig3_gate_bwt"] = fig3_paths
    manifest.update(fig3_data)
    fig4_paths, fig4_data = fig4_realworld()
    manifest["figures"]["fig4_realworld"] = fig4_paths
    manifest["realworld"] = fig4_data
    manifest["figures"]["fig5_7b_mechanisms"], manifest["mechanisms_7b"] = fig5_mechanisms()
    manifest["figures"]["fig6_composition"], manifest["composition_7b"] = fig6_composition()
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({k: v for k, v in manifest["figures"].items()}, indent=2))


if __name__ == "__main__":
    main()
