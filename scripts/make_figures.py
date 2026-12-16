#!/usr/bin/env python3
"""Generate publication-style charts from committed result summaries.

Reads only the committed JSON artifacts under ``results/`` (no GPU, no model)
and writes PNG + SVG figures plus a small manifest to ``figures/``.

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
V78 = _load("results/repo_api/qwen25_coder_14b/summary.json")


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
    fr78 = V78["frozen_locked"]
    nme78 = V78["nme"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 5.0))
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

    _clean_axis(ax2)
    labs = ["Frozen v0", "NME v1 (adapted)"]
    pass_vals = [fr78["summary"]["task_pass_rate"] * 100, nme78["summary"]["task_pass_rate"] * 100]
    check_vals = [fr78["summary"]["test_check_pass_rate"] * 100, nme78["summary"]["test_check_pass_rate"] * 100]
    x2 = [0, 1]
    b1 = ax2.bar([v - 0.17 for v in x2], pass_vals, width=0.32, color=PURPLE, label="Locked pass rate")
    b2 = ax2.bar([v + 0.17 for v in x2], check_vals, width=0.32, color=GREEN, label="Locked checks passed")
    for b, note in zip(b1, ["0/6 tasks", "2/6 tasks"]):
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.8, f"{b.get_height():.1f}%\n{note}",
                 ha="center", va="bottom", fontsize=8.4)
    for b, note in zip(b2, ["3/24 checks", "8/24 checks"]):
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.8, f"{b.get_height():.1f}%\n{note}",
                 ha="center", va="bottom", fontsize=8.4)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(labs)
    ax2.set_ylim(0, 46)
    ax2.set_yticks([0, 10, 20, 30, 40])
    ax2.set_ylabel("Percent of locked tasks / checks")
    _titles(ax2, "(b) repo-API adaptation: frozen vs NME v1",
            "6 locked tasks / 24 hidden checks · cap 46/48 NLL .064 → 47/48 .025")
    ax2.legend(loc="upper left", fontsize=8.0, ncol=1)
    gate_note = (
        "Gate trace — Stage A: tune 0 rejected (dev checks 5/8 → 5/8); tune 1 promoted v1 (dev 5/8 → 8/8,\n"
        "probation 1/4 → 4/4; pooled promotion Δ +.500 [+.250,+.750]). Stage B: tune 0 new dev 0/8 → 8/8 but\n"
        "old dev 8/8 → 5/8 (edit rejected, old_stage:mean_regression); tune 1 new dev 0/8 → 0/8 (rejected).\n"
        "Locked NME v1 − frozen v0: pass +.333 [0.000,+.667] · score +.208 [−.083,+.500] · checks +.208 [0.000,+.417].\n"
        "Totals: 4 tune attempts · 3 edit rejections · 1 promotion (1 promotion attempt) · 0 rollbacks."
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
            "frozen": {"pass": fr78["summary"]["task_pass_rate"], "checks": fr78["summary"]["test_check_pass_rate"],
                       "passed_checks": fr78["summary"]["passed_checks"], "total_checks": fr78["summary"]["total_checks"]},
            "nme_v1": {"pass": nme78["summary"]["task_pass_rate"], "checks": nme78["summary"]["test_check_pass_rate"],
                       "passed_checks": nme78["summary"]["passed_checks"], "total_checks": nme78["summary"]["total_checks"]},
        },
    }
    return _save(fig, "fig4_realworld"), manifest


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
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({k: v for k, v in manifest["figures"].items()}, indent=2))


if __name__ == "__main__":
    main()
