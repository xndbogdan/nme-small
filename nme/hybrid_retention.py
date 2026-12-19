"""Audited general-capability retention evaluation for hybrid LLM adapters.

The legacy 12-item Q&A "retention" loss was both used as replay training data
and scored with completion NLL on terse targets, so it mostly measured style
alignment and fell sharply during tiny coding runs.  This module provides:

  * a 48-item never-trained multiple-choice capability probe (4 domains) scored
    by teacher-forced completion NLL of the four answer letters (accuracy,
    correct-option NLL, margin, per-domain breakdown);
  * a disjoint 12-item held-out open-ended Q&A style probe;
  * the legacy 12-item replay-bank NLL reported separately for audit only.

Retention gating uses capability error rate (1 - accuracy) plus a guard on the
correct-option NLL; replay-bank loss is never used as the capability metric.
"""

from __future__ import annotations

from typing import Any, Iterable

import numpy as np
import torch
import torch.nn.functional as F

from nme.hybrid_continual import CapabilityItem

MC_SYSTEM_PROMPT = (
    "You are a careful Python and software engineering expert. "
    "Choose the single best answer."
)
LETTERS = ("A", "B", "C", "D")


def format_mc_prompt(backbone, item: CapabilityItem) -> str:
    options = "\n".join(
        f"{LETTERS[i]}. {option}" for i, option in enumerate(item.options)
    )
    content = (
        f"{item.question}\n\n{options}\n\n"
        "Answer with only one letter: A, B, C, or D."
    )
    messages = [
        {"role": "system", "content": MC_SYSTEM_PROMPT},
        {"role": "user", "content": content},
    ]
    return backbone.format_prompt(messages, add_generation_prompt=True)


def per_pair_token_nll(
    backbone,
    pairs: list[tuple[str, str]],
    *,
    batch_size: int = 4,
    max_length: int | None = None,
) -> list[float]:
    """Completion-only mean token NLL for each ``(prompt, completion)`` pair."""
    if not pairs:
        return []
    backbone.model.eval()
    out_losses: list[float] = []
    with torch.no_grad():
        for start in range(0, len(pairs), max(1, int(batch_size))):
            batch_pairs = pairs[start:start + int(batch_size)]
            batch = backbone.collate_pairs(batch_pairs, max_length=max_length)
            routed = getattr(backbone, "routed", None)
            if routed is None:
                logits = backbone.model(**batch).logits
            else:
                with routed([p for p, _c in batch_pairs]):
                    logits = backbone.model(**batch).logits
            labels = batch["labels"][:, 1:].clone()
            shift_logits = logits[:, :-1, :].float()
            token_losses = F.cross_entropy(
                shift_logits.reshape(-1, shift_logits.shape[-1]),
                labels.reshape(-1),
                ignore_index=-100,
                reduction="none",
            ).view(labels.shape)
            for row in range(labels.shape[0]):
                mask = labels[row] != -100
                n_tokens = int(mask.sum().item())
                if n_tokens <= 0:
                    out_losses.append(float("nan"))
                else:
                    out_losses.append(
                        float(token_losses[row][mask].mean().detach().cpu())
                    )
    return out_losses


def select_mc_choice(option_losses: Iterable[float]) -> int:
    """Return the index of the lowest-NLL option (ties -> earliest)."""
    arr = np.asarray(list(option_losses), dtype=np.float64)
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        return -1
    return int(np.argmin(arr))


def evaluate_retention(
    backbone,
    capability_items: list[CapabilityItem],
    replay_pairs: list[tuple[str, str]],
    heldout_qa_pairs: list[tuple[str, str]],
    *,
    max_length: int = 512,
    batch_size: int = 4,
) -> dict[str, Any]:
    """Evaluate capability MC accuracy/NLL plus audit-only style losses."""
    mc_pairs: list[tuple[str, str]] = []
    for item in capability_items:
        prompt = format_mc_prompt(backbone, item)
        for letter in LETTERS:
            mc_pairs.append((prompt, letter))
    losses = per_pair_token_nll(
        backbone, mc_pairs, batch_size=batch_size, max_length=max_length
    )
    records: list[dict[str, Any]] = []
    for idx, item in enumerate(capability_items):
        option_losses = losses[idx * 4:(idx + 1) * 4]
        choice = select_mc_choice(option_losses)
        correct = choice == int(item.answer_index)
        answer_loss = float(option_losses[int(item.answer_index)]) if len(option_losses) == 4 else float("nan")
        wrong = [l for j, l in enumerate(option_losses) if j != int(item.answer_index)]
        best_wrong = min(wrong) if wrong else float("nan")
        records.append(
            {
                "item_id": item.item_id,
                "domain": item.domain,
                "correct": bool(correct),
                "choice": int(choice),
                "answer_index": int(item.answer_index),
                "correct_nll": answer_loss,
                "margin": float(best_wrong - answer_loss) if len(option_losses) == 4 else float("nan"),
            }
        )
    total = len(records)
    n_correct = sum(1 for r in records if r["correct"])
    accuracy = float(n_correct / total) if total else 0.0
    domains = sorted({r["domain"] for r in records})
    by_domain: dict[str, dict[str, Any]] = {}
    for domain in domains:
        subset = [r for r in records if r["domain"] == domain]
        by_domain[domain] = {
            "correct": int(sum(1 for r in subset if r["correct"])),
            "total": int(len(subset)),
            "accuracy": float(np.mean([1.0 if r["correct"] else 0.0 for r in subset])),
            "correct_nll": float(np.mean([r["correct_nll"] for r in subset])),
        }
    replay_loss = float(
        backbone.score_examples(
            replay_pairs, batch_size=batch_size, max_length=max_length
        )["loss"]
    ) if replay_pairs else float("nan")
    heldout_loss = float(
        backbone.score_examples(
            heldout_qa_pairs, batch_size=batch_size, max_length=max_length
        )["loss"]
    ) if heldout_qa_pairs else float("nan")
    return {
        "capability_accuracy": accuracy,
        "capability_error": float(1.0 - accuracy),
        "capability_correct": int(n_correct),
        "capability_total": int(total),
        "capability_correct_nll": float(np.mean([r["correct_nll"] for r in records])) if records else float("nan"),
        "capability_margin": float(np.mean([r["margin"] for r in records])) if records else float("nan"),
        "capability_by_domain": by_domain,
        "replay_qa_loss": replay_loss,
        "legacy_retention_loss": replay_loss,
        "heldout_qa_loss": heldout_loss,
        "trained_on_capability_probe": False,
        "mc_records": records,
    }


def retention_fingerprint(metrics: dict[str, Any]) -> dict[str, Any]:
    """Compact subset for history/log entries (drop per-item records)."""
    keep = (
        "capability_accuracy",
        "capability_error",
        "capability_correct",
        "capability_total",
        "capability_correct_nll",
        "capability_margin",
        "capability_by_domain",
        "replay_qa_loss",
        "legacy_retention_loss",
        "heldout_qa_loss",
        "trained_on_capability_probe",
    )
    return {k: metrics[k] for k in keep if k in metrics}
