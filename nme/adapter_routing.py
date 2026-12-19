"""Lexical prompt router for per-stage adapter blocks (``stage_isolation="route"``).

Each stage's LoRA block is trained on the frozen base, and at inference a
prompt switches on only the blocks of the stage the router assigns it to.  The
router is a nearest-centroid TF-IDF classifier over identifier tokens.  Its
classes are the stages that have logged sleep episodes (keys: those episodes'
prompts, i.e. the training prompts of the stage) plus ``GENERAL`` (keys: the
general distillation and QA replay prompts), which routes to the frozen base.
It never sees a held-out prompt (dev, probation, locked, coding probe), so its
decisions on those are a real test of routing, not a lookup.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from typing import Mapping, Sequence

GENERAL = "general"
_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def route_tokens(text: str) -> list[str]:
    """Lower-cased identifiers, plus the parts of snake_case identifiers."""
    out: list[str] = []
    for tok in _IDENT.findall(str(text)):
        low = tok.lower()
        out.append(low)
        parts = [p for p in low.split("_") if p]
        if len(parts) > 1:
            out.extend(parts)
    return out


def _normalise(vec: dict[str, float]) -> dict[str, float]:
    norm = math.sqrt(sum(v * v for v in vec.values()))
    if norm <= 0.0:
        return {}
    return {t: v / norm for t, v in vec.items()}


class LexicalStageRouter:
    """Nearest-centroid TF-IDF classifier: ``route(prompt) -> class label``.

    ``keys`` maps a class label (``"0"``, ``"1"``, ..., or ``GENERAL``) to the
    texts that define it; classes without texts are dropped.  Term weights are
    ``(1 + log tf) * idf`` with a smoothed idf over all key texts; a class
    centroid is the normalised mean of its normalised key vectors; a prompt
    goes to the class with the highest cosine.  A prompt that matches no
    class (no known term, or zero cosine everywhere) goes to ``GENERAL``, the
    frozen base, whether or not that class has keys.  Ties go to the class
    that sorts first, so routing is deterministic.
    """

    def __init__(self, keys: Mapping[str, Sequence[str]]):
        self.keys: dict[str, list[str]] = {
            str(label): [str(t) for t in texts]
            for label, texts in sorted(keys.items(), key=lambda kv: str(kv[0]))
            if texts
        }
        if not self.keys:
            raise ValueError("router needs at least one class with key texts")
        docs = [
            (label, Counter(route_tokens(text)))
            for label, texts in self.keys.items()
            for text in texts
        ]
        df: Counter[str] = Counter()
        for _label, counts in docs:
            df.update(set(counts))
        n_docs = len(docs)
        self.idf = {t: math.log((1.0 + n_docs) / (1.0 + n)) + 1.0 for t, n in df.items()}
        sums: dict[str, dict[str, float]] = {label: {} for label in self.keys}
        for label, counts in docs:
            for t, v in self._vector(counts).items():
                sums[label][t] = sums[label].get(t, 0.0) + v
        self.centroids = {label: _normalise(vec) for label, vec in sums.items()}

    @property
    def labels(self) -> list[str]:
        return list(self.keys)

    def _vector(self, counts: Mapping[str, int]) -> dict[str, float]:
        return _normalise(
            {
                t: (1.0 + math.log(float(n))) * self.idf[t]
                for t, n in counts.items()
                if t in self.idf and n > 0
            }
        )

    def scores(self, text: str) -> dict[str, float]:
        vec = self._vector(Counter(route_tokens(text)))
        return {
            label: float(sum(w * cen.get(t, 0.0) for t, w in vec.items()))
            for label, cen in self.centroids.items()
        }

    def route(self, text: str) -> str:
        scores = self.scores(text)
        best = max(scores.values())
        if best <= 0.0:
            return GENERAL
        return next(label for label in self.labels if scores[label] == best)

    def fingerprint(self) -> str:
        h = hashlib.sha256()
        for label, texts in self.keys.items():
            h.update(label.encode("utf-8") + b"\0")
            for text in texts:
                h.update(hashlib.sha256(text.encode("utf-8")).digest())
        return h.hexdigest()[:16]

    def describe(self) -> dict:
        return {
            "classes": {label: len(texts) for label, texts in self.keys.items()},
            "n_terms": int(len(self.idf)),
            "fingerprint": self.fingerprint(),
        }
