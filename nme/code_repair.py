"""Unit-tested code-diff hybrid benchmark: Python expression repair.

A repair task is a distribution of small Python functions

    f(x, y) = (x op1 c1) op2 (y op3 c2)

with one marked operator replaced by a buggy operator. Two candidate patches
replace the marked operator with one of two operators; exactly one is correct.
Each instance carries three visible unit tests (used to build features and the
binary label) and hidden unit tests used only by the verifier. Verification
compiles the patched Python expression and executes it on the hidden tests.

Source tasks use small constants and the ``+`` / ``-`` operator pair. Target
tasks are shifted to the ``*`` / ``-`` pair with larger constants (3..7), so the
frozen backbone's source-trained head must be adapted. The plastic adapter is
the same linear + rank-r tanh bottleneck family as the physics adapter
(``nme/physics_adapter.py``), trained with BCE on frozen backbone features.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

OPS = ("+", "-", "*")
OP_INDEX = {op: i for i, op in enumerate(OPS)}
CODE_FEATURE_DIM = 32
CODE_ACTIONS = (
    "tune",
    "rank_up",
    "rank_down",
    "l2_up",
    "l2_down",
    "freeze_linear",
    "sleep",
    "stop",
)
CODE_MAX_ACTIONS = len(CODE_ACTIONS)

CODE_FEATURE_NAMES = (
    "op1_plus", "op1_minus", "op1_mul",
    "op2_plus", "op2_minus", "op2_mul",
    "op3_plus", "op3_minus", "op3_mul",
    "marked_0", "marked_1", "marked_2",
    "c1_scaled", "c2_scaled",
    "cand0_plus", "cand0_minus", "cand0_mul",
    "cand1_plus", "cand1_minus", "cand1_mul",
    "vis_x0", "vis_y0", "vis_x1", "vis_y1", "vis_x2", "vis_y2",
    "vis_out0", "vis_out1", "vis_out2",
    "buggy_out0", "buggy_out1", "buggy_out2",
)
assert len(CODE_FEATURE_NAMES) == CODE_FEATURE_DIM


def _sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.clip(np.asarray(z, dtype=np.float64), -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-z))


def _bce(logits: np.ndarray, y: np.ndarray) -> float:
    p = _sigmoid(logits)
    eps = 1e-12
    p = np.clip(p, eps, 1.0 - eps)
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))


def eval_expression(ops, consts, x: int, y: int) -> int:
    """Execute the generated expression with Python semantics (used to label tests)."""
    op1, op2, op3 = ops
    c1, c2 = consts
    expr = f"(x {op1} {c1}) {op2} (y {op3} {c2})"
    fn = eval(f"lambda x, y: {expr}", {"__builtins__": {}}, {})
    return int(fn(int(x), int(y)))


def verify_patch(instance: "RepairInstance", choice: int) -> bool:
    """Unit-test verifier: compile the patched expression and run hidden tests."""
    ops = list(instance.buggy_ops)
    ops[instance.marked] = instance.order[int(choice)]
    op1, op2, op3 = ops
    c1, c2 = instance.consts
    expr = f"(x {op1} {c1}) {op2} (y {op3} {c2})"
    try:
        fn = eval(f"lambda x, y: {expr}", {"__builtins__": {}}, {})
    except Exception:
        return False
    for x, y, expected in instance.hidden_tests:
        try:
            if int(fn(int(x), int(y))) != int(expected):
                return False
        except Exception:
            return False
    return True


@dataclass
class RepairInstance:
    features: np.ndarray
    label: float  # 1.0 if candidate 0 is correct, else 0.0
    marked: int
    buggy_ops: tuple[str, str, str]
    consts: tuple[int, int]
    order: tuple[str, str]
    hidden_tests: list[tuple[int, int, int]] = field(repr=False)


@dataclass
class CodeRepairTask:
    ops_pool: tuple[str, str]
    const_range: tuple[int, int]
    train: list[RepairInstance]
    val: list[RepairInstance]
    test: list[RepairInstance]

    @property
    def input_dim(self) -> int:
        return CODE_FEATURE_DIM


def make_instance(
    rng: np.random.Generator,
    pool: tuple[str, str],
    const_range: tuple[int, int],
    *,
    input_range: tuple[int, int] = (-2, 2),
    n_visible: int = 3,
    n_hidden: int = 8,
) -> RepairInstance:
    if len(pool) != 2:
        raise ValueError("pool must contain exactly two operators")
    ops = [pool[int(rng.integers(2))] for _ in range(3)]
    consts = [int(rng.integers(const_range[0], const_range[1] + 1)) for _ in range(2)]
    marked = int(rng.integers(3))
    correct_op = ops[marked]
    wrong_op = pool[1 - pool.index(correct_op)]
    buggy_ops = list(ops)
    buggy_ops[marked] = wrong_op
    order = (
        (correct_op, wrong_op) if rng.random() < 0.5 else (wrong_op, correct_op)
    )
    label = 1.0 if order[0] == correct_op else 0.0
    vis = []
    for _ in range(int(n_visible)):
        x = int(rng.integers(input_range[0], input_range[1] + 1))
        y = int(rng.integers(input_range[0], input_range[1] + 1))
        vis.append((x, y, eval_expression(ops, consts, x, y)))
    hidden = []
    for _ in range(int(n_hidden)):
        x = int(rng.integers(input_range[0] - 1, input_range[1] + 2))
        y = int(rng.integers(input_range[0] - 1, input_range[1] + 2))
        hidden.append((x, y, eval_expression(ops, consts, x, y)))
    f = np.zeros(CODE_FEATURE_DIM, dtype=np.float64)
    for j, op in enumerate(buggy_ops):
        f[j * 3 + OP_INDEX[op]] = 1.0
    f[9 + marked] = 1.0
    f[12] = consts[0] / 5.0
    f[13] = consts[1] / 5.0
    for k, op in enumerate(order):
        f[14 + k * 3 + OP_INDEX[op]] = 1.0
    for j, (x, y, out) in enumerate(vis):
        f[20 + j * 2] = x / 5.0
        f[21 + j * 2] = y / 5.0
        f[26 + j] = out / 50.0
        f[29 + j] = eval_expression(buggy_ops, consts, x, y) / 50.0
    return RepairInstance(
        features=f,
        label=float(label),
        marked=marked,
        buggy_ops=(buggy_ops[0], buggy_ops[1], buggy_ops[2]),
        consts=(consts[0], consts[1]),
        order=(order[0], order[1]),
        hidden_tests=hidden,
    )


def make_code_repair_task(
    rng: np.random.Generator,
    *,
    ops_pool: tuple[str, str] = ("+", "-"),
    const_range: tuple[int, int] = (1, 3),
    n_train: int = 64,
    n_val: int = 16,
    n_test: int = 24,
    input_range: tuple[int, int] = (-2, 2),
    n_visible: int = 3,
    n_hidden: int = 8,
) -> CodeRepairTask:
    def split(n: int) -> list[RepairInstance]:
        return [
            make_instance(
                rng, ops_pool, const_range, input_range=input_range,
                n_visible=n_visible, n_hidden=n_hidden,
            )
            for _ in range(int(n))
        ]

    return CodeRepairTask(
        ops_pool=ops_pool, const_range=const_range,
        train=split(n_train), val=split(n_val), test=split(n_test),
    )


def task_arrays(task: CodeRepairTask, split: str) -> tuple[np.ndarray, np.ndarray]:
    rows: list[RepairInstance] = getattr(task, split)
    X = np.stack([r.features for r in rows], axis=0)
    y = np.array([r.label for r in rows], dtype=np.float64)
    return X, y


def task_verifier_metrics(
    task: CodeRepairTask, choices: np.ndarray
) -> dict:
    rows = task.test
    if len(choices) != len(rows):
        raise ValueError("choices length mismatch")
    passes = [verify_patch(inst, int(choice)) for inst, choice in zip(rows, choices)]
    labels = np.array([r.label for r in rows], dtype=np.float64)
    correct_choice0 = choices == 0
    label_acc = float(np.mean(correct_choice0 == (labels >= 0.5)))
    return {
        "pass_rate": float(np.mean(passes)),
        "label_accuracy": label_acc,
        "mean_failures": 1.0 - float(np.mean(passes)),
    }


@dataclass
class CodeRepairBackbone:
    W: np.ndarray  # (width, 32)
    b: np.ndarray
    head_w: np.ndarray
    head_b: np.ndarray
    width: int

    def transform(self, F: np.ndarray) -> np.ndarray:
        return np.tanh(F @ self.W.T + self.b)

    def save(self, path) -> None:
        np.savez(path, W=self.W, b=self.b, head_w=self.head_w, head_b=self.head_b)

    @classmethod
    def load(cls, path) -> "CodeRepairBackbone":
        data = np.load(path)
        W = np.array(data["W"], dtype=np.float64)
        return cls(
            W=W, b=np.array(data["b"], dtype=np.float64),
            head_w=np.array(data["head_w"], dtype=np.float64),
            head_b=np.array(data["head_b"], dtype=np.float64),
            width=int(W.shape[0]),
        )

    def make_adapter(
        self, rng: np.random.Generator, *,
        max_rank: int = 4, initial_rank: int = 0,
        l2: float = 1e-4, l2_min: float = 1e-6, l2_max: float = 1e-2,
        lr_scale: float = 1.0,
    ) -> "BinaryBottleneckAdapter":
        adapter = BinaryBottleneckAdapter(
            rng, input_dim=self.width, max_rank=max_rank,
            w_lin=self.head_w.copy(), b0=self.head_b.copy(),
            l2=l2, l2_min=l2_min, l2_max=l2_max, lr_scale=lr_scale,
        )
        if initial_rank > 0:
            adapter.add_rank(initial_rank, rng)
        return adapter


def pretrain_code_backbone(
    *,
    width: int = 32,
    steps: int = 400,
    lr: float = 0.01,
    seed: int = 0,
    n_tasks: int = 40,
    task_seed: int = 12_345,
    n_train: int = 64,
    n_val: int = 16,
    n_test: int = 24,
    log_every: int = 100,
    verbose: bool = False,
) -> tuple[CodeRepairBackbone, list[CodeRepairTask], dict]:
    rng_tasks = np.random.default_rng(int(task_seed))
    source_tasks = [
        make_code_repair_task(
            rng_tasks, ops_pool=("+", "-"), const_range=(1, 3),
            n_train=n_train, n_val=n_val, n_test=n_test,
        )
        for _ in range(int(n_tasks))
    ]
    xs, ys = [], []
    for task in source_tasks:
        X, y = task_arrays(task, "train")
        xs.append(X)
        ys.append(y)
    X = np.concatenate(xs, axis=0)
    y = np.concatenate(ys, axis=0)
    rng = np.random.default_rng(int(seed))
    W = rng.normal(0.0, 1.0 / np.sqrt(CODE_FEATURE_DIM), size=(int(width), CODE_FEATURE_DIM))
    b = rng.normal(0.0, 0.1, size=int(width))
    w = rng.normal(0.0, 0.05, size=int(width))
    c = np.zeros(1, dtype=np.float64)
    params = [W, b, w, c]
    ms = [np.zeros_like(p) for p in params]
    vs = [np.zeros_like(p) for p in params]
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    history: dict = {"loss": []}
    t = 0
    for step in range(int(steps)):
        A = np.tanh(X @ W.T + b)
        logits = A @ w + c[0]
        p = _sigmoid(logits)
        dl = (p - y) / len(y)
        g_w = A.T @ dl
        g_c = np.array([dl.sum()])
        dA = np.outer(dl, w)
        dZ = dA * (1.0 - A * A)
        g_W = dZ.T @ X
        g_b = dZ.sum(axis=0)
        t += 1
        for pi, (param, grad) in enumerate(zip(params, [g_W, g_b, g_w, g_c])):
            ms[pi] *= beta1
            ms[pi] += (1.0 - beta1) * grad
            vs[pi] *= beta2
            vs[pi] += (1.0 - beta2) * grad * grad
            mh = ms[pi] / (1.0 - beta1 ** t)
            vh = vs[pi] / (1.0 - beta2 ** t)
            param -= float(lr) * mh / (np.sqrt(vh) + eps)
        if (step + 1) % int(log_every) == 0 or step == 0 or step + 1 == int(steps):
            losses = []
            for task in source_tasks[: min(8, len(source_tasks))]:
                Xv, yv = task_arrays(task, "val")
                Av = np.tanh(Xv @ W.T + b)
                losses.append(_bce(Av @ w + c[0], yv))
            loss_val = float(np.mean(losses))
            history["loss"].append({"step": step + 1, "bce": loss_val})
            if verbose:
                print(f"code backbone step {step + 1}/{steps} val_bce {loss_val:.4f}", flush=True)
    backbone = CodeRepairBackbone(W=W, b=b, head_w=w, head_b=c, width=int(width))
    return backbone, source_tasks, history


@dataclass
class CodeAdapterSnapshot:
    w_lin: np.ndarray
    b0: np.ndarray
    A: np.ndarray
    b1: np.ndarray
    w_b: np.ndarray
    m_w_lin: np.ndarray
    v_w_lin: np.ndarray
    m_b0: np.ndarray
    v_b0: np.ndarray
    m_A: np.ndarray
    v_A: np.ndarray
    m_b1: np.ndarray
    v_b1: np.ndarray
    m_w_b: np.ndarray
    v_w_b: np.ndarray
    l2: float
    lr_scale: float
    freeze_linear: bool
    t: int


class BinaryBottleneckAdapter:
    """Linear logit + rank-r tanh bottleneck on frozen code-backbone features."""

    def __init__(
        self, rng: np.random.Generator, *, input_dim: int = 32,
        max_rank: int = 4, w_lin: np.ndarray | None = None,
        b0: np.ndarray | None = None, l2: float = 1e-4,
        l2_min: float = 1e-6, l2_max: float = 1e-2, lr_scale: float = 1.0,
    ):
        self.input_dim = int(input_dim)
        self.max_rank = int(max_rank)
        self.l2 = float(l2)
        self.l2_min = float(l2_min)
        self.l2_max = float(l2_max)
        self.lr_scale = float(lr_scale)
        self.freeze_linear = False
        self.w_lin = (
            np.asarray(w_lin, dtype=np.float64).copy()
            if w_lin is not None else rng.normal(0.0, 0.05, size=self.input_dim)
        )
        self.b0 = (
            np.asarray(b0, dtype=np.float64).copy()
            if b0 is not None else np.zeros(1, dtype=np.float64)
        )
        self.A = np.zeros((0, self.input_dim), dtype=np.float64)
        self.b1 = np.zeros(0, dtype=np.float64)
        self.w_b = np.zeros(0, dtype=np.float64)
        self._reset_optimizer()

    def _reset_optimizer(self) -> None:
        self.m_w_lin = np.zeros_like(self.w_lin)
        self.v_w_lin = np.zeros_like(self.w_lin)
        self.m_b0 = np.zeros_like(self.b0)
        self.v_b0 = np.zeros_like(self.b0)
        self.m_A = np.zeros_like(self.A)
        self.v_A = np.zeros_like(self.A)
        self.m_b1 = np.zeros_like(self.b1)
        self.v_b1 = np.zeros_like(self.b1)
        self.m_w_b = np.zeros_like(self.w_b)
        self.v_w_b = np.zeros_like(self.w_b)
        self.t = 0

    @property
    def rank(self) -> int:
        return int(self.A.shape[0])

    @property
    def n_params(self) -> int:
        return int(self.input_dim + 1 + self.rank * (self.input_dim + 2))

    def snapshot(self) -> CodeAdapterSnapshot:
        return CodeAdapterSnapshot(
            w_lin=self.w_lin.copy(), b0=self.b0.copy(),
            A=self.A.copy(), b1=self.b1.copy(), w_b=self.w_b.copy(),
            m_w_lin=self.m_w_lin.copy(), v_w_lin=self.v_w_lin.copy(),
            m_b0=self.m_b0.copy(), v_b0=self.v_b0.copy(),
            m_A=self.m_A.copy(), v_A=self.v_A.copy(),
            m_b1=self.m_b1.copy(), v_b1=self.v_b1.copy(),
            m_w_b=self.m_w_b.copy(), v_w_b=self.v_w_b.copy(),
            l2=float(self.l2), lr_scale=float(self.lr_scale),
            freeze_linear=bool(self.freeze_linear), t=int(self.t),
        )

    def restore(self, snap: CodeAdapterSnapshot) -> None:
        self.w_lin = snap.w_lin.copy()
        self.b0 = snap.b0.copy()
        self.A = snap.A.copy()
        self.b1 = snap.b1.copy()
        self.w_b = snap.w_b.copy()
        self.m_w_lin = snap.m_w_lin.copy()
        self.v_w_lin = snap.v_w_lin.copy()
        self.m_b0 = snap.m_b0.copy()
        self.v_b0 = snap.v_b0.copy()
        self.m_A = snap.m_A.copy()
        self.v_A = snap.v_A.copy()
        self.m_b1 = snap.m_b1.copy()
        self.v_b1 = snap.v_b1.copy()
        self.m_w_b = snap.m_w_b.copy()
        self.v_w_b = snap.v_w_b.copy()
        self.l2 = float(snap.l2)
        self.lr_scale = float(snap.lr_scale)
        self.freeze_linear = bool(snap.freeze_linear)
        self.t = int(snap.t)

    def _hidden(self, H: np.ndarray) -> np.ndarray | None:
        if self.rank == 0:
            return None
        return np.tanh(H @ self.A.T + self.b1)

    def logits(self, H: np.ndarray) -> np.ndarray:
        out = H @ self.w_lin + self.b0[0]
        B = self._hidden(H)
        if B is not None:
            out = out + B @ self.w_b
        return out

    def add_rank(self, k: int, rng: np.random.Generator, *, scale: float = 0.5) -> int:
        room = self.max_rank - self.rank
        k = max(0, min(int(k), room))
        if k == 0:
            return 0
        self.A = np.concatenate(
            [self.A, rng.normal(0.0, scale / np.sqrt(self.input_dim), size=(k, self.input_dim))],
            axis=0,
        )
        self.b1 = np.concatenate([self.b1, rng.normal(0.0, 0.1, size=k)])
        self.w_b = np.concatenate([self.w_b, np.zeros(k, dtype=np.float64)])
        self._reset_optimizer()
        return k

    def rank_importance(self, H: np.ndarray) -> np.ndarray:
        if self.rank == 0:
            return np.zeros(0, dtype=np.float64)
        B = self._hidden(H)
        return np.abs(self.w_b) * np.mean(np.abs(B), axis=0)

    def prune_rank(self, k: int, H: np.ndarray) -> int:
        r = self.rank
        if r == 0 or k <= 0:
            return 0
        k = min(int(k), r)
        remove = np.argsort(self.rank_importance(H), kind="mergesort")[:k]
        keep = np.ones(r, dtype=bool)
        keep[remove] = False
        self.A = self.A[keep]
        self.b1 = self.b1[keep]
        self.w_b = self.w_b[keep]
        self._reset_optimizer()
        return int(k)

    def _adam(self, param, grad, m, v, lr: float) -> None:
        b1, b2, eps = 0.9, 0.999, 1e-8
        m *= b1
        m += (1.0 - b1) * grad
        v *= b2
        v += (1.0 - b2) * grad * grad
        mh = m / (1.0 - b1 ** self.t)
        vh = v / (1.0 - b2 ** self.t)
        param -= lr * mh / (np.sqrt(vh) + eps)

    def train_steps(
        self, H: np.ndarray, y: np.ndarray, steps: int, *,
        lr: float = 0.03, clip_norm: float = 5.0,
    ) -> float:
        y = np.asarray(y, dtype=np.float64).reshape(-1)
        n = len(y)
        if self.rank == 0 and self.freeze_linear:
            return _bce(self.logits(H), y)
        loss = float("nan")
        for _ in range(int(steps)):
            Z = H @ self.A.T + self.b1 if self.rank > 0 else None
            B = np.tanh(Z) if Z is not None else None
            logits = H @ self.w_lin + self.b0[0]
            if B is not None:
                logits = logits + B @ self.w_b
            p = _sigmoid(logits)
            loss = _bce(logits, y)
            dl = (p - y) / n
            g_w = H.T @ dl + self.l2 * self.w_lin
            g_b0 = np.array([dl.sum()])
            if self.freeze_linear:
                g_w = np.zeros_like(self.w_lin)
                g_b0 = np.zeros_like(self.b0)
            if self.rank > 0:
                g_wb = B.T @ dl + self.l2 * self.w_b
                dB = np.outer(dl, self.w_b)
                dZ = dB * (1.0 - B * B)
                g_A = dZ.T @ H + self.l2 * self.A
                g_b1 = dZ.sum(axis=0)
            else:
                g_wb = np.zeros_like(self.w_b)
                g_A = np.zeros_like(self.A)
                g_b1 = np.zeros_like(self.b1)
            norm = float(np.sqrt(
                np.sum(g_w ** 2) + np.sum(g_b0 ** 2) + np.sum(g_A ** 2)
                + np.sum(g_b1 ** 2) + np.sum(g_wb ** 2)
            ))
            if norm > clip_norm and norm > 0:
                s = clip_norm / norm
                g_w *= s; g_b0 *= s; g_A *= s; g_b1 *= s; g_wb *= s
            self.t += 1
            self._adam(self.w_lin, g_w, self.m_w_lin, self.v_w_lin, lr)
            self._adam(self.b0, g_b0, self.m_b0, self.v_b0, lr)
            if self.rank > 0:
                self._adam(self.A, g_A, self.m_A, self.v_A, lr)
                self._adam(self.b1, g_b1, self.m_b1, self.v_b1, lr)
                self._adam(self.w_b, g_wb, self.m_w_b, self.v_w_b, lr)
        return loss


def adapter_logits(adapter: BinaryBottleneckAdapter, backbone: CodeRepairBackbone, X: np.ndarray) -> np.ndarray:
    return adapter.logits(backbone.transform(X))


def adapter_bce(adapter: BinaryBottleneckAdapter, backbone: CodeRepairBackbone, task: CodeRepairTask, split: str) -> float:
    X, y = task_arrays(task, split)
    return _bce(adapter_logits(adapter, backbone, X), y)


def adapter_val_accuracy(adapter: BinaryBottleneckAdapter, backbone: CodeRepairBackbone, task: CodeRepairTask) -> float:
    X, y = task_arrays(task, "val")
    logits = adapter_logits(adapter, backbone, X)
    return float(np.mean((logits >= 0.0) == (y >= 0.5)))


def adapter_test_metrics(adapter: BinaryBottleneckAdapter, backbone: CodeRepairBackbone, task: CodeRepairTask) -> dict:
    X, _y = task_arrays(task, "test")
    logits = adapter_logits(adapter, backbone, X)
    choices = np.where(logits >= 0.0, 0, 1)
    return task_verifier_metrics(task, choices)


@dataclass(frozen=True)
class CodeAdapterConfig:
    horizon: int = 8
    train_steps: int = 60
    lr: float = 0.03
    max_rank: int = 4
    initial_rank: int = 0
    l2: float = 1e-4
    l2_min: float = 1e-6
    l2_max: float = 1e-2
    action_cost: float = 0.01
    rank_cost: float = 0.01
    sleep_cost: float = 0.02
    sleep_retrain_steps: int = 30
    reward_scale: float = 10.0
    reward_clip: float = 2.5


@dataclass
class CodeStepOutcome:
    reward: float
    improved: bool
    bce_before: float
    bce_after: float
    rank_before: int
    rank_after: int
    l2_before: float
    l2_after: float
    freeze_before: bool
    freeze_after: bool
    added_ranks: int
    pruned_ranks: int
    cost: float


def code_state_features(
    adapter: BinaryBottleneckAdapter, backbone: CodeRepairBackbone,
    task: CodeRepairTask, step: int, cfg: CodeAdapterConfig,
    best_val_bce: float, initial_val_bce: float, steps_since_improve: int,
) -> np.ndarray:
    Xtr, ytr = task_arrays(task, "train")
    Htr = backbone.transform(Xtr)
    train_bce = _bce(adapter.logits(Htr), ytr)
    val_bce = adapter_bce(adapter, backbone, task, "val")
    rel_gain = (initial_val_bce - val_bce) / (initial_val_bce + 1e-8)
    if adapter.rank > 0:
        Xv, _ = task_arrays(task, "val")
        B = adapter._hidden(backbone.transform(Xv))
        dead = float(np.mean(np.mean(np.abs(B), axis=0) < 0.05))
    else:
        dead = 1.0
    l2_norm = float(np.clip(
        (np.log10(adapter.l2 + 1e-12) - np.log10(cfg.l2_min))
        / max(1e-9, np.log10(cfg.l2_max / cfg.l2_min)), 0.0, 1.0,
    ))
    weight_norm = float(np.sqrt(np.sum(adapter.w_lin ** 2) + np.sum(adapter.w_b ** 2) + np.sum(adapter.A ** 2)))
    return np.array([
        adapter.rank / max(1, cfg.max_rank),
        step / cfg.horizon,
        np.log10(train_bce + 1e-8) / 4.0,
        np.log10(val_bce + 1e-8) / 4.0,
        float(np.clip(rel_gain, 0.0, 1.0)),
        float(min(1.0, max(0.0, np.log10((val_bce + 1e-8) / (best_val_bce + 1e-8))))),
        min(1.0, steps_since_improve / max(1, cfg.horizon)),
        float(np.clip(rel_gain / max(1, step) * 4.0, 0.0, 1.0)),
        float(np.clip(np.log2(max(1e-9, adapter.lr_scale)) / 2.0, -1.0, 1.0)),
        l2_norm,
        1.0 if adapter.freeze_linear else 0.0,
        dead,
        float(min(1.0, weight_norm / 5.0)),
        1.0 if adapter.rank > 0 else 0.0,
    ], dtype=np.float64)


def apply_code_adapter_edit(
    adapter: BinaryBottleneckAdapter, backbone: CodeRepairBackbone,
    task: CodeRepairTask, action: int, rng: np.random.Generator,
    cfg: CodeAdapterConfig, prev_val_bce: float,
) -> CodeStepOutcome:
    snap = adapter.snapshot()
    rank_before = adapter.rank
    l2_before = float(adapter.l2)
    freeze_before = bool(adapter.freeze_linear)
    name = CODE_ACTIONS[int(action)]
    if name == "stop":
        raise ValueError("stop is handled by the episode loop")
    added = 0
    pruned = 0
    Xtr, ytr = task_arrays(task, "train")
    Htr = backbone.transform(Xtr)
    no_train = False
    if name == "rank_up":
        added = adapter.add_rank(1, rng)
    elif name == "rank_down":
        if adapter.rank > 0:
            pruned = adapter.prune_rank(1, Htr)
        else:
            no_train = True
    elif name == "l2_up":
        adapter.l2 = float(min(cfg.l2_max, adapter.l2 * 2.0))
    elif name == "l2_down":
        adapter.l2 = float(max(cfg.l2_min, adapter.l2 * 0.5))
    elif name == "freeze_linear":
        adapter.freeze_linear = not adapter.freeze_linear
        if adapter.rank == 0 and adapter.freeze_linear:
            no_train = True
    elif name == "sleep":
        if adapter.rank > 0:
            pruned = adapter.prune_rank(1, Htr)
        else:
            no_train = True
    if not no_train:
        steps = cfg.sleep_retrain_steps if name == "sleep" else cfg.train_steps
        lr_eff = cfg.lr * adapter.lr_scale * (0.5 if name == "sleep" else 1.0)
        adapter.train_steps(Htr, ytr, steps, lr=lr_eff)
    cand_bce = adapter_bce(adapter, backbone, task, "val")
    delta_u = prev_val_bce - cand_bce
    improved = bool(delta_u > 0.0)
    cost = cfg.action_cost + cfg.rank_cost * added + (cfg.sleep_cost if name == "sleep" else 0.0)
    reward = float(np.clip(cfg.reward_scale * delta_u, -cfg.reward_clip, cfg.reward_clip) - cost)
    if improved:
        return CodeStepOutcome(
            reward, True, prev_val_bce, cand_bce, rank_before, adapter.rank,
            l2_before, float(adapter.l2), freeze_before, bool(adapter.freeze_linear),
            added, pruned, cost,
        )
    adapter.restore(snap)
    return CodeStepOutcome(
        reward, False, prev_val_bce, prev_val_bce, rank_before, rank_before,
        l2_before, l2_before, freeze_before, freeze_before, added, pruned, cost,
    )


def run_code_adapter_episode(
    policy, task: CodeRepairTask, backbone: CodeRepairBackbone,
    cfg: CodeAdapterConfig, *, init_rng: np.random.Generator,
    action_rng: np.random.Generator, greedy: bool = True,
    record_trace: bool = False, evaluate_test: bool = True,
) -> dict:
    adapter = backbone.make_adapter(
        init_rng, max_rank=cfg.max_rank, initial_rank=cfg.initial_rank,
        l2=cfg.l2, l2_min=cfg.l2_min, l2_max=cfg.l2_max, lr_scale=1.0,
    )
    initial_val_bce = adapter_bce(adapter, backbone, task, "val")
    cur_bce = initial_val_bce
    best_bce = initial_val_bce
    steps_since = 0
    actions, rewards, costs, trace = [], [], [], []
    stop_step = None
    for step in range(cfg.horizon):
        f = code_state_features(adapter, backbone, task, step, cfg, best_bce, initial_val_bce, steps_since)
        a, _lp, _probs = policy.act(f, action_rng, greedy=greedy)
        a = int(a)
        if CODE_ACTIONS[a] == "stop":
            stop_step = step + 1
            actions.append(a); rewards.append(0.0); costs.append(0.0)
            if record_trace:
                trace.append({"step": step + 1, "action": "stop", "reward": 0.0, "cost": 0.0})
            break
        out = apply_code_adapter_edit(adapter, backbone, task, a, action_rng, cfg, cur_bce)
        if out.improved:
            cur_bce = out.bce_after; best_bce = min(best_bce, cur_bce); steps_since = 0
        else:
            steps_since += 1
        actions.append(a); rewards.append(out.reward); costs.append(out.cost)
        if record_trace:
            trace.append({
                "step": step + 1, "action": CODE_ACTIONS[a], "improved": out.improved,
                "reward": out.reward, "cost": out.cost,
                "bce_before": out.bce_before, "bce_after": out.bce_after,
                "rank_before": out.rank_before, "rank_after": out.rank_after,
                "l2_before": out.l2_before, "l2_after": out.l2_after,
                "freeze_before": out.freeze_before, "freeze_after": out.freeze_after,
                "added_ranks": out.added_ranks, "pruned_ranks": out.pruned_ranks,
            })
    result = {
        "actions": np.array(actions, dtype=np.int64),
        "rewards": np.array(rewards, dtype=np.float64),
        "costs": np.array(costs, dtype=np.float64),
        "val_bce": float(adapter_bce(adapter, backbone, task, "val")),
        "initial_val_bce": float(initial_val_bce),
        "val_accuracy": float(adapter_val_accuracy(adapter, backbone, task)),
        "rank": int(adapter.rank), "params": int(adapter.n_params),
        "steps": len(actions), "stop_step": stop_step,
        "cost": float(np.sum(costs)), "return": float(np.sum(rewards)),
        "trace": trace,
    }
    if evaluate_test:
        metrics = adapter_test_metrics(adapter, backbone, task)
        result["test_metrics"] = metrics
        result["test_pass_rate"] = metrics["pass_rate"]
        result["test_label_accuracy"] = metrics["label_accuracy"]
    return result


def run_code_adapter_episode_hindsight(
    task: CodeRepairTask, backbone: CodeRepairBackbone,
    cfg: CodeAdapterConfig, *, init_rng: np.random.Generator,
    allowed: tuple[int, ...] | None = None,
    evaluate_test: bool = True, record_trace: bool = False,
    candidate_seed: int = 9_500,
) -> dict:
    if allowed is None:
        allowed = tuple(range(CODE_MAX_ACTIONS - 1))
    adapter = backbone.make_adapter(
        init_rng, max_rank=cfg.max_rank, initial_rank=cfg.initial_rank,
        l2=cfg.l2, l2_min=cfg.l2_min, l2_max=cfg.l2_max, lr_scale=1.0,
    )
    initial_val_bce = adapter_bce(adapter, backbone, task, "val")
    cur_bce = initial_val_bce
    best_bce = initial_val_bce
    steps_since = 0
    actions, rewards, costs, trace = [], [], [], []
    stop_step = None
    for step in range(cfg.horizon):
        f = code_state_features(adapter, backbone, task, step, cfg, best_bce, initial_val_bce, steps_since)
        snap0 = adapter.snapshot()
        best = None
        best_reward = 0.0
        for a in allowed:
            adapter.restore(snap0)
            rng_a = np.random.default_rng(int(candidate_seed) + step * 100 + int(a))
            out = apply_code_adapter_edit(adapter, backbone, task, int(a), rng_a, cfg, cur_bce)
            post = adapter.snapshot()
            if out.reward > best_reward + 1e-12:
                best_reward = float(out.reward)
                best = (int(a), out, post)
        adapter.restore(snap0)
        if best is None:
            stop_step = step + 1
            actions.append(CODE_MAX_ACTIONS - 1); rewards.append(0.0); costs.append(0.0)
            if record_trace:
                trace.append({"step": step + 1, "action": "stop", "reward": 0.0, "cost": 0.0})
            break
        a, out, post = best
        adapter.restore(post)
        if out.improved:
            cur_bce = out.bce_after; best_bce = min(best_bce, cur_bce); steps_since = 0
        else:
            steps_since += 1
        actions.append(a); rewards.append(out.reward); costs.append(out.cost)
        if record_trace:
            trace.append({
                "step": step + 1, "action": CODE_ACTIONS[a], "improved": out.improved,
                "reward": out.reward, "cost": out.cost,
                "bce_before": out.bce_before, "bce_after": out.bce_after,
                "rank_before": out.rank_before, "rank_after": out.rank_after,
                "l2_before": out.l2_before, "l2_after": out.l2_after,
                "freeze_before": out.freeze_before, "freeze_after": out.freeze_after,
                "added_ranks": out.added_ranks, "pruned_ranks": out.pruned_ranks,
            })
    result = {
        "actions": np.array(actions, dtype=np.int64),
        "rewards": np.array(rewards, dtype=np.float64),
        "costs": np.array(costs, dtype=np.float64),
        "val_bce": float(adapter_bce(adapter, backbone, task, "val")),
        "initial_val_bce": float(initial_val_bce),
        "val_accuracy": float(adapter_val_accuracy(adapter, backbone, task)),
        "rank": int(adapter.rank), "params": int(adapter.n_params),
        "steps": len(actions), "stop_step": stop_step,
        "cost": float(np.sum(costs)), "return": float(np.sum(rewards)),
        "trace": trace,
    }
    if evaluate_test:
        metrics = adapter_test_metrics(adapter, backbone, task)
        result["test_metrics"] = metrics
        result["test_pass_rate"] = metrics["pass_rate"]
        result["test_label_accuracy"] = metrics["label_accuracy"]
    return result


class CodeAdapterFixedPolicy:
    def __init__(self, action_name: str):
        if action_name not in CODE_ACTIONS:
            raise ValueError(f"{action_name!r} not in {CODE_ACTIONS}")
        self.action = CODE_ACTIONS.index(action_name)
        self.n_actions = len(CODE_ACTIONS)
        self.name = f"always_{action_name}"

    def act(self, features, rng, *, greedy=False):
        p = np.zeros(CODE_MAX_ACTIONS)
        p[self.action] = 1.0
        return self.action, 0.0, p


def _summarize_code_rows(rows: list[dict], tasks: list[CodeRepairTask], evaluate_test: bool) -> dict:
    actions = np.concatenate([r["actions"] for r in rows]) if rows else np.array([], dtype=int)
    counts = np.bincount(actions, minlength=CODE_MAX_ACTIONS)
    total = max(1, int(counts.sum()))
    summary = {
        "n_tasks": len(tasks),
        "mean_val_bce": float(np.mean([r["val_bce"] for r in rows])),
        "mean_initial_val_bce": float(np.mean([r["initial_val_bce"] for r in rows])),
        "mean_val_accuracy": float(np.mean([r["val_accuracy"] for r in rows])),
        "mean_rank": float(np.mean([r["rank"] for r in rows])),
        "mean_params": float(np.mean([r["params"] for r in rows])),
        "mean_steps": float(np.mean([r["steps"] for r in rows])),
        "mean_cost": float(np.mean([r["cost"] for r in rows])),
        "mean_return": float(np.mean([r["return"] for r in rows])),
        "action_distribution": {
            CODE_ACTIONS[a]: float(counts[a] / total) for a in range(CODE_MAX_ACTIONS)
        },
    }
    if evaluate_test:
        summary.update({
            "mean_test_pass_rate": float(np.mean([r["test_pass_rate"] for r in rows])),
            "median_test_pass_rate": float(np.median([r["test_pass_rate"] for r in rows])),
            "mean_test_label_accuracy": float(np.mean([r["test_label_accuracy"] for r in rows])),
        })
    return summary


def evaluate_code_adapter_policy(
    policy, cfg: CodeAdapterConfig, backbone: CodeRepairBackbone,
    tasks: list[CodeRepairTask], *, greedy: bool = True, evaluate_test: bool = True,
) -> dict:
    rows = []
    for i, task in enumerate(tasks):
        rows.append(run_code_adapter_episode(
            policy, task, backbone, cfg,
            init_rng=np.random.default_rng(9_000 + i),
            action_rng=np.random.default_rng(9_500 + i),
            greedy=greedy, evaluate_test=evaluate_test,
        ))
    return _summarize_code_rows(rows, tasks, evaluate_test=evaluate_test)


def evaluate_code_hindsight(
    cfg: CodeAdapterConfig, backbone: CodeRepairBackbone,
    tasks: list[CodeRepairTask], *, allowed: tuple[int, ...] | None = None,
    evaluate_test: bool = True, action_seed: int = 9_500,
) -> dict:
    rows = []
    for i, task in enumerate(tasks):
        rows.append(run_code_adapter_episode_hindsight(
            task, backbone, cfg, init_rng=np.random.default_rng(9_000 + i),
            allowed=allowed, evaluate_test=evaluate_test,
            candidate_seed=action_seed + i * 1000,
        ))
    return _summarize_code_rows(rows, tasks, evaluate_test=evaluate_test)


def _head_bce(task: CodeRepairTask, backbone: CodeRepairBackbone, w: np.ndarray, b0: np.ndarray, split: str) -> float:
    X, y = task_arrays(task, split)
    logits = backbone.transform(X) @ w + b0[0]
    return _bce(logits, y)


def train_code_bank_heads(
    backbone: CodeRepairBackbone, source_tasks: list[CodeRepairTask],
    *, steps: int = 120, lr: float = 0.02, l2: float = 1e-4, seed: int = 0,
) -> list[dict[str, np.ndarray]]:
    bank = []
    for i, task in enumerate(source_tasks):
        rng = np.random.default_rng(int(seed) * 1000 + i)
        adapter = backbone.make_adapter(rng, max_rank=0, initial_rank=0, l2=l2)
        X, y = task_arrays(task, "train")
        adapter.train_steps(backbone.transform(X), y, steps, lr=lr)
        bank.append({"w_lin": adapter.w_lin.copy(), "b0": adapter.b0.copy()})
    return bank


def evaluate_code_retrieval_bank(
    backbone: CodeRepairBackbone, bank: list[dict[str, np.ndarray]],
    tasks: list[CodeRepairTask], *, evaluate_test: bool = True,
) -> dict:
    rows = []
    for task in tasks:
        best = None
        best_val = float("inf")
        for head in bank:
            val = _head_bce(task, backbone, head["w_lin"], head["b0"], "val")
            if val < best_val:
                best_val = val
                best = head
        assert best is not None
        row = {
            "val_bce": float(best_val),
            "initial_val_bce": float(best_val),
            "val_accuracy": float(np.mean(
                (backbone.transform(task_arrays(task, "val")[0]) @ best["w_lin"] + best["b0"][0] >= 0.0)
                == (task_arrays(task, "val")[1] >= 0.5)
            )),
            "rank": 0, "params": int(backbone.width + 1),
            "steps": 0, "cost": 0.0, "return": 0.0,
            "actions": np.array([], dtype=int),
        }
        if evaluate_test:
            Xte, _ = task_arrays(task, "test")
            choices = np.where(backbone.transform(Xte) @ best["w_lin"] + best["b0"][0] >= 0.0, 0, 1)
            metrics = task_verifier_metrics(task, choices)
            row["test_pass_rate"] = metrics["pass_rate"]
            row["test_label_accuracy"] = metrics["label_accuracy"]
        rows.append(row)
    summary = _summarize_code_rows(rows, tasks, evaluate_test=evaluate_test)
    return summary
