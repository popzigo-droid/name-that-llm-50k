"""Multi-view Out-of-Fold stacking, Temperature Scaling & Balanced Accuracy calibration.

Works 100% in pure Python stdlib (with automatic NumPy acceleration for dense
operations when installed) plus an optional scikit-learn / LightGBM builder for
Kaggle runtime environments.
"""

from __future__ import annotations

import math
import random
from collections import Counter
from typing import Any, Callable, Sequence

from .stylometry import NGramTfidfVectorizer, extract_feature_matrix

try:
    import numpy as _np  # type: ignore[import-not-found]
except Exception:  # pragma: no cover - optional dependency
    _np = None

_EPS = 1e-12


def _softmax(logits: Sequence[float]) -> list[float]:
    if not logits:
        return []
    m = max(logits)
    exps = [math.exp(max(-60.0, min(60.0, x - m))) for x in logits]
    s = sum(exps)
    if s <= 0.0:
        n = len(logits)
        return [1.0 / n] * n
    return [e / s for e in exps]


def _normalize_probs_row(row: Sequence[float]) -> list[float]:
    clipped = [max(0.0, float(v)) if math.isfinite(float(v)) else 0.0 for v in row]
    s = sum(clipped)
    if s <= 0.0:
        n = len(clipped)
        return [1.0 / n] * n if n else []
    return [v / s for v in clipped]


def _probs_to_log_probs(probs: Sequence[Sequence[float]], eps: float = 1e-7) -> list[list[float]]:
    out: list[list[float]] = []
    for row in probs:
        nr = _normalize_probs_row(row)
        out.append([math.log(max(eps, p)) for p in nr])
    return out


def _compute_log_loss_from_probs(y_true: Sequence[int], probs: Sequence[Sequence[float]]) -> float:
    n = len(y_true)
    if n == 0:
        return 0.0
    total = 0.0
    for yi, row in zip(y_true, probs):
        nr = _normalize_probs_row(row)
        p = max(_EPS, min(1.0 - _EPS, nr[yi]))
        total -= math.log(p)
    return total / n


def _compute_balanced_accuracy_from_idx(
    y_true: Sequence[int], y_pred: Sequence[int], n_classes: int
) -> float:
    totals = [0] * n_classes
    hits = [0] * n_classes
    for yt, yp in zip(y_true, y_pred):
        if 0 <= yt < n_classes:
            totals[yt] += 1
            if yt == yp:
                hits[yt] += 1
    present = [hits[c] / totals[c] for c in range(n_classes) if totals[c] > 0]
    return sum(present) / len(present) if present else 0.0


def _compute_class_weights(y: Sequence[int], n_classes: int, balanced: bool) -> list[float]:
    if not balanced:
        return [1.0] * n_classes
    counts = [0] * n_classes
    for yi in y:
        counts[yi] += 1
    n = len(y)
    weights = [1.0] * n_classes
    for c in range(n_classes):
        if counts[c] > 0:
            weights[c] = n / (n_classes * counts[c])
    return weights


def _encode_labels(y: Sequence[str], classes: Sequence[str] | None = None) -> tuple[list[str], dict[str, int], list[int]]:
    if classes is None:
        class_list = sorted(set(y))
    else:
        class_list = list(classes)
    c2i = {c: i for i, c in enumerate(class_list)}
    encoded = [c2i[label] for label in y]
    return class_list, c2i, encoded


# --- Base Classifiers (Pure stdlib + optional numpy fast-path) ---


class SparseComplementNBClassifier:
    """Complement Naive Bayes for sparse TF-IDF feature dicts (Rennie et al.)."""

    def __init__(self, alpha: float = 0.5, norm: bool = True, temperature: float = 1.0) -> None:
        self.alpha = max(1e-4, float(alpha))
        self.norm = norm
        self.temperature = max(0.05, float(temperature))
        self.n_classes_ = 0
        self.n_features_ = 0
        self.weights_: list[list[float]] = []
        self.class_log_prior_: list[float] = []

    def fit(self, X: Sequence[dict[int, float]], y: Sequence[int], n_classes: int, n_features: int) -> "SparseComplementNBClassifier":
        self.n_classes_ = n_classes
        self.n_features_ = n_features
        total_feat = [0.0] * n_features
        class_feat: list[list[float]] = [[0.0] * n_features for _ in range(n_classes)]
        class_counts = [0] * n_classes

        for row, yi in zip(X, y):
            class_counts[yi] += 1
            cf = class_feat[yi]
            for j, val in row.items():
                if 0 <= j < n_features:
                    total_feat[j] += val
                    cf[j] += val

        grand_total = sum(total_feat)
        class_sums = [sum(cf) for cf in class_feat]
        alpha = self.alpha
        denom_base = alpha * n_features

        self.weights_ = []
        for c in range(n_classes):
            comp_total = (grand_total - class_sums[c]) + denom_base
            cf = class_feat[c]
            raw_w = [
                -math.log(((total_feat[j] - cf[j]) + alpha) / comp_total)
                for j in range(n_features)
            ]
            if self.norm:
                l1 = sum(abs(v) for v in raw_w)
                if l1 > 0.0:
                    inv = 1.0 / l1
                    raw_w = [v * inv for v in raw_w]
            self.weights_.append(raw_w)

        n_docs = max(1, len(y))
        self.class_log_prior_ = [
            math.log((class_counts[c] + 1.0) / (n_docs + n_classes))
            for c in range(n_classes)
        ]
        return self

    def decision_function(self, X: Sequence[dict[int, float]]) -> list[list[float]]:
        out: list[list[float]] = []
        inv_t = 1.0 / self.temperature
        for row in X:
            scores = [0.0] * self.n_classes_
            for c in range(self.n_classes_):
                w = self.weights_[c]
                s = 0.0
                for j, val in row.items():
                    if 0 <= j < self.n_features_:
                        s += val * w[j]
                # Complement NB predicts minimum complement weight; negate to maximize
                scores[c] = s * inv_t
            out.append(scores)
        return out

    def predict_proba(self, X: Sequence[dict[int, float]]) -> list[list[float]]:
        logits = self.decision_function(X)
        # Scale up gently so normalized L1 CNB scores form informative probabilities
        scaled: list[list[float]] = []
        for row in logits:
            std = _std_of_list(row)
            gain = 2.0 / std if std > 1e-9 else 1.0
            gain = min(gain, 400.0)
            scaled.append(_softmax([v * gain for v in row]))
        return scaled


def _std_of_list(vals: Sequence[float]) -> float:
    n = len(vals)
    if n <= 1:
        return 0.0
    mu = sum(vals) / n
    return math.sqrt(sum((v - mu) ** 2 for v in vals) / n)


class SparseMultinomialSoftmaxClassifier:
    """L2-regularized Multinomial Logistic Regression trained via sparse SGD."""

    def __init__(
        self,
        epochs: int = 22,
        lr: float = 0.65,
        l2: float = 1e-4,
        balanced_weights: bool = True,
        seed: int = 42,
    ) -> None:
        self.epochs = max(1, epochs)
        self.lr = float(lr)
        self.l2 = max(0.0, float(l2))
        self.balanced_weights = balanced_weights
        self.seed = seed
        self.n_classes_ = 0
        self.n_features_ = 0
        self.W_: list[list[float]] = []
        self.b_: list[float] = []

    def fit(self, X: Sequence[dict[int, float]], y: Sequence[int], n_classes: int, n_features: int) -> "SparseMultinomialSoftmaxClassifier":
        self.n_classes_ = n_classes
        self.n_features_ = n_features
        self.W_ = [[0.0] * n_features for _ in range(n_classes)]
        self.b_ = [0.0] * n_classes

        n = len(X)
        if n == 0:
            return self
        cls_weights = _compute_class_weights(y, n_classes, self.balanced_weights)

        # Fast vectorized NumPy path for moderate feature matrices
        if _np is not None and n * n_features <= 6_000_000:
            Xn = _np.zeros((n, n_features), dtype=_np.float64)
            for i, row in enumerate(X):
                for j, val in row.items():
                    if 0 <= j < n_features:
                        Xn[i, j] = val
            yn = _np.asarray(y, dtype=_np.int64)
            sw = _np.asarray([cls_weights[i] for i in y], dtype=_np.float64)[:, None]
            sw_sum = float(sw.sum())
            W = _np.zeros((n_features, n_classes), dtype=_np.float64)
            b = _np.zeros(n_classes, dtype=_np.float64)
            Y_oh = _np.zeros((n, n_classes), dtype=_np.float64)
            Y_oh[_np.arange(n), yn] = 1.0
            n_steps = max(40, self.epochs * 5)
            eff_lr = self.lr * 8.0
            for ep in range(n_steps):
                logits = Xn @ W + b
                logits -= logits.max(axis=1, keepdims=True)
                exp_l = _np.exp(_np.clip(logits, -60.0, 60.0))
                probs = exp_l / exp_l.sum(axis=1, keepdims=True)
                diff = (probs - Y_oh) * sw
                grad_W = (Xn.T @ diff) / max(1.0, sw_sum) + self.l2 * W
                grad_b = diff.sum(axis=0) / max(1.0, sw_sum)
                cosine = 0.5 * (1.0 + math.cos(math.pi * ep / max(1, n_steps)))
                step = eff_lr * (0.2 + 0.8 * cosine)
                W -= step * grad_W
                b -= step * grad_b
            self.W_ = W.T.tolist()
            self.b_ = b.tolist()
            return self

        # Pure-stdlib sparse SGD with lazy L2 decay scaling
        rng = random.Random(self.seed)
        indices = list(range(n))
        w_scale = 1.0
        for ep in range(self.epochs):
            rng.shuffle(indices)
            cosine = 0.5 * (1.0 + math.cos(math.pi * ep / max(1, self.epochs)))
            step_lr = self.lr * (0.15 + 0.85 * cosine)
            decay = max(0.2, 1.0 - step_lr * self.l2 * 10.0)
            w_scale *= decay
            if w_scale < 1e-4:
                for c in range(n_classes):
                    wc = self.W_[c]
                    for j in range(n_features):
                        wc[j] *= w_scale
                w_scale = 1.0
            inv_scale = 1.0 / w_scale
            for idx in indices:
                row = X[idx]
                if not row:
                    continue
                yi = y[idx]
                sw = cls_weights[yi]
                logits = [self.b_[c] for c in range(n_classes)]
                for j, val in row.items():
                    if 0 <= j < n_features:
                        sv = val * w_scale
                        for c in range(n_classes):
                            logits[c] += self.W_[c][j] * sv
                probs = _softmax(logits)
                for c in range(n_classes):
                    err = probs[c] - (1.0 if c == yi else 0.0)
                    grad_scale = step_lr * sw * max(-2.0, min(2.0, err))
                    self.b_[c] -= grad_scale
                    adj = grad_scale * inv_scale
                    wc = self.W_[c]
                    for j, val in row.items():
                        if 0 <= j < n_features:
                            wc[j] -= adj * val
        if w_scale != 1.0:
            for c in range(n_classes):
                wc = self.W_[c]
                for j in range(n_features):
                    if wc[j] != 0.0:
                        wc[j] *= w_scale
        return self

    def decision_function(self, X: Sequence[dict[int, float]]) -> list[list[float]]:
        out: list[list[float]] = []
        for row in X:
            logits = [self.b_[c] for c in range(self.n_classes_)]
            for j, val in row.items():
                if 0 <= j < self.n_features_:
                    for c in range(self.n_classes_):
                        logits[c] += self.W_[c][j] * val
            out.append(logits)
        return out

    def predict_proba(self, X: Sequence[dict[int, float]]) -> list[list[float]]:
        return [_softmax(row) for row in self.decision_function(X)]


class DenseStandardizedSoftmaxClassifier:
    """Z-score standardized dense L2-regularized Multinomial Softmax classifier."""

    def __init__(
        self,
        epochs: int = 240,
        lr: float = 0.25,
        l2: float = 0.02,
        clip_z: float = 6.0,
        balanced_weights: bool = True,
        seed: int = 42,
    ) -> None:
        self.epochs = max(1, epochs)
        self.lr = float(lr)
        self.l2 = max(0.0, float(l2))
        self.clip_z = max(1.0, float(clip_z))
        self.balanced_weights = balanced_weights
        self.seed = seed
        self.n_classes_ = 0
        self.n_features_ = 0
        self.means_: list[float] = []
        self.stds_: list[float] = []
        self.W_: Any = None
        self.b_: Any = None
        self._use_numpy = _np is not None

    def _fit_scaler(self, X: Sequence[Sequence[float]]) -> list[list[float]]:
        n = len(X)
        d = len(X[0]) if n else 0
        self.n_features_ = d
        self.means_ = [0.0] * d
        self.stds_ = [1.0] * d
        for j in range(d):
            col = [float(X[i][j]) if math.isfinite(float(X[i][j])) else 0.0 for i in range(n)]
            mu = sum(col) / max(1, n)
            var = sum((v - mu) ** 2 for v in col) / max(1, n)
            sd = math.sqrt(var)
            self.means_[j] = mu
            self.stds_[j] = sd if sd > 1e-8 else 1.0
        return self._transform_scaler(X)

    def _transform_scaler(self, X: Sequence[Sequence[float]]) -> list[list[float]]:
        d = self.n_features_
        cz = self.clip_z
        out: list[list[float]] = []
        for row in X:
            zrow: list[float] = []
            for j in range(d):
                raw = float(row[j]) if j < len(row) and math.isfinite(float(row[j])) else 0.0
                z = (raw - self.means_[j]) / self.stds_[j]
                if z > cz:
                    z = cz
                elif z < -cz:
                    z = -cz
                zrow.append(z)
            out.append(zrow)
        return out

    def fit(self, X: Sequence[Sequence[float]], y: Sequence[int], n_classes: int) -> "DenseStandardizedSoftmaxClassifier":
        self.n_classes_ = n_classes
        Z = self._fit_scaler(X)
        n = len(Z)
        d = self.n_features_
        if n == 0 or d == 0:
            self.W_ = [[0.0] * d for _ in range(n_classes)]
            self.b_ = [0.0] * n_classes
            self._use_numpy = False
            return self

        cls_weights = _compute_class_weights(y, n_classes, self.balanced_weights)

        if self._use_numpy and _np is not None:
            Xn = _np.asarray(Z, dtype=_np.float64)
            yn = _np.asarray(y, dtype=_np.int64)
            sw = _np.asarray([cls_weights[i] for i in y], dtype=_np.float64)[:, None]
            sw_sum = float(sw.sum())
            W = _np.zeros((d, n_classes), dtype=_np.float64)
            b = _np.zeros(n_classes, dtype=_np.float64)
            Y_oh = _np.zeros((n, n_classes), dtype=_np.float64)
            Y_oh[_np.arange(n), yn] = 1.0
            for ep in range(self.epochs):
                logits = Xn @ W + b
                logits -= logits.max(axis=1, keepdims=True)
                exp_l = _np.exp(_np.clip(logits, -60.0, 60.0))
                probs = exp_l / exp_l.sum(axis=1, keepdims=True)
                diff = (probs - Y_oh) * sw
                grad_W = (Xn.T @ diff) / max(1.0, sw_sum) + self.l2 * W
                grad_b = diff.sum(axis=0) / max(1.0, sw_sum)
                # Smooth cosine LR decay
                cosine = 0.5 * (1.0 + math.cos(math.pi * ep / max(1, self.epochs)))
                step = self.lr * (0.2 + 0.8 * cosine)
                W -= step * grad_W
                b -= step * grad_b
            self.W_ = W
            self.b_ = b
        else:
            W_py = [[0.0] * d for _ in range(n_classes)]
            b_py = [0.0] * n_classes
            sw_sum = sum(cls_weights[yi] for yi in y)
            for ep in range(self.epochs):
                grad_W = [[self.l2 * W_py[c][j] for j in range(d)] for c in range(n_classes)]
                grad_b = [0.0] * n_classes
                for row, yi in zip(Z, y):
                    sw_i = cls_weights[yi]
                    logits = [b_py[c] + sum(W_py[c][j] * row[j] for j in range(d)) for c in range(n_classes)]
                    probs = _softmax(logits)
                    for c in range(n_classes):
                        err = (probs[c] - (1.0 if c == yi else 0.0)) * sw_i / max(1.0, sw_sum)
                        grad_b[c] += err
                        gc = grad_W[c]
                        for j in range(d):
                            gc[j] += err * row[j]
                cosine = 0.5 * (1.0 + math.cos(math.pi * ep / max(1, self.epochs)))
                step = self.lr * (0.2 + 0.8 * cosine)
                for c in range(n_classes):
                    b_py[c] -= step * grad_b[c]
                    wc = W_py[c]
                    gc = grad_W[c]
                    for j in range(d):
                        wc[j] -= step * gc[j]
            self.W_ = W_py
            self.b_ = b_py
        return self

    def decision_function(self, X: Sequence[Sequence[float]]) -> list[list[float]]:
        Z = self._transform_scaler(X)
        if not Z:
            return []
        if self._use_numpy and _np is not None:
            Xn = _np.asarray(Z, dtype=_np.float64)
            logits = Xn @ self.W_ + self.b_
            return logits.tolist()
        out: list[list[float]] = []
        d = self.n_features_
        for row in Z:
            out.append(
                [self.b_[c] + sum(self.W_[c][j] * row[j] for j in range(d)) for c in range(self.n_classes_)]
            )
        return out

    def predict_proba(self, X: Sequence[Sequence[float]]) -> list[list[float]]:
        return [_softmax(row) for row in self.decision_function(X)]


# --- High-level Text Views (implement fit(texts, y_idx, n_classes) / predict_proba(texts)) ---


class CharTfidfLinearView:
    """Subword character n-gram TF-IDF + L2 Multinomial Softmax."""

    name = "char_tfidf_linear"

    def __init__(
        self,
        ngram_range: tuple[int, int] = (2, 4),
        max_features: int = 5000,
        min_df: int = 2,
        epochs: int = 24,
        lr: float = 0.75,
        l2: float = 1.5e-4,
        seed: int = 42,
    ) -> None:
        self.vectorizer = NGramTfidfVectorizer(
            analyzer="char_wb",
            ngram_range=ngram_range,
            min_df=min_df,
            max_features=max_features,
            lowercase=False,
            sublinear_tf=True,
        )
        self.clf = SparseMultinomialSoftmaxClassifier(
            epochs=epochs, lr=lr, l2=l2, balanced_weights=True, seed=seed
        )

    def fit(self, texts: Sequence[str], y: Sequence[int], n_classes: int) -> "CharTfidfLinearView":
        X = self.vectorizer.fit_transform(texts)
        self.clf.fit(X, y, n_classes=n_classes, n_features=len(self.vectorizer.vocabulary_))
        return self

    def predict_proba(self, texts: Sequence[str]) -> list[list[float]]:
        X = self.vectorizer.transform(texts)
        return self.clf.predict_proba(X)


class WordTfidfComplementNBView:
    """Word & punctuation token n-gram TF-IDF + Complement Naive Bayes."""

    name = "word_tfidf_cnb"

    def __init__(
        self,
        ngram_range: tuple[int, int] = (1, 2),
        max_features: int = 6000,
        min_df: int = 2,
        alpha: float = 0.35,
    ) -> None:
        self.vectorizer = NGramTfidfVectorizer(
            analyzer="word",
            ngram_range=ngram_range,
            min_df=min_df,
            max_features=max_features,
            lowercase=True,
            sublinear_tf=True,
        )
        self.clf = SparseComplementNBClassifier(alpha=alpha, norm=True)

    def fit(self, texts: Sequence[str], y: Sequence[int], n_classes: int) -> "WordTfidfComplementNBView":
        X = self.vectorizer.fit_transform(texts)
        self.clf.fit(X, y, n_classes=n_classes, n_features=len(self.vectorizer.vocabulary_))
        return self

    def predict_proba(self, texts: Sequence[str]) -> list[list[float]]:
        X = self.vectorizer.transform(texts)
        return self.clf.predict_proba(X)


class StylometryLinearView:
    """Dense 86-feature forensic stylometry + standardized L2 Multinomial Softmax."""

    name = "stylometry_linear"

    def __init__(
        self,
        epochs: int = 260,
        lr: float = 0.35,
        l2: float = 0.015,
        seed: int = 42,
    ) -> None:
        self.clf = DenseStandardizedSoftmaxClassifier(
            epochs=epochs, lr=lr, l2=l2, balanced_weights=True, seed=seed
        )

    def fit(self, texts: Sequence[str], y: Sequence[int], n_classes: int) -> "StylometryLinearView":
        X = extract_feature_matrix(texts)
        self.clf.fit(X, y, n_classes=n_classes)
        return self

    def predict_proba(self, texts: Sequence[str]) -> list[list[float]]:
        X = extract_feature_matrix(texts)
        return self.clf.predict_proba(X)


class StructPunctTfidfView:
    """Topic-invariant punctuation, newline & Markdown cadence n-grams + Softmax."""

    name = "struct_punct_linear"

    def __init__(
        self,
        ngram_range: tuple[int, int] = (1, 3),
        max_features: int = 1500,
        min_df: int = 1,
        epochs: int = 22,
        lr: float = 0.65,
        l2: float = 1e-4,
        seed: int = 42,
    ) -> None:
        self.vectorizer = NGramTfidfVectorizer(
            analyzer="struct",
            ngram_range=ngram_range,
            min_df=min_df,
            max_features=max_features,
            lowercase=False,
            sublinear_tf=True,
        )
        self.clf = SparseMultinomialSoftmaxClassifier(
            epochs=epochs, lr=lr, l2=l2, balanced_weights=True, seed=seed
        )

    def fit(self, texts: Sequence[str], y: Sequence[int], n_classes: int) -> "StructPunctTfidfView":
        X = self.vectorizer.fit_transform(texts)
        self.clf.fit(X, y, n_classes=n_classes, n_features=len(self.vectorizer.vocabulary_))
        return self

    def predict_proba(self, texts: Sequence[str]) -> list[list[float]]:
        X = self.vectorizer.transform(texts)
        return self.clf.predict_proba(X)


# --- Post-Processing & Calibration ---


class TemperatureScaler:
    """Scalar temperature scaling minimizing multi-class Log-Loss on OOF probs."""

    def __init__(self, t_min: float = 0.15, t_max: float = 6.0) -> None:
        self.t_min = float(t_min)
        self.t_max = float(t_max)
        self.temperature_ = 1.0

    def apply(self, probs: Sequence[Sequence[float]], temperature: float | None = None) -> list[list[float]]:
        t = self.temperature_ if temperature is None else max(self.t_min, min(self.t_max, float(temperature)))
        inv_t = 1.0 / t
        out: list[list[float]] = []
        for row in probs:
            log_p = [math.log(max(1e-7, p)) * inv_t for p in _normalize_probs_row(row)]
            out.append(_softmax(log_p))
        return out

    def fit(self, y_true: Sequence[int], oof_probs: Sequence[Sequence[float]]) -> "TemperatureScaler":
        if not y_true or not oof_probs:
            self.temperature_ = 1.0
            return self
        log_probs = _probs_to_log_probs(oof_probs)

        def loss_at(t: float) -> float:
            inv_t = 1.0 / t
            total = 0.0
            for yi, lp in zip(y_true, log_probs):
                scaled = [v * inv_t for v in lp]
                p = _softmax(scaled)[yi]
                total -= math.log(max(_EPS, p))
            return total / len(y_true)

        # Coarse log-spaced grid + golden-section search in log(T)
        lo_log = math.log(self.t_min)
        hi_log = math.log(self.t_max)
        grid = [math.exp(lo_log + (hi_log - lo_log) * i / 32.0) for i in range(33)]
        best_idx = min(range(len(grid)), key=lambda i: loss_at(grid[i]))
        a = math.log(grid[max(0, best_idx - 1)])
        b = math.log(grid[min(len(grid) - 1, best_idx + 1)])
        phi = (math.sqrt(5.0) - 1.0) / 2.0
        c = b - phi * (b - a)
        d = a + phi * (b - a)
        fc = loss_at(math.exp(c))
        fd = loss_at(math.exp(d))
        for _ in range(18):
            if fc < fd:
                b, d, fd = d, c, fc
                c = b - phi * (b - a)
                fc = loss_at(math.exp(c))
            else:
                a, c, fc = c, d, fd
                d = a + phi * (b - a)
                fd = loss_at(math.exp(d))
        self.temperature_ = math.exp(0.5 * (a + b))
        return self

    def transform(self, probs: Sequence[Sequence[float]]) -> list[list[float]]:
        return self.apply(probs, self.temperature_)


class BalancedAccuracyCalibrator:
    """Damped per-class multiplier optimizer directly targeting Balanced Accuracy.

    Predicts ``argmax_k (w_k * p_k)`` where ``w_k`` is initialized with optional
    inverse-prior damping and refined by coordinate search with L2 shrinkage
    toward ``1.0`` so small validation folds do not overfit.
    """

    def __init__(
        self,
        min_mult: float = 0.5,
        max_mult: float = 2.0,
        rounds: int = 2,
        reg_strength: float = 1e-4,
    ) -> None:
        self.min_mult = float(min_mult)
        self.max_mult = float(max_mult)
        self.rounds = max(1, rounds)
        self.reg_strength = max(0.0, float(reg_strength))
        self.multipliers_: list[float] = []

    def _predict_indices(self, probs: Sequence[Sequence[float]], mults: Sequence[float]) -> list[int]:
        preds: list[int] = []
        for row in probs:
            best_c = 0
            best_val = -1.0
            for c, p in enumerate(row):
                val = p * mults[c]
                if val > best_val:
                    best_val = val
                    best_c = c
            preds.append(best_c)
        return preds

    def fit(self, y_true: Sequence[int], oof_probs: Sequence[Sequence[float]], n_classes: int) -> "BalancedAccuracyCalibrator":
        mults = [1.0] * n_classes
        if not y_true or not oof_probs:
            self.multipliers_ = mults
            return self

        def objective(m_vec: Sequence[float]) -> float:
            preds = self._predict_indices(oof_probs, m_vec)
            ba = _compute_balanced_accuracy_from_idx(y_true, preds, n_classes)
            penalty = self.reg_strength * sum((mv - 1.0) ** 2 for mv in m_vec)
            return ba - penalty

        # Candidate starting point: mild inverse predicted-prior rebalancing
        n = len(oof_probs)
        avg_p = [sum(row[c] for row in oof_probs) / n for c in range(n_classes)]
        target = 1.0 / n_classes
        inv_prior = [
            max(self.min_mult, min(self.max_mult, (target / max(1e-6, ap)) ** 0.5))
            for ap in avg_p
        ]
        best_score = objective(mults)
        inv_score = objective(inv_prior)
        if inv_score > best_score:
            mults = inv_prior
            best_score = inv_score

        candidates = [0.6, 0.75, 0.85, 0.95, 1.0, 1.05, 1.15, 1.3, 1.5, 1.75, 2.0]
        candidates = [c for c in candidates if self.min_mult <= c <= self.max_mult]

        for _ in range(self.rounds):
            improved = False
            for c in range(n_classes):
                orig = mults[c]
                best_val = orig
                for cand in candidates:
                    if abs(cand - orig) < 1e-9:
                        continue
                    mults[c] = cand
                    sc = objective(mults)
                    if sc > best_score + 1e-9:
                        best_score = sc
                        best_val = cand
                        improved = True
                mults[c] = best_val
            if not improved:
                break

        self.multipliers_ = mults
        return self

    def predict_indices(self, probs: Sequence[Sequence[float]]) -> list[int]:
        if not self.multipliers_:
            return [max(range(len(r)), key=lambda c: r[c]) for r in probs]
        return self._predict_indices(probs, self.multipliers_)


def _blend_probability_matrices(
    view_probs: Sequence[Sequence[Sequence[float]]],
    weights: Sequence[float],
) -> list[list[float]]:
    n_views = len(view_probs)
    n_samples = len(view_probs[0])
    n_classes = len(view_probs[0][0])
    blended: list[list[float]] = []
    for i in range(n_samples):
        row = [0.0] * n_classes
        for v in range(n_views):
            wv = weights[v]
            if wv == 0.0:
                continue
            pv = view_probs[v][i]
            for c in range(n_classes):
                row[c] += wv * pv[c]
        blended.append(_normalize_probs_row(row))
    return blended


def optimize_simplex_weights(
    y_true: Sequence[int],
    oof_view_probs: Sequence[Sequence[Sequence[float]]],
    n_classes: int,
    step: float = 0.05,
    log_loss_tiebreak: float = 0.02,
) -> list[float]:
    """Optimize non-negative blend weights summing to 1.0 on OOF metrics."""
    n_views = len(oof_view_probs)
    if n_views == 1:
        return [1.0]
    weights = [1.0 / n_views] * n_views

    def score_weights(w: Sequence[float]) -> float:
        blended = _blend_probability_matrices(oof_view_probs, w)
        preds = [max(range(n_classes), key=lambda c: row[c]) for row in blended]
        ba = _compute_balanced_accuracy_from_idx(y_true, preds, n_classes)
        ll = _compute_log_loss_from_probs(y_true, blended)
        return ba - log_loss_tiebreak * ll

    best_score = score_weights(weights)
    # Try single-view corners first
    for v in range(n_views):
        corner = [1.0 if i == v else 0.0 for i in range(n_views)]
        sc = score_weights(corner)
        if sc > best_score + 1e-9:
            weights = corner
            best_score = sc

    # Pairwise simplex coordinate moves
    for cur_step in (0.2, 0.1, step):
        if cur_step <= 0.0:
            continue
        for _ in range(10):
            improved = False
            for i in range(n_views):
                for j in range(n_views):
                    if i == j or weights[j] < cur_step - 1e-12:
                        continue
                    cand = list(weights)
                    cand[i] += cur_step
                    cand[j] -= cur_step
                    s = sum(cand)
                    cand = [v / s for v in cand]
                    sc = score_weights(cand)
                    if sc > best_score + 1e-9:
                        weights = cand
                        best_score = sc
                        improved = True
            if not improved:
                break

    s = sum(weights)
    return [v / s for v in weights] if s > 0.0 else [1.0 / n_views] * n_views


def default_view_factories(seed: int = 42) -> list[Callable[[], Any]]:
    """Default 4-view stylometry & multi-granular TF-IDF ensemble factories."""
    return [
        lambda: CharTfidfLinearView(ngram_range=(2, 4), max_features=5000, min_df=2, epochs=24, lr=0.75, l2=1.5e-4, seed=seed),
        lambda: WordTfidfComplementNBView(ngram_range=(1, 2), max_features=6000, min_df=2, alpha=0.35),
        lambda: StylometryLinearView(epochs=260, lr=0.35, l2=0.015, seed=seed + 1),
        lambda: StructPunctTfidfView(ngram_range=(1, 3), max_features=1500, min_df=1, epochs=22, lr=0.65, l2=1e-4, seed=seed + 2),
    ]


class MultiViewStackingEnsemble:
    """Multi-view OOF simplex blender + Temperature Scaling + Balanced Accuracy calibrator."""

    def __init__(
        self,
        view_factories: Sequence[Callable[[], Any]] | None = None,
        use_meta_stacker: bool = True,
        meta_blend_ratio: float = 0.25,
        seed: int = 42,
    ) -> None:
        self.view_factories = list(view_factories) if view_factories is not None else default_view_factories(seed=seed)
        self.use_meta_stacker = use_meta_stacker
        self.meta_blend_ratio = max(0.0, min(1.0, float(meta_blend_ratio)))
        self.seed = seed
        self.classes_: list[str] = []
        self.view_names_: list[str] = []
        self.models_: list[Any] = []
        self.weights_: list[float] = []
        self.meta_clf_: DenseStandardizedSoftmaxClassifier | None = None
        self.temp_scaler_ = TemperatureScaler()
        self.ba_calibrator_ = BalancedAccuracyCalibrator()

    def _fit_blend_and_calibration(
        self,
        y_idx: Sequence[int],
        oof_view_probs: Sequence[Sequence[Sequence[float]]],
        n_classes: int,
    ) -> list[list[float]]:
        self.weights_ = optimize_simplex_weights(y_idx, oof_view_probs, n_classes)
        simplex_oof = _blend_probability_matrices(oof_view_probs, self.weights_)

        combined_oof = simplex_oof
        if self.use_meta_stacker and len(oof_view_probs) >= 2:
            X_meta = self._build_meta_features(oof_view_probs)
            meta = DenseStandardizedSoftmaxClassifier(
                epochs=180, lr=0.25, l2=0.05, balanced_weights=True, seed=self.seed + 100
            )
            meta.fit(X_meta, y_idx, n_classes=n_classes)
            meta_oof = meta.predict_proba(X_meta)
            # Only keep meta blend if it doesn't hurt log-loss excessively
            ll_simplex = _compute_log_loss_from_probs(y_idx, simplex_oof)
            mix = self.meta_blend_ratio
            cand_oof = [
                _normalize_probs_row(
                    [(1.0 - mix) * a + mix * b for a, b in zip(ra, rb)]
                )
                for ra, rb in zip(simplex_oof, meta_oof)
            ]
            ll_cand = _compute_log_loss_from_probs(y_idx, cand_oof)
            if ll_cand <= ll_simplex + 0.05:
                self.meta_clf_ = meta
                combined_oof = cand_oof
            else:
                self.meta_clf_ = None

        self.temp_scaler_.fit(y_idx, combined_oof)
        cal_oof = self.temp_scaler_.transform(combined_oof)
        self.ba_calibrator_.fit(y_idx, cal_oof, n_classes=n_classes)
        return cal_oof

    @staticmethod
    def _build_meta_features(view_probs: Sequence[Sequence[Sequence[float]]]) -> list[list[float]]:
        n_samples = len(view_probs[0])
        out: list[list[float]] = []
        for i in range(n_samples):
            feat_row: list[float] = []
            for vp in view_probs:
                for p in _normalize_probs_row(vp[i]):
                    feat_row.append(math.log(max(1e-6, p)))
            out.append(feat_row)
        return out

    def fit_from_oof(
        self,
        texts: Sequence[str],
        y_labels: Sequence[str],
        oof_view_probs: Sequence[Sequence[Sequence[float]]],
        classes: Sequence[str] | None = None,
    ) -> list[list[float]]:
        """Fit blend weights/calibrators on leak-free OOF view probs, then refit views on full data."""
        self.classes_, _, y_idx = _encode_labels(y_labels, classes=classes)
        n_classes = len(self.classes_)
        cal_oof = self._fit_blend_and_calibration(y_idx, oof_view_probs, n_classes)

        self.models_ = []
        self.view_names_ = []
        for factory in self.view_factories:
            model = factory()
            model.fit(texts, y_idx, n_classes=n_classes)
            self.models_.append(model)
            self.view_names_.append(getattr(model, "name", model.__class__.__name__))
        return cal_oof

    def fit(
        self,
        texts: Sequence[str],
        y_labels: Sequence[str],
        classes: Sequence[str] | None = None,
    ) -> "MultiViewStackingEnsemble":
        """Direct fit (uses uniform view weights unless OOF probabilities are provided via fit_from_oof)."""
        self.classes_, _, y_idx = _encode_labels(y_labels, classes=classes)
        n_classes = len(self.classes_)
        self.models_ = []
        self.view_names_ = []
        for factory in self.view_factories:
            model = factory()
            model.fit(texts, y_idx, n_classes=n_classes)
            self.models_.append(model)
            self.view_names_.append(getattr(model, "name", model.__class__.__name__))
        n_views = len(self.models_)
        self.weights_ = [1.0 / n_views] * n_views
        self.meta_clf_ = None
        self.temp_scaler_.temperature_ = 1.0
        self.ba_calibrator_.multipliers_ = [1.0] * n_classes
        return self

    def predict_proba(self, texts: Sequence[str], calibrated: bool = True) -> list[list[float]]:
        if not self.models_:
            raise RuntimeError("MultiViewStackingEnsemble must be fitted before predict_proba.")
        view_probs = [m.predict_proba(texts) for m in self.models_]
        blended = _blend_probability_matrices(view_probs, self.weights_)
        if self.meta_clf_ is not None:
            meta_p = self.meta_clf_.predict_proba(self._build_meta_features(view_probs))
            mix = self.meta_blend_ratio
            blended = [
                _normalize_probs_row([(1.0 - mix) * a + mix * b for a, b in zip(ra, rb)])
                for ra, rb in zip(blended, meta_p)
            ]
        if calibrated:
            return self.temp_scaler_.transform(blended)
        return blended

    def predict(self, texts: Sequence[str], use_ba_calibration: bool = True) -> list[str]:
        probs = self.predict_proba(texts, calibrated=True)
        if use_ba_calibration and self.ba_calibrator_.multipliers_:
            idxs = self.ba_calibrator_.predict_indices(probs)
        else:
            idxs = [max(range(len(r)), key=lambda c: r[c]) for r in probs]
        return [self.classes_[i] for i in idxs]


def build_sklearn_stack_models(random_state: int = 42) -> dict[str, Any]:
    """Optional Kaggle-environment factory for scikit-learn / LightGBM base models.

    Raises ImportError with clear instructions if scikit-learn is absent.
    """
    from sklearn.calibration import CalibratedClassifierCV  # type: ignore[import-not-found]
    from sklearn.linear_model import LogisticRegression, RidgeClassifier  # type: ignore[import-not-found]
    from sklearn.naive_bayes import ComplementNB  # type: ignore[import-not-found]
    from sklearn.svm import LinearSVC  # type: ignore[import-not-found]

    models: dict[str, Any] = {
        "logreg_balanced": LogisticRegression(
            C=4.0, max_iter=1500, class_weight="balanced", random_state=random_state
        ),
        "cnb": ComplementNB(alpha=0.25, norm=True),
        "linear_svc_cal": CalibratedClassifierCV(
            LinearSVC(C=0.7, class_weight="balanced", random_state=random_state),
            cv=3,
        ),
        "ridge_balanced": RidgeClassifier(
            alpha=1.2, class_weight="balanced", random_state=random_state
        ),
    }
    try:
        import lightgbm as lgb  # type: ignore[import-not-found]

        models["lightgbm"] = lgb.LGBMClassifier(
            n_estimators=450,
            learning_rate=0.04,
            num_leaves=31,
            subsample=0.85,
            colsample_bytree=0.75,
            class_weight="balanced",
            random_state=random_state,
            n_jobs=-1,
            verbose=-1,
        )
    except Exception:
        pass
    return models
