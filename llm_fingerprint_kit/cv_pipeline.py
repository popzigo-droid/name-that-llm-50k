"""Leak-free CV pipeline, exact Kaggle metrics, submission writers & synthetic benchmark.

Official competition metric: Balanced Accuracy (macro-averaged per-class recall
across the 18 candidate LLMs).
Official submission file: submission.parquet with exact columns (id, model).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable, Sequence

from . import MODEL_FAMILIES, OFFICIAL_MODEL_CLASSES
from .ensemble import (
    BalancedAccuracyCalibrator,
    MultiViewStackingEnsemble,
    TemperatureScaler,
    _blend_probability_matrices,
    _encode_labels,
    _normalize_probs_row,
    default_view_factories,
)

try:
    import pandas as _pd  # type: ignore[import-not-found]
except Exception:  # pragma: no cover
    _pd = None

try:
    import pyarrow as _pa  # type: ignore[import-not-found]
    import pyarrow.parquet as _pq  # type: ignore[import-not-found]
except Exception:  # pragma: no cover
    _pa = None
    _pq = None


# --- Exact Competition & Diagnostic Metrics (Pure Stdlib) ---


def per_class_recall(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    labels: Sequence[str] | None = None,
) -> dict[str, float]:
    """Compute recall per target class present in y_true (or all specified labels)."""
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have equal length.")
    target_labels = list(labels) if labels is not None else sorted(set(y_true))
    recalls: dict[str, float] = {}
    for lab in target_labels:
        denom = sum(1 for yt in y_true if yt == lab)
        if denom == 0:
            continue
        tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == lab and yp == lab)
        recalls[lab] = tp / denom
    return recalls


def balanced_accuracy_score(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    labels: Sequence[str] | None = None,
) -> float:
    """Exact Kaggle 'Name That LLM' metric: mean per-class recall."""
    rec = per_class_recall(y_true, y_pred, labels=labels)
    return sum(rec.values()) / len(rec) if rec else 0.0


def accuracy_score(y_true: Sequence[str], y_pred: Sequence[str]) -> float:
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have equal length.")
    if not y_true:
        return 0.0
    return sum(1 for a, b in zip(y_true, y_pred) if a == b) / len(y_true)


def macro_f1_score(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    labels: Sequence[str] | None = None,
) -> float:
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have equal length.")
    target_labels = list(labels) if labels is not None else sorted(set(y_true) | set(y_pred))
    f1s: list[float] = []
    for lab in target_labels:
        tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == lab and yp == lab)
        fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt != lab and yp == lab)
        fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == lab and yp != lab)
        denom = 2 * tp + fp + fn
        f1s.append((2.0 * tp / denom) if denom > 0 else 0.0)
    return sum(f1s) / len(f1s) if f1s else 0.0


def multiclass_log_loss(
    y_true: Sequence[str],
    probs: Sequence[Sequence[float]],
    classes: Sequence[str],
    eps: float = 1e-12,
) -> float:
    if len(y_true) != len(probs):
        raise ValueError("y_true and probs must have equal length.")
    if not y_true:
        return 0.0
    c2i = {c: i for i, c in enumerate(classes)}
    total = 0.0
    for yt, row in zip(y_true, probs):
        if yt not in c2i:
            raise ValueError(f"Unknown label in y_true: {yt!r}")
        nr = _normalize_probs_row(row)
        p = max(eps, min(1.0 - eps, nr[c2i[yt]]))
        total -= math.log(p)
    return total / len(y_true)


def brier_score_multiclass(
    y_true: Sequence[str],
    probs: Sequence[Sequence[float]],
    classes: Sequence[str],
) -> float:
    if len(y_true) != len(probs):
        raise ValueError("y_true and probs must have equal length.")
    if not y_true:
        return 0.0
    c2i = {c: i for i, c in enumerate(classes)}
    total = 0.0
    for yt, row in zip(y_true, probs):
        nr = _normalize_probs_row(row)
        idx = c2i[yt]
        total += sum((p - (1.0 if c == idx else 0.0)) ** 2 for c, p in enumerate(nr))
    return total / len(y_true)


def confusion_matrix(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    labels: Sequence[str],
) -> list[list[int]]:
    idx = {lab: i for i, lab in enumerate(labels)}
    k = len(labels)
    mat = [[0] * k for _ in range(k)]
    for yt, yp in zip(y_true, y_pred):
        if yt in idx and yp in idx:
            mat[idx[yt]][idx[yp]] += 1
    return mat


# --- Leak-Free Cross-Validation Splitters ---


def stratified_group_kfold_indices(
    y: Sequence[str],
    groups: Sequence[str],
    n_splits: int = 5,
    seed: int = 42,
) -> list[tuple[list[int], list[int]]]:
    """Deterministic greedy StratifiedGroupKFold guaranteeing zero group overlap."""
    n = len(y)
    if n != len(groups):
        raise ValueError("y and groups must have identical length.")
    if n_splits < 2:
        raise ValueError("n_splits must be >= 2.")
    group_to_indices: dict[str, list[int]] = defaultdict(list)
    for i, g in enumerate(groups):
        group_to_indices[str(g)].append(i)
    if len(group_to_indices) < n_splits:
        raise ValueError(
            f"Number of unique groups ({len(group_to_indices)}) < n_splits ({n_splits})."
        )

    rng = random.Random(seed)
    group_items = list(group_to_indices.items())
    rng.shuffle(group_items)
    # Assign largest / rarest-class groups first for balanced class counts per fold
    overall_counts = Counter(y)
    group_items.sort(
        key=lambda kv: (
            -len(kv[1]),
            -sum(1.0 / max(1, overall_counts[y[i]]) for i in kv[1]),
        )
    )

    fold_indices: list[list[int]] = [[] for _ in range(n_splits)]
    fold_cls_counts: list[Counter[str]] = [Counter() for _ in range(n_splits)]
    total_per_fold_target = n / n_splits

    for _, idxs in group_items:
        g_counts = Counter(y[i] for i in idxs)
        best_fold = 0
        best_cost = float("inf")
        for f in range(n_splits):
            # Penalize class imbalance & fold size drift
            cls_pen = 0.0
            for cls, cnt in g_counts.items():
                target = overall_counts[cls] / n_splits
                before = fold_cls_counts[f][cls] - target
                after = fold_cls_counts[f][cls] + cnt - target
                cls_pen += (after * after - before * before) / max(1.0, target)
            size_pen = 0.25 * (
                (len(fold_indices[f]) + len(idxs) - total_per_fold_target) ** 2
                - (len(fold_indices[f]) - total_per_fold_target) ** 2
            ) / max(1.0, total_per_fold_target)
            cost = cls_pen + size_pen
            if cost < best_cost:
                best_cost = cost
                best_fold = f
        fold_indices[best_fold].extend(idxs)
        fold_cls_counts[best_fold].update(g_counts)

    all_idxs = set(range(n))
    folds: list[tuple[list[int], list[int]]] = []
    for f in range(n_splits):
        val = sorted(fold_indices[f])
        train = sorted(all_idxs.difference(val))
        folds.append((train, val))
    return folds


def stratified_kfold_indices(
    y: Sequence[str],
    n_splits: int = 5,
    seed: int = 42,
) -> list[tuple[list[int], list[int]]]:
    """Deterministic StratifiedKFold fallback when groups are unavailable."""
    n = len(y)
    if n_splits < 2:
        raise ValueError("n_splits must be >= 2.")
    rng = random.Random(seed)
    by_class: dict[str, list[int]] = defaultdict(list)
    for i, label in enumerate(y):
        by_class[label].append(i)

    fold_buckets: list[list[int]] = [[] for _ in range(n_splits)]
    cursor = 0
    for cls in sorted(by_class.keys()):
        idxs = list(by_class[cls])
        rng.shuffle(idxs)
        for i in idxs:
            fold_buckets[cursor % n_splits].append(i)
            cursor += 1

    all_idxs = set(range(n))
    return [(sorted(all_idxs.difference(b)), sorted(b)) for b in fold_buckets]


def check_zero_group_leakage(
    folds: Sequence[tuple[Sequence[int], Sequence[int]]],
    groups: Sequence[str],
) -> int:
    """Return total number of overlapping group IDs across all train/val splits (0 = clean)."""
    leaks = 0
    for train_idx, val_idx in folds:
        tr_g = {str(groups[i]) for i in train_idx}
        va_g = {str(groups[i]) for i in val_idx}
        leaks += len(tr_g & va_g)
    return leaks


# --- Submission & Diagnostic Artifact Writers / Validators ---


def validate_submission_records(
    ids: Sequence[str],
    predicted_labels: Sequence[str],
    expected_ids: Sequence[str] | None = None,
    allowed_labels: Sequence[str] = OFFICIAL_MODEL_CLASSES,
) -> dict[str, Any]:
    """Validate Kaggle Name That LLM submission rules (id, model)."""
    errors: list[str] = []
    if len(ids) != len(predicted_labels):
        errors.append(f"Row mismatch: ids={len(ids)}, model={len(predicted_labels)}.")
    if len(ids) == 0:
        errors.append("Submission is empty.")
    allowed_set = set(allowed_labels)
    seen: set[str] = set()
    dup_count = 0
    invalid_labels: list[str] = []
    null_count = 0
    for raw_id, raw_lab in zip(ids, predicted_labels):
        if raw_id is None or (isinstance(raw_id, float) and math.isnan(raw_id)) or str(raw_id).strip() == "":
            null_count += 1
        else:
            sid = str(raw_id)
            if sid in seen:
                dup_count += 1
            seen.add(sid)
        if raw_lab is None or (isinstance(raw_lab, float) and math.isnan(raw_lab)) or str(raw_lab).strip() == "":
            null_count += 1
        elif str(raw_lab) not in allowed_set:
            invalid_labels.append(str(raw_lab))

    if null_count > 0:
        errors.append(f"Found {null_count} null/NaN/empty entries.")
    if dup_count > 0:
        errors.append(f"Found {dup_count} duplicate IDs.")
    if invalid_labels:
        errors.append(f"Found {len(invalid_labels)} invalid labels (sample: {sorted(set(invalid_labels))[:5]}).")
    if expected_ids is not None:
        exp_set = {str(x) for x in expected_ids}
        if seen != exp_set or len(ids) != len(expected_ids):
            errors.append("Submission IDs do not exactly match expected test IDs.")

    return {
        "valid": len(errors) == 0,
        "rows": len(ids),
        "unique_labels_predicted": len(set(str(x) for x in predicted_labels if x is not None)),
        "errors": errors,
    }


def write_submission_parquet(
    ids: Sequence[str],
    predicted_labels: Sequence[str],
    output_path: str | Path,
    allowed_labels: Sequence[str] = OFFICIAL_MODEL_CLASSES,
) -> Path:
    """Write official Kaggle submission.parquet with exact columns ('id', 'model')."""
    report = validate_submission_records(ids, predicted_labels, allowed_labels=allowed_labels)
    if not report["valid"]:
        raise ValueError(f"Invalid submission data: {report['errors']}")
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    str_ids = [str(x) for x in ids]
    str_labels = [str(x) for x in predicted_labels]

    if _pa is not None and _pq is not None:
        table = _pa.table({"id": str_ids, "model": str_labels})
        _pq.write_table(table, out)
    elif _pd is not None:
        df = _pd.DataFrame({"id": str_ids, "model": str_labels})
        df.to_parquet(out, index=False)
    else:  # pragma: no cover
        raise RuntimeError("Writing Parquet requires pyarrow or pandas with parquet engine.")
    return out


def validate_submission_parquet(
    path: str | Path,
    expected_ids: Sequence[str] | None = None,
    allowed_labels: Sequence[str] = OFFICIAL_MODEL_CLASSES,
) -> dict[str, Any]:
    """Read back and strictly validate a Kaggle submission.parquet file."""
    p = Path(path)
    if not p.exists():
        return {"valid": False, "rows": 0, "errors": [f"File not found: {p}"]}
    if _pq is not None:
        table = _pq.read_table(p)
        cols = list(table.column_names)
        if cols != ["id", "model"]:
            return {"valid": False, "rows": table.num_rows, "errors": [f"Expected columns ['id', 'model'], got {cols}."]}
        ids = table.column("id").to_pylist()
        models = table.column("model").to_pylist()
    elif _pd is not None:
        df = _pd.read_parquet(p)
        cols = list(df.columns)
        if cols != ["id", "model"]:
            return {"valid": False, "rows": len(df), "errors": [f"Expected columns ['id', 'model'], got {cols}."]}
        ids = df["id"].tolist()
        models = df["model"].tolist()
    else:  # pragma: no cover
        raise RuntimeError("Reading Parquet requires pyarrow or pandas.")
    return validate_submission_records(ids, models, expected_ids=expected_ids, allowed_labels=allowed_labels)


def write_submission_csv(
    ids: Sequence[str],
    predicted_labels: Sequence[str],
    output_path: str | Path,
    allowed_labels: Sequence[str] = OFFICIAL_MODEL_CLASSES,
) -> Path:
    report = validate_submission_records(ids, predicted_labels, allowed_labels=allowed_labels)
    if not report["valid"]:
        raise ValueError(f"Invalid submission data: {report['errors']}")
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "model"])
        for sid, lab in zip(ids, predicted_labels):
            w.writerow([str(sid), str(lab)])
    return out


def validate_submission_csv(
    path: str | Path,
    expected_ids: Sequence[str] | None = None,
    allowed_labels: Sequence[str] = OFFICIAL_MODEL_CLASSES,
) -> dict[str, Any]:
    p = Path(path)
    if not p.exists():
        return {"valid": False, "rows": 0, "errors": [f"File not found: {p}"]}
    with p.open("r", encoding="utf-8", newline="") as f:
        reader = list(csv.reader(f))
    if not reader or reader[0] != ["id", "model"]:
        return {"valid": False, "rows": max(0, len(reader) - 1), "errors": [f"Invalid header: {reader[0] if reader else []}"]}
    ids = [r[0] if len(r) > 0 else "" for r in reader[1:]]
    models = [r[1] if len(r) > 1 else "" for r in reader[1:]]
    return validate_submission_records(ids, models, expected_ids=expected_ids, allowed_labels=allowed_labels)


def write_probability_csv(
    ids: Sequence[str],
    probs: Sequence[Sequence[float]],
    classes: Sequence[str],
    output_path: str | Path,
) -> Path:
    """Write normalized probability matrix CSV ('id' + class columns summing to 1.0)."""
    if len(ids) != len(probs):
        raise ValueError("ids and probs must have equal length.")
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", *classes])
        for sid, row in zip(ids, probs):
            nr = _normalize_probs_row(row)
            if len(nr) != len(classes):
                raise ValueError(f"Expected {len(classes)} probability columns, got {len(nr)}.")
            w.writerow([str(sid), *[f"{p:.8f}" for p in nr]])
    return out


def validate_probability_csv(
    path: str | Path,
    classes: Sequence[str],
    sum_tol: float = 1e-4,
) -> dict[str, Any]:
    p = Path(path)
    if not p.exists():
        return {"valid": False, "rows": 0, "errors": [f"File not found: {p}"]}
    expected_header = ["id", *classes]
    errors: list[str] = []
    max_sum_err = 0.0
    rows = 0
    with p.open("r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        header = next(reader, [])
        if header != expected_header:
            return {"valid": False, "rows": 0, "errors": ["Header does not match ['id', *classes]."]}
        for r_idx, row in enumerate(reader, start=1):
            rows += 1
            if len(row) != len(expected_header):
                errors.append(f"Row {r_idx}: wrong column count {len(row)}.")
                continue
            vals: list[float] = []
            bad_num = False
            for raw_v in row[1:]:
                try:
                    fv = float(raw_v)
                except ValueError:
                    bad_num = True
                    break
                if not math.isfinite(fv) or fv < -1e-9 or fv > 1.0 + 1e-9:
                    bad_num = True
                    break
                vals.append(fv)
            if bad_num:
                errors.append(f"Row {r_idx}: NaN/Inf/out-of-range probability.")
                continue
            s_err = abs(sum(vals) - 1.0)
            if s_err > max_sum_err:
                max_sum_err = s_err
            if s_err > sum_tol:
                errors.append(f"Row {r_idx}: probabilities sum to {sum(vals):.6f} (tol={sum_tol}).")
    return {
        "valid": len(errors) == 0,
        "rows": rows,
        "max_sum_error": max_sum_err,
        "errors": errors[:10],
    }


# --- Synthetic Cross-Prompt Multi-LLM Benchmark (OFFLINE TESTING ONLY) ---

_SYNTHETIC_PROMPTS: tuple[tuple[str, str, str, str], ...] = (
    ("p01", "quantum entanglement", "nonlocal correlations", "bell tests"),
    ("p02", "urban cycling networks", "commuter safety", "protected lanes"),
    ("p03", "roman concrete", "marine durability", "volcanic ash"),
    ("p04", "sleep consolidation", "synaptic pruning", "memory retention"),
    ("p05", "compilers and parsing", "abstract syntax trees", "type inference"),
    ("p06", "tidal energy turbines", "estuary ecosystems", "rotor fatigue"),
    ("p07", "fermentation chemistry", "lactic acid bacteria", "flavor esters"),
    ("p08", "stochastic gradient noise", "flat minima", "generalization bounds"),
    ("p09", "coral reef resilience", "thermal bleaching", "symbiotic algae"),
    ("p10", "cartographic projections", "area distortion", "spherical geometry"),
    ("p11", "medieval guild records", "price stability", "apprenticeship oaths"),
    ("p12", "battery thermal runaway", "separator failure", "electrolyte venting"),
    ("p13", "byzantine fault tolerance", "quorum intersections", "network partitions"),
    ("p14", "migratory bird navigation", "magnetoreception", "polarized twilight"),
    ("p15", "baroque counterpoint", "voice independence", "harmonic resolution"),
    ("p16", "hydroponic lettuce", "dissolved oxygen", "nutrient equilibrium"),
)

# Deliberately subtle, distinct forensic/stylometric profiles per official model label.
# Every model answers the EXACT SAME prompt topics so topic leakage cannot cheat.
_SYNTHETIC_STYLE_PROFILES: dict[str, dict[str, Any]] = {
    "gpt-5.5": {"opener": "In practice,", "conn": "Furthermore,", "punct": "—", "md": "plain", "contr": True, "end": "Ultimately, balance matters.", "lex": ("practical", "steady", "clear"), "burst": "med"},
    "gpt-5.6-luna": {"opener": "Short version:", "conn": "Meanwhile,", "punct": "—", "md": "bullet", "contr": True, "end": "That's the core tradeoff.", "lex": ("crisp", "lean", "bright"), "burst": "short"},
    "gpt-5.6-sol": {"opener": "Consider the core mechanism:", "conn": "Crucially,", "punct": ":", "md": "bold", "contr": False, "end": "In short, structure governs outcome.", "lex": ("exact", "rigorous", "direct"), "burst": "long"},
    "gpt-5.6-terra": {"opener": "Viewed systematically,", "conn": "Additionally,", "punct": ";", "md": "numbered", "contr": False, "end": "Hence design choices compound.", "lex": ("grounded", "durable", "layered"), "burst": "med"},
    "gpt-6-astra": {"opener": "Look closely at the constraint.", "conn": "Yet", "punct": "—", "md": "plain", "contr": True, "end": "Precision beats speculation.", "lex": ("sharp", "compact", "focused"), "burst": "short"},
    "gemini-3.1-pro-preview": {"opener": "To examine this thoroughly,", "conn": "Moreover,", "punct": ":", "md": "heading", "contr": False, "end": "In summary, evidence remains decisive.", "lex": ("comprehensive", "analytical", "notable"), "burst": "long"},
    "gemini-3.6-flash": {"opener": "Here is how it works:", "conn": "Also,", "punct": ",", "md": "bullet", "contr": True, "end": "Keep the feedback loop tight!", "lex": ("quick", "simple", "handy"), "burst": "short"},
    "gemini-3.7-flash": {"opener": "Quick overview —", "conn": "Next,", "punct": "–", "md": "bold", "contr": True, "end": "Easy win when tuned well.", "lex": ("fluid", "tidy", "brisk"), "burst": "short"},
    "gemini-3.8-flash": {"opener": "Let's unpack the key point:", "conn": "Importantly,", "punct": "—", "md": "bullet", "contr": True, "end": "Bottom line: measure before scaling.", "lex": ("snappy", "vivid", "clean"), "burst": "med"},
    "claude-fable-5": {"opener": "There is something quietly revealing about", "conn": "Still,", "punct": "—", "md": "plain", "contr": True, "end": "Perhaps that ambiguity is the point.", "lex": ("gentle", "reflective", "nuanced"), "burst": "long"},
    "claude-opus-4-6": {"opener": "It is worth noting that", "conn": "Nevertheless,", "punct": ";", "md": "plain", "contr": False, "end": "What follows is therefore tentative.", "lex": ("careful", "nuanced", "intricate"), "burst": "long"},
    "claude-opus-4-8": {"opener": "At its core,", "conn": "That said,", "punct": "—", "md": "plain", "contr": False, "end": "The tension resists easy slogans.", "lex": ("measured", "delicate", "candid"), "burst": "med"},
    "claude-opus-5": {"opener": "Rather than treating this simply,", "conn": "Conversely,", "punct": ";", "md": "blockquote", "contr": False, "end": "Notice how each assumption shifts weight.", "lex": ("subtle", "rigorous", "honest"), "burst": "long"},
    "claude-sonnet-5": {"opener": "Put simply,", "conn": "However,", "punct": "—", "md": "plain", "contr": True, "end": "It's worth testing both paths.", "lex": ("balanced", "thoughtful", "plain"), "burst": "med"},
    "qwen3.8-max": {"opener": "Specifically,", "conn": "Consequently,", "punct": ";", "md": "numbered", "contr": False, "end": "Therefore, verification stays essential.", "lex": ("systematic", "explicit", "formal"), "burst": "med"},
    "glm-5.3": {"opener": "From a structural standpoint,", "conn": "Furthermore,", "punct": ":", "md": "heading", "contr": False, "end": "Overall, reliability drives adoption.", "lex": ("robust", "orderly", "complete"), "burst": "long"},
    "glm-5.3-flash": {"opener": "Key takeaway:", "conn": "Plus,", "punct": "--", "md": "inline_code", "contr": True, "end": "Fast checks catch drift early.", "lex": ("agile", "direct", "concise"), "burst": "short"},
    "kimi-k3": {"opener": "Observe the interplay:", "conn": "Notably,", "punct": "…", "md": "italic", "contr": False, "end": "Thus the tapestry sharpens with context.", "lex": ("coherent", "lucid", "intricate"), "burst": "long"},
}


def generate_synthetic_llm_benchmark(
    n_prompts: int = 12,
    classes: Sequence[str] | None = None,
    seed: int = 42,
) -> list[dict[str, str]]:
    """Generate deterministic SYNTHETIC_LOCAL_BENCHMARK_ONLY dataset across prompts & models.

    Every selected model answers every prompt so StratifiedGroupKFold(prompt_id)
    truly tests unseen-prompt stylometric generalization (zero topic memorization).
    """
    rng = random.Random(seed)
    chosen_classes = list(classes) if classes is not None else list(OFFICIAL_MODEL_CLASSES)
    prompts = list(_SYNTHETIC_PROMPTS[: min(len(_SYNTHETIC_PROMPTS), max(2, n_prompts))])
    while len(prompts) < n_prompts:
        idx = len(prompts) + 1
        base = _SYNTHETIC_PROMPTS[idx % len(_SYNTHETIC_PROMPTS)]
        prompts.append((f"p{idx:02d}", base[1], base[2], base[3]))

    rows: list[dict[str, str]] = []
    rec_id = 0
    for pid, topic, sub_a, sub_b in prompts:
        for model in chosen_classes:
            prof = _SYNTHETIC_STYLE_PROFILES[model]
            # Inject realistic cross-prompt stochastic drift so no single cue is 100% deterministic
            opener = prof["opener"] if rng.random() > 0.35 else rng.choice(
                ["Overall,", "In brief,", "Consider how", "Looking closer,"]
            )
            conn = prof["conn"] if rng.random() > 0.35 else rng.choice(
                ["Still,", "Also,", "Yet,", "Then,"]
            )
            punc = prof["punct"] if rng.random() > 0.25 else rng.choice([",", "—", ";", ":"])
            end_line = prof["end"] if rng.random() > 0.40 else rng.choice(
                ["Context shapes every outcome.", "Tradeoffs remain unavoidable.", "Testing clarifies the tradeoff."]
            )
            adj1, adj2, adj3 = prof["lex"]
            if rng.random() < 0.35:
                adj2 = rng.choice(["clear", "subtle", "steady", "practical"])
            contr = prof["contr"] if rng.random() > 0.20 else (not prof["contr"])
            it_is = "it's" if contr else "it is"
            do_not = "don't" if contr else "do not"
            noise_word = rng.choice(["sometimes", "often", "rarely", "arguably"])
            clause_extra = rng.choice(
                [
                    "under real constraints",
                    "across shifting regimes",
                    "in controlled comparisons",
                    "over longer horizons",
                ]
            )
            if prof["burst"] == "short":
                core = (
                    f"{opener} {topic} hinges on {sub_a}. "
                    f"Keep {sub_b} {adj1}{punc} skip noise. "
                    f"{conn} {it_is} {noise_word} {adj2} {clause_extra}. "
                    f"Engineers {do_not} miss {adj3} signals."
                )
            elif prof["burst"] == "long":
                core = (
                    f"{opener} {topic} reveals an {adj1} relationship with {sub_a}{punc} "
                    f"one that remains {noise_word} underestimated {clause_extra} because {sub_b} "
                    f"quietly reshapes every boundary condition. {conn} when analysts trace "
                    f"the underlying dynamics carefully, {it_is} clear that they {do_not} reduce cleanly "
                    f"to a single {adj2} parameter, demanding a {adj3} reading of both causes and effects."
                )
            else:
                core = (
                    f"{opener} {topic} depends strongly on {sub_a}{punc} "
                    f"particularly when {sub_b} shifts {clause_extra}. "
                    f"{conn} {it_is} {noise_word} {adj1}, yet careful tests show "
                    f"teams {do_not} lose {adj2} control if they track {adj3} indicators."
                )

            md_kind = prof["md"] if rng.random() > 0.25 else "plain"
            if md_kind == "bullet":
                body = f"{core}\n- Focus: {sub_a}\n- Check: {sub_b}\n{end_line}"
            elif md_kind == "numbered":
                body = f"{core}\n1. Inspect {sub_a}.\n2. Verify {sub_b}.\n{end_line}"
            elif md_kind == "bold":
                body = f"{core} **Key factor:** {sub_a} and **risk:** {sub_b}. {end_line}"
            elif md_kind == "heading":
                body = f"## Overview\n{core}\n### Takeaway\n{end_line}"
            elif md_kind == "blockquote":
                body = f"{core}\n> {sub_a} interacts continuously with {sub_b}.\n{end_line}"
            elif md_kind == "inline_code":
                body = f"{core} Track `{sub_a.replace(' ', '_')}` vs `{sub_b.replace(' ', '_')}`. {end_line}"
            elif md_kind == "italic":
                body = f"{core} Notice *{sub_a}* beside *{sub_b}*. {end_line}"
            else:
                body = f"{core} {end_line}"

            rows.append(
                {
                    "id": f"syn_{rec_id:04d}",
                    "prompt_id": pid,
                    "text": body,
                    "model": model,
                }
            )
            rec_id += 1
    return rows


# --- End-to-End Leak-Free CV Runner ---


def run_cv_experiment(
    texts: Sequence[str],
    y_labels: Sequence[str],
    groups: Sequence[str] | None = None,
    n_splits: int = 5,
    classes: Sequence[str] | None = None,
    view_factories: Sequence[Callable[[], Any]] | None = None,
    seed: int = 42,
    dataset_tag: str = "UNSPECIFIED",
) -> tuple[dict[str, Any], MultiViewStackingEnsemble, list[list[float]]]:
    """Run strict leak-free CV, optimize blend & calibration on OOF, refit full ensemble."""
    class_list, _, y_idx = _encode_labels(y_labels, classes=classes)
    n_samples = len(texts)
    n_classes = len(class_list)
    factories = list(view_factories) if view_factories is not None else default_view_factories(seed=seed)
    n_views = len(factories)

    if groups is not None:
        folds = stratified_group_kfold_indices(y_labels, groups, n_splits=n_splits, seed=seed)
        leakage = check_zero_group_leakage(folds, groups)
        splitter_name = "StratifiedGroupKFold"
    else:
        folds = stratified_kfold_indices(y_labels, n_splits=n_splits, seed=seed)
        leakage = 0
        splitter_name = "StratifiedKFold"

    oof_view_probs: list[list[list[float]]] = [
        [[0.0] * n_classes for _ in range(n_samples)] for _ in range(n_views)
    ]
    view_names: list[str] = [""] * n_views

    for fold_idx, (tr_idx, va_idx) in enumerate(folds):
        tr_texts = [texts[i] for i in tr_idx]
        tr_y = [y_idx[i] for i in tr_idx]
        va_texts = [texts[i] for i in va_idx]
        for v_idx, factory in enumerate(factories):
            model = factory()
            if fold_idx == 0:
                view_names[v_idx] = getattr(model, "name", model.__class__.__name__)
            model.fit(tr_texts, tr_y, n_classes=n_classes)
            preds_p = model.predict_proba(va_texts)
            for local_i, orig_i in enumerate(va_idx):
                oof_view_probs[v_idx][orig_i] = _normalize_probs_row(preds_p[local_i])

    # Per-view OOF metrics
    per_view_metrics: dict[str, dict[str, float]] = {}
    for v_idx in range(n_views):
        vp = oof_view_probs[v_idx]
        pred_labels = [class_list[max(range(n_classes), key=lambda c: r[c])] for r in vp]
        per_view_metrics[view_names[v_idx]] = {
            "balanced_accuracy": round(balanced_accuracy_score(y_labels, pred_labels, class_list), 6),
            "accuracy": round(accuracy_score(y_labels, pred_labels), 6),
            "macro_f1": round(macro_f1_score(y_labels, pred_labels, class_list), 6),
            "log_loss": round(multiclass_log_loss(y_labels, vp, class_list), 6),
        }

    # Build ensemble strictly from OOF probs, then refit on all data
    ensemble = MultiViewStackingEnsemble(view_factories=factories, seed=seed)
    cal_oof_probs = ensemble.fit_from_oof(texts, y_labels, oof_view_probs, classes=class_list)

    raw_blended = _blend_probability_matrices(oof_view_probs, ensemble.weights_)
    raw_pred_labels = [class_list[max(range(n_classes), key=lambda c: r[c])] for r in raw_blended]
    cal_argmax_labels = [class_list[max(range(n_classes), key=lambda c: r[c])] for r in cal_oof_probs]
    ba_opt_idxs = ensemble.ba_calibrator_.predict_indices(cal_oof_probs)
    ba_opt_labels = [class_list[i] for i in ba_opt_idxs]

    # Fold-by-fold Balanced Accuracy
    fold_bas: list[float] = []
    for _, va_idx in folds:
        fy_t = [y_labels[i] for i in va_idx]
        fy_p = [ba_opt_labels[i] for i in va_idx]
        fold_bas.append(balanced_accuracy_score(fy_t, fy_p, class_list))
    mean_fold_ba = sum(fold_bas) / len(fold_bas)
    std_fold_ba = math.sqrt(sum((x - mean_fold_ba) ** 2 for x in fold_bas) / len(fold_bas))

    report: dict[str, Any] = {
        "dataset_tag": dataset_tag,
        "splitter": splitter_name,
        "n_splits": n_splits,
        "n_samples": n_samples,
        "n_classes": n_classes,
        "group_leakage_count": leakage,
        "random_baseline_balanced_accuracy": round(1.0 / n_classes, 6),
        "view_names": view_names,
        "view_weights": {name: round(w, 6) for name, w in zip(view_names, ensemble.weights_)},
        "meta_stacker_active": ensemble.meta_clf_ is not None,
        "per_view_oof": per_view_metrics,
        "oof_raw_blend": {
            "balanced_accuracy": round(balanced_accuracy_score(y_labels, raw_pred_labels, class_list), 6),
            "accuracy": round(accuracy_score(y_labels, raw_pred_labels), 6),
            "macro_f1": round(macro_f1_score(y_labels, raw_pred_labels, class_list), 6),
            "log_loss": round(multiclass_log_loss(y_labels, raw_blended, class_list), 6),
            "brier": round(brier_score_multiclass(y_labels, raw_blended, class_list), 6),
        },
        "oof_temp_calibrated": {
            "temperature": round(ensemble.temp_scaler_.temperature_, 6),
            "balanced_accuracy": round(balanced_accuracy_score(y_labels, cal_argmax_labels, class_list), 6),
            "log_loss": round(multiclass_log_loss(y_labels, cal_oof_probs, class_list), 6),
            "brier": round(brier_score_multiclass(y_labels, cal_oof_probs, class_list), 6),
        },
        "oof_final_ba_calibrated": {
            "balanced_accuracy": round(balanced_accuracy_score(y_labels, ba_opt_labels, class_list), 6),
            "accuracy": round(accuracy_score(y_labels, ba_opt_labels), 6),
            "macro_f1": round(macro_f1_score(y_labels, ba_opt_labels, class_list), 6),
            "fold_mean_balanced_accuracy": round(mean_fold_ba, 6),
            "fold_std_balanced_accuracy": round(std_fold_ba, 6),
            "multipliers": {c: round(m, 4) for c, m in zip(class_list, ensemble.ba_calibrator_.multipliers_)},
        },
        "per_class_recall": {
            c: round(v, 4)
            for c, v in per_class_recall(y_labels, ba_opt_labels, class_list).items()
        },
    }
    return report, ensemble, cal_oof_probs


def _load_kaggle_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="NameThatLLM FingerprintKit CV & Submission CLI")
    parser.add_argument("--mode", choices=["synthetic", "kaggle"], default="synthetic")
    parser.add_argument("--data-dir", type=str, default="", help="Directory with train.csv and test.csv (kaggle mode)")
    parser.add_argument("--output-dir", type=str, default="./llm_fingerprint_out")
    parser.add_argument("--n-splits", type=int, default=4)
    parser.add_argument("--n-prompts", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(list(argv) if argv is not None else None)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == "synthetic":
        rows = generate_synthetic_llm_benchmark(n_prompts=args.n_prompts, seed=args.seed)
        texts = [r["text"] for r in rows]
        y = [r["model"] for r in rows]
        groups = [r["prompt_id"] for r in rows]
        ids = [r["id"] for r in rows]
        report, ensemble, oof_probs = run_cv_experiment(
            texts,
            y,
            groups=groups,
            n_splits=args.n_splits,
            classes=OFFICIAL_MODEL_CLASSES,
            seed=args.seed,
            dataset_tag="SYNTHETIC_LOCAL_BENCHMARK_ONLY",
        )
        oof_preds = [
            ensemble.classes_[i]
            for i in ensemble.ba_calibrator_.predict_indices(oof_probs)
        ]
        pq_path = write_submission_parquet(ids, oof_preds, out_dir / "submission.parquet")
        prob_path = write_probability_csv(ids, oof_probs, ensemble.classes_, out_dir / "submission_probs.csv")
        report["submission_parquet_check"] = validate_submission_parquet(pq_path, expected_ids=ids)
        report["submission_probs_check"] = validate_probability_csv(prob_path, ensemble.classes_)
    else:
        data_dir = Path(args.data_dir)
        train_rows = _load_kaggle_csv(data_dir / "train.csv")
        test_rows = _load_kaggle_csv(data_dir / "test.csv")
        tr_texts = [r["text"] for r in train_rows]
        tr_y = [r["model"] for r in train_rows]
        tr_groups = [r["prompt_id"] for r in train_rows] if "prompt_id" in train_rows[0] else None
        te_ids = [r["id"] for r in test_rows]
        te_texts = [r["text"] for r in test_rows]
        classes = sorted(set(tr_y))
        report, ensemble, _ = run_cv_experiment(
            tr_texts,
            tr_y,
            groups=tr_groups,
            n_splits=args.n_splits,
            classes=classes,
            seed=args.seed,
            dataset_tag="OFFICIAL_KAGGLE_DATA",
        )
        te_probs = ensemble.predict_proba(te_texts, calibrated=True)
        te_preds = ensemble.predict(te_texts, use_ba_calibration=True)
        pq_path = write_submission_parquet(te_ids, te_preds, out_dir / "submission.parquet", allowed_labels=classes)
        prob_path = write_probability_csv(te_ids, te_probs, classes, out_dir / "submission_probs.csv")
        report["submission_parquet_check"] = validate_submission_parquet(pq_path, expected_ids=te_ids, allowed_labels=classes)
        report["submission_probs_check"] = validate_probability_csv(prob_path, classes)

    (out_dir / "cv_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({
        "dataset_tag": report["dataset_tag"],
        "splitter": report["splitter"],
        "group_leakage_count": report["group_leakage_count"],
        "oof_raw_blend_ba": report["oof_raw_blend"]["balanced_accuracy"],
        "oof_final_ba": report["oof_final_ba_calibrated"]["balanced_accuracy"],
        "oof_temp_logloss": report["oof_temp_calibrated"]["log_loss"],
        "parquet_valid": report["submission_parquet_check"]["valid"],
        "probs_valid": report["submission_probs_check"]["valid"],
    }, indent=2))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
