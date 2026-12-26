"""Comprehensive unit & pipeline test suite for NameThatLLM FingerprintKit (32 tests)."""

from __future__ import annotations

import ast
import json
import math
import re
import tempfile
import unittest
from pathlib import Path

from llm_fingerprint_kit import MODEL_FAMILIES, OFFICIAL_MODEL_CLASSES
from llm_fingerprint_kit.cv_pipeline import (
    accuracy_score,
    balanced_accuracy_score,
    brier_score_multiclass,
    check_zero_group_leakage,
    confusion_matrix,
    generate_synthetic_llm_benchmark,
    macro_f1_score,
    multiclass_log_loss,
    per_class_recall,
    run_cv_experiment,
    stratified_group_kfold_indices,
    stratified_kfold_indices,
    validate_probability_csv,
    validate_submission_csv,
    validate_submission_parquet,
    validate_submission_records,
    write_probability_csv,
    write_submission_csv,
    write_submission_parquet,
)
from llm_fingerprint_kit.ensemble import (
    BalancedAccuracyCalibrator,
    CharTfidfLinearView,
    MultiViewStackingEnsemble,
    StructPunctTfidfView,
    StylometryLinearView,
    TemperatureScaler,
    WordTfidfComplementNBView,
    optimize_simplex_weights,
)
from llm_fingerprint_kit.stylometry import (
    FEATURE_NAMES,
    NGramTfidfVectorizer,
    compute_mtld,
    extract_feature_matrix,
    extract_feature_vector,
    extract_function_word_signature,
    extract_stylometric_features,
)

ROOT_DIR = Path(__file__).resolve().parent.parent


class TestCompetitionSpec(unittest.TestCase):
    def test_01_official_18_model_classes(self) -> None:
        self.assertEqual(len(OFFICIAL_MODEL_CLASSES), 18)
        self.assertEqual(len(set(OFFICIAL_MODEL_CLASSES)), 18)
        for key in ("gpt-5.6-terra", "gemini-3.8-flash", "claude-fable-5", "qwen3.8-max", "glm-5.3", "kimi-k3"):
            self.assertIn(key, OFFICIAL_MODEL_CLASSES)

    def test_02_model_families_complete_mapping(self) -> None:
        self.assertEqual(set(MODEL_FAMILIES.keys()), set(OFFICIAL_MODEL_CLASSES))
        self.assertEqual(set(MODEL_FAMILIES.values()), {"openai", "google", "anthropic", "qwen", "zai", "moonshot"})


class TestStylometry(unittest.TestCase):
    def test_03_feature_count_exceeds_45(self) -> None:
        self.assertGreaterEqual(len(FEATURE_NAMES), 45)
        self.assertEqual(len(FEATURE_NAMES), len(set(FEATURE_NAMES)))

    def test_04_feature_dict_aligned_and_finite(self) -> None:
        sample = (
            "## Summary\nIt is worth noting — carefully; however — that models vary: "
            "they don't always converge.\n- Alpha\n- Beta\n**Key:** check `entropy`."
        )
        feats = extract_stylometric_features(sample)
        self.assertEqual(tuple(feats.keys()), FEATURE_NAMES)
        for k, v in feats.items():
            self.assertTrue(math.isfinite(v), f"Non-finite feature {k}: {v}")

    def test_05_empty_and_whitespace_edge_cases(self) -> None:
        for txt in ("", "   \n\t  "):
            vec = extract_feature_vector(txt)
            self.assertEqual(len(vec), len(FEATURE_NAMES))
            self.assertTrue(all(math.isfinite(v) for v in vec))
        self.assertEqual(extract_stylometric_features("")["word_count"], 0.0)

    def test_06_unicode_quotes_em_dash_ellipsis(self) -> None:
        txt = "“Wait” — she paused… then wrote ‘notes’ — twice; crisp: clean!"
        feats = extract_stylometric_features(txt)
        self.assertGreater(feats["em_dash_per_100w"], 10.0)
        self.assertGreater(feats["ellipsis_unicode_per_100w"], 5.0)
        self.assertGreater(feats["semicolon_per_100w"], 5.0)
        self.assertGreater(feats["colon_per_100w"], 5.0)
        self.assertAlmostEqual(feats["curly_quote_ratio"], 1.0, places=5)
        self.assertGreater(feats["non_ascii_ratio"], 0.0)

    def test_07_markdown_geometry_detection(self) -> None:
        txt = "# Title\n- item one\n- item two\n1. step\n> quote\nUse **bold**, *italic*, and `code`."
        feats = extract_stylometric_features(txt)
        self.assertGreater(feats["heading_line_ratio"], 0.0)
        self.assertGreater(feats["bullet_line_ratio"], 0.0)
        self.assertGreater(feats["numbered_line_ratio"], 0.0)
        self.assertGreater(feats["blockquote_ratio"], 0.0)
        self.assertGreater(feats["bold_per_100w"], 0.0)
        self.assertGreater(feats["italic_per_100w"], 0.0)
        self.assertGreater(feats["code_marker_per_100w"], 0.0)

    def test_08_burstiness_distinguishes_uniform_vs_varied_sentences(self) -> None:
        uniform = "One two three four. Five six seven eight. Nine ten eleven twelve."
        varied = "Stop. Now consider a remarkably long analytical sentence spanning quite a lot of careful clauses and subtle conditions across domains. Go!"
        fu = extract_stylometric_features(uniform)
        fv = extract_stylometric_features(varied)
        self.assertGreater(fv["sent_burstiness_words"], fu["sent_burstiness_words"])
        self.assertGreater(fv["sent_len_cv_words"], fu["sent_len_cv_words"])

    def test_09_mtld_and_lexical_diversity(self) -> None:
        repetitive = ("the cat sat on the mat " * 8).split()
        diverse = [f"token{i}" for i in range(48)]
        self.assertGreater(compute_mtld(diverse), compute_mtld(repetitive))

    def test_10_zlib_compression_ratio_distinguishes_repetition(self) -> None:
        rep = "alpha beta gamma delta " * 20
        rich = (
            "Astronomers calibrate spectrographs carefully while biologists catalog reef symbionts; "
            "historians cross-check medieval charters, whereas engineers verify thermal separators."
        )
        self.assertLess(
            extract_stylometric_features(rep)["zlib_ratio"],
            extract_stylometric_features(rich)["zlib_ratio"],
        )

    def test_11_template_phrases_contractions_and_pivot(self) -> None:
        txt = (
            "It is worth noting that it's not just faster but clearer; "
            "delve into the nuanced tapestry, and don't overlook pivotal constraints."
        )
        feats = extract_stylometric_features(txt)
        self.assertGreater(feats["template_phrase_per_100w"], 10.0)
        self.assertGreater(feats["contraction_ratio"], 0.05)
        self.assertGreaterEqual(feats["not_but_pivot_count"], 1.0)

    def test_12_function_word_signature_sums_le_one(self) -> None:
        sig = extract_function_word_signature("The quick brown fox jumps over the lazy dog in the yard.")
        self.assertGreater(sig["the"], 0.2)
        self.assertLessEqual(sum(sig.values()), 1.0 + 1e-9)

    def test_13_extract_feature_matrix_shape(self) -> None:
        mat = extract_feature_matrix(["Short text one.", "Another text — slightly longer; with two parts."])
        self.assertEqual(len(mat), 2)
        self.assertEqual(len(mat[0]), len(FEATURE_NAMES))


class TestTfidfVectorizer(unittest.TestCase):
    def test_14_char_wb_l2_normalized_and_unseen_safe(self) -> None:
        vec = NGramTfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=1, max_features=300)
        X_tr = vec.fit_transform(["alpha beta gamma", "beta gamma delta"])
        for row in X_tr:
            norm = math.sqrt(sum(v * v for v in row.values()))
            self.assertAlmostEqual(norm, 1.0, places=6)
        vocab_before = dict(vec.vocabulary_)
        X_te = vec.transform(["zzzzzzzzzz qqqqqq"])
        self.assertEqual(vocab_before, vec.vocabulary_)  # no test leakage
        self.assertEqual(X_te[0], {})

    def test_15_word_and_struct_analyzers(self) -> None:
        corpus = ["Hello — world; test!", "Another: phrase, here..."]
        w_vec = NGramTfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=1).fit(corpus)
        s_vec = NGramTfidfVectorizer(analyzer="struct", ngram_range=(1, 2), min_df=1).fit(corpus)
        self.assertIn("—", s_vec.vocabulary_)
        self.assertGreater(len(w_vec.vocabulary_), len(s_vec.vocabulary_))

    def test_16_transform_before_fit_raises(self) -> None:
        with self.assertRaises(RuntimeError):
            NGramTfidfVectorizer().transform(["hello"])


class TestMetricsAndSplits(unittest.TestCase):
    def test_17_balanced_accuracy_exact_hand_calc(self) -> None:
        # Class A: 3/4 correct (0.75), Class B: 1/2 correct (0.50), Class C: 0/1 (0.0)
        y_t = ["A", "A", "A", "A", "B", "B", "C"]
        y_p = ["A", "A", "A", "B", "B", "A", "A"]
        self.assertAlmostEqual(balanced_accuracy_score(y_t, y_p), (0.75 + 0.5 + 0.0) / 3.0, places=6)
        self.assertAlmostEqual(accuracy_score(y_t, y_p), 4.0 / 7.0, places=6)
        rec = per_class_recall(y_t, y_p)
        self.assertAlmostEqual(rec["A"], 0.75, places=6)
        self.assertAlmostEqual(rec["B"], 0.50, places=6)
        self.assertAlmostEqual(rec["C"], 0.00, places=6)

    def test_18_macro_f1_log_loss_brier_confusion(self) -> None:
        y_t = ["A", "B"]
        y_p = ["A", "B"]
        self.assertAlmostEqual(macro_f1_score(y_t, y_p), 1.0, places=6)
        probs = [[0.9, 0.1], [0.2, 0.8]]
        expected_ll = -(math.log(0.9) + math.log(0.8)) / 2.0
        self.assertAlmostEqual(multiclass_log_loss(y_t, probs, ["A", "B"]), expected_ll, places=6)
        expected_brier = ((0.1 ** 2 + 0.1 ** 2) + (0.2 ** 2 + 0.2 ** 2)) / 2.0
        self.assertAlmostEqual(brier_score_multiclass(y_t, probs, ["A", "B"]), expected_brier, places=6)
        self.assertEqual(confusion_matrix(y_t, y_p, ["A", "B"]), [[1, 0], [0, 1]])

    def test_19_stratified_group_kfold_zero_leakage(self) -> None:
        rows = generate_synthetic_llm_benchmark(n_prompts=12, seed=7)
        y = [r["model"] for r in rows]
        g = [r["prompt_id"] for r in rows]
        folds = stratified_group_kfold_indices(y, g, n_splits=4, seed=7)
        self.assertEqual(check_zero_group_leakage(folds, g), 0)
        seen_val = []
        for _, va in folds:
            seen_val.extend(va)
        self.assertEqual(sorted(seen_val), list(range(len(rows))))

    def test_20_stratified_kfold_fallback_coverage(self) -> None:
        y = ["A", "A", "A", "B", "B", "B", "C", "C", "C"]
        folds = stratified_kfold_indices(y, n_splits=3, seed=11)
        for tr, va in folds:
            self.assertEqual(len(set(tr) & set(va)), 0)
            self.assertEqual(len(va), 3)


class TestModelsAndCalibration(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.rows = generate_synthetic_llm_benchmark(n_prompts=10, seed=42)
        cls.texts = [r["text"] for r in cls.rows]
        cls.labels = [r["model"] for r in cls.rows]
        cls.groups = [r["prompt_id"] for r in cls.rows]
        cls.ids = [r["id"] for r in cls.rows]
        cls.c2i = {c: i for i, c in enumerate(OFFICIAL_MODEL_CLASSES)}
        cls.y_idx = [cls.c2i[l] for l in cls.labels]

    def test_21_individual_views_output_valid_simplex(self) -> None:
        tr_idx = [i for i, g in enumerate(self.groups) if g not in {"p09", "p10"}]
        va_idx = [i for i, g in enumerate(self.groups) if g in {"p09", "p10"}]
        tr_t = [self.texts[i] for i in tr_idx]
        tr_y = [self.y_idx[i] for i in tr_idx]
        va_t = [self.texts[i] for i in va_idx]
        va_lab = [self.labels[i] for i in va_idx]
        for view in (
            CharTfidfLinearView(max_features=1200, epochs=12, seed=1),
            WordTfidfComplementNBView(max_features=1200),
            StylometryLinearView(epochs=140, seed=2),
            StructPunctTfidfView(max_features=600, epochs=12, seed=3),
        ):
            view.fit(tr_t, tr_y, n_classes=18)
            probs = view.predict_proba(va_t)
            for row in probs:
                self.assertEqual(len(row), 18)
                self.assertAlmostEqual(sum(row), 1.0, places=5)
                self.assertTrue(all(math.isfinite(p) and 0.0 <= p <= 1.0 for p in row))
            preds = [OFFICIAL_MODEL_CLASSES[max(range(18), key=lambda c: r[c])] for r in probs]
            self.assertGreater(balanced_accuracy_score(va_lab, preds), 0.30)

    def test_22_temperature_scaler_reduces_overconfident_logloss(self) -> None:
        y = [0, 1, 2, 0, 1, 2]
        # Deliberately overconfident noisy probabilities
        probs = [
            [0.98, 0.01, 0.01],
            [0.95, 0.04, 0.01],  # wrong confident!
            [0.01, 0.01, 0.98],
            [0.97, 0.02, 0.01],
            [0.02, 0.96, 0.02],
            [0.95, 0.02, 0.03],  # wrong confident!
        ]
        ll_before = multiclass_log_loss(["a", "b", "c", "a", "b", "c"], probs, ["a", "b", "c"])
        scaler = TemperatureScaler().fit(y, probs)
        self.assertGreater(scaler.temperature_, 1.0)
        cal = scaler.transform(probs)
        ll_after = multiclass_log_loss(["a", "b", "c", "a", "b", "c"], cal, ["a", "b", "c"])
        self.assertLess(ll_after, ll_before)

    def test_23_balanced_accuracy_calibrator_improves_biased_preds(self) -> None:
        # Minority class 1 consistently scores slightly below dominant class 0
        y_idx = [0, 0, 0, 0, 0, 0, 1, 1]
        probs = [
            [0.85, 0.15],
            [0.82, 0.18],
            [0.80, 0.20],
            [0.78, 0.22],
            [0.75, 0.25],
            [0.70, 0.30],
            [0.54, 0.46],
            [0.52, 0.48],
        ]
        raw_preds = [max(range(2), key=lambda c: r[c]) for r in probs]
        raw_ba = balanced_accuracy_score([str(i) for i in y_idx], [str(i) for i in raw_preds])
        cal = BalancedAccuracyCalibrator().fit(y_idx, probs, n_classes=2)
        opt_preds = cal.predict_indices(probs)
        opt_ba = balanced_accuracy_score([str(i) for i in y_idx], [str(i) for i in opt_preds])
        self.assertGreater(opt_ba, raw_ba)
        self.assertTrue(all(0.5 <= m <= 2.0 for m in cal.multipliers_))

    def test_24_simplex_weights_valid(self) -> None:
        v1 = [[0.9, 0.1], [0.2, 0.8], [0.8, 0.2], [0.1, 0.9]]
        v2 = [[0.4, 0.6], [0.6, 0.4], [0.5, 0.5], [0.5, 0.5]]
        w = optimize_simplex_weights([0, 1, 0, 1], [v1, v2], n_classes=2)
        self.assertAlmostEqual(sum(w), 1.0, places=6)
        self.assertTrue(all(v >= 0.0 for v in w))
        self.assertGreater(w[0], w[1])

    def test_25_ensemble_end_to_end_determinism_and_high_ba(self) -> None:
        r1, ens1, _ = run_cv_experiment(
            self.texts, self.labels, groups=self.groups, n_splits=4,
            classes=OFFICIAL_MODEL_CLASSES, seed=42,
            dataset_tag="SYNTHETIC_LOCAL_BENCHMARK_ONLY",
        )
        r2, _, _ = run_cv_experiment(
            self.texts, self.labels, groups=self.groups, n_splits=4,
            classes=OFFICIAL_MODEL_CLASSES, seed=42,
            dataset_tag="SYNTHETIC_LOCAL_BENCHMARK_ONLY",
        )
        self.assertEqual(r1["group_leakage_count"], 0)
        self.assertEqual(r1["oof_final_ba_calibrated"]["balanced_accuracy"], r2["oof_final_ba_calibrated"]["balanced_accuracy"])
        # 18-class random chance is 0.0556; synthetic cross-prompt benchmark must strongly exceed it
        self.assertGreater(r1["oof_final_ba_calibrated"]["balanced_accuracy"], 0.80)
        preds = ens1.predict(self.texts[:18])
        self.assertTrue(all(p in OFFICIAL_MODEL_CLASSES for p in preds))


class TestSubmissionAndArtifacts(unittest.TestCase):
    def test_26_submission_parquet_roundtrip_valid(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "submission.parquet"
            ids = [f"id_{i}" for i in range(18)]
            preds = list(OFFICIAL_MODEL_CLASSES)
            write_submission_parquet(ids, preds, p)
            rep = validate_submission_parquet(p, expected_ids=ids)
            self.assertTrue(rep["valid"], rep)
            self.assertEqual(rep["rows"], 18)
            self.assertEqual(rep["unique_labels_predicted"], 18)

    def test_27_submission_validator_rejects_bad_data(self) -> None:
        # Unknown label
        self.assertFalse(validate_submission_records(["1"], ["not-a-real-llm"])["valid"])
        # Duplicate ID
        self.assertFalse(validate_submission_records(["1", "1"], ["gpt-5.5", "kimi-k3"])["valid"])
        # Null/empty
        self.assertFalse(validate_submission_records(["1"], [""])["valid"])
        self.assertFalse(validate_submission_records(["1"], [float("nan")])["valid"])  # type: ignore[list-item]
        # Mismatched expected IDs
        self.assertFalse(validate_submission_records(["1"], ["gpt-5.5"], expected_ids=["2"])["valid"])

    def test_28_submission_csv_roundtrip_valid(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "submission.csv"
            ids = ["a", "b"]
            write_submission_csv(ids, ["gpt-5.5", "kimi-k3"], p)
            self.assertTrue(validate_submission_csv(p, expected_ids=ids)["valid"])

    def test_29_probability_csv_valid_and_rejects_bad_sum(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "probs.csv"
            classes = ["gpt-5.5", "kimi-k3", "glm-5.3"]
            write_probability_csv(["x", "y"], [[0.7, 0.2, 0.1], [0.2, 0.3, 0.5]], classes, p)
            rep = validate_probability_csv(p, classes)
            self.assertTrue(rep["valid"], rep)
            bad = Path(td) / "bad_probs.csv"
            bad.write_text("id,gpt-5.5,kimi-k3,glm-5.3\nx,0.5,0.5,0.5\n", encoding="utf-8")
            self.assertFalse(validate_probability_csv(bad, classes)["valid"])

    def test_30_notebook_schema_and_syntax_valid(self) -> None:
        nb_path = ROOT_DIR / "notebooks" / "name_that_llm_kaggle_starter.ipynb"
        self.assertTrue(nb_path.exists())
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        self.assertEqual(nb.get("nbformat"), 4)
        self.assertGreaterEqual(len(nb.get("cells", [])), 5)
        all_code = ""
        for idx, cell in enumerate(nb["cells"]):
            if cell["cell_type"] == "code":
                src = "".join(cell["source"])
                cleaned_lines = [
                    line for line in src.splitlines()
                    if not line.lstrip().startswith(("!", "%"))
                ]
                ast.parse("\n".join(cleaned_lines), filename=f"cell_{idx}.py")
                all_code += "\n" + src
        for marker in ("submission.parquet", "StratifiedGroupKFold", "balanced_accuracy"):
            self.assertIn(marker, all_code)

    def test_31_law9_zero_private_leaks_in_mit_files(self) -> None:
        forbidden = (
            re.compile("pop" + "zi", re.IGNORECASE),
            re.compile(r"192\.168\.\d+\.\d+"),
            re.compile("EMA" + "_CORE", re.IGNORECASE),
            re.compile("EMA" + "_TREZOR", re.IGNORECASE),
            re.compile("hybrid" + r"\." + "token", re.IGNORECASE),
            re.compile("sk-" + r"[A-Za-z0-9]{20,}"),
        )
        scan_targets = [
            ROOT_DIR / "LICENSE",
            ROOT_DIR / "README.md",
            ROOT_DIR / "pyproject.toml",
            *(ROOT_DIR / "llm_fingerprint_kit").glob("*.py"),
            *(ROOT_DIR / "notebooks").glob("*.ipynb"),
            *(ROOT_DIR / "tests").glob("*.py"),
        ]
        for fp in scan_targets:
            text = fp.read_text(encoding="utf-8")
            for pat in forbidden:
                self.assertIsNone(pat.search(text), f"Forbidden pattern {pat.pattern} found in {fp}")

    def test_32_direct_ensemble_fit_and_predict(self) -> None:
        rows = generate_synthetic_llm_benchmark(n_prompts=4, classes=OFFICIAL_MODEL_CLASSES[:4], seed=9)
        ens = MultiViewStackingEnsemble(
            view_factories=[
                lambda: CharTfidfLinearView(max_features=400, epochs=10, seed=1),
                lambda: StylometryLinearView(epochs=80, seed=2),
            ],
            seed=9,
        )
        ens.fit([r["text"] for r in rows], [r["model"] for r in rows], classes=OFFICIAL_MODEL_CLASSES[:4])
        probs = ens.predict_proba([r["text"] for r in rows[:4]])
        for r in probs:
            self.assertAlmostEqual(sum(r), 1.0, places=5)
        preds = ens.predict([r["text"] for r in rows[:4]], use_ba_calibration=False)
        self.assertTrue(all(p in OFFICIAL_MODEL_CLASSES[:4] for p in preds))


if __name__ == "__main__":  # pragma: no cover
    unittest.main(verbosity=2)
