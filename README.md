# NameThatLLM FingerprintKit v1.0 (MIT)

Open-source stylometric and forensic authorship attribution pipeline designed for the Kaggle **[Name That LLM](https://www.kaggle.com/competitions/name-that-llm)** Featured Code Competition (`$50,000` total prize pool, top 10 equal prizes of `$5,000` each).

## Verified Competition Specification

- **URL:** `https://www.kaggle.com/competitions/name-that-llm`
- **Task:** Classify short unlabeled text passages (`~40–250` words) into the exact authoring model among **18 frontier LLMs** across 6 labs.
- **Primary Evaluation Metric:** **Balanced Accuracy** (macro-averaged per-class recall across all 18 classes).
- **Dataset Split Constraint:** Training rows (`train.csv`: `id`, `prompt_id`, `text`, `model`) share ~150 prompts across models; hidden test rows (`test.csv`: `id`, `text`) come from **unseen prompts**. Always validate with **`StratifiedGroupKFold(groups=prompt_id)`** to avoid topic leakage.
- **Submission Format:** Code Competition notebook with **Internet OFF** (`<= 9h` runtime) writing **`submission.parquet`** with exact columns `id` and `model` (no nulls, no duplicate IDs, labels restricted to the 18 official classes).
- **Key Deadlines:** Entry / Team Merger `2027-01-06`; Final Submission `2027-01-13 23:59 UTC` (`2027-01-14 00:59 CET`).
- **Winner License Obligation:** Winning solutions must be released under an OSI-approved open-source license (this repository uses **MIT**).

### Official 18 Target Classes

| Provider | Model Labels |
| :--- | :--- |
| OpenAI (5) | `gpt-5.5`, `gpt-5.6-luna`, `gpt-5.6-sol`, `gpt-5.6-terra`, `gpt-6-astra` |
| Google (4) | `gemini-3.1-pro-preview`, `gemini-3.6-flash`, `gemini-3.7-flash`, `gemini-3.8-flash` |
| Anthropic (5) | `claude-fable-5`, `claude-opus-4-6`, `claude-opus-4-8`, `claude-opus-5`, `claude-sonnet-5` |
| Qwen (1) | `qwen3.8-max` |
| Z.ai (2) | `glm-5.3`, `glm-5.3-flash` |
| Moonshot AI (1) | `kimi-k3` |

## Architecture

1. **`llm_fingerprint_kit/stylometry.py`**
   - **86 pure-mathematical stylometric & forensic features** (`FEATURE_NAMES`): character/word geometry, Goh–Barabási sentence burstiness, paragraph & Markdown syntax structure, punctuation signatures (`—`, `–`, `;`, `:`, curly vs straight quotes, ellipsis), lexical richness (TTR, Guiraud, Herdan, **MTLD**, hapax/dis-legomena), Shannon entropies, **`zlib` compression ratios**, repetition ratios, function-word ratios, and discourse/template cadence profiling.
   - Zero-leakage **`NGramTfidfVectorizer`** supporting `char_wb`, `char`, `word`, and dedicated punctuation/structure token views (`struct`).
2. **`llm_fingerprint_kit/ensemble.py`**
   - Pure-Python stdlib (with automatic optional `numpy` acceleration) multi-view classifiers:
     - `CharTfidfLinearClassifier` (L2-regularized multinomial softmax on subword char n-grams)
     - `ComplementNBClassifier` (Complement Naive Bayes on word n-grams & structural tokens)
     - `StylometryLinearClassifier` (standardized 86-feature dense L2 multinomial softmax)
   - **`MultiViewStackingEnsemble`**: Out-of-Fold simplex blend weights + optional stacked meta-learner.
   - **`TemperatureScaler`**: OOF scalar temperature optimization minimizing Multi-class Log-Loss.
   - **`BalancedAccuracyCalibrator`**: damped per-class multiplier tuning (`argmax_k w_k * p_k`) directly targeting **Balanced Accuracy**.
   - Optional `build_sklearn_stack_models()` helper for Kaggle environments with `scikit-learn` / `lightgbm`.
3. **`llm_fingerprint_kit/cv_pipeline.py`**
   - Leak-free **`stratified_group_kfold_indices`** (`prompt_id` grouping) with `stratified_kfold_indices` fallback and explicit `check_zero_group_leakage` assertion.
   - Pure-stdlib exact metrics: `balanced_accuracy_score`, `macro_f1_score`, `accuracy_score`, `multiclass_log_loss`, `brier_score_multiclass`, `per_class_recall`, `confusion_matrix`.
   - Strict Kaggle **`submission.parquet`** writer & validator (`pyarrow` / `pandas`) plus diagnostic **`submission_probs.csv`** writer & validator (sum = `1.0`, zero NaN/Inf).
4. **`notebooks/name_that_llm_kaggle_starter.ipynb`**
   - Self-contained offline Kaggle Code Competition starter notebook (`Internet: OFF`). Auto-detects `/kaggle/input/competitions/name-that-llm/`, fits StratifiedGroupKFold multi-view stylometry + TF-IDF ensemble (plus optional `scikit-learn` / `LightGBM` stackers), calibrates temperature & Balanced Accuracy multipliers, validates, and writes `submission.parquet`.

## Quick Start (Offline Synthetic Benchmark)

> **Honesty / Zero-Leakage Notice:** The built-in synthetic benchmark is strictly for deterministic offline unit testing and pipeline verification. It does **not** represent expected scores on the official Kaggle dataset. Always measure real performance on official `train.csv` after accepting competition rules on Kaggle.

```bash
# Run deterministic offline unit & pipeline test suite (stdlib unittest, 0 external deps)
python -m unittest discover -s tests -v

# Run synthetic CV demo and write validated sample submission.parquet & submission_probs.csv
python -m llm_fingerprint_kit.cv_pipeline --mode synthetic --output-dir ./demo_out
```

## License

Released under the [MIT License](LICENSE).
