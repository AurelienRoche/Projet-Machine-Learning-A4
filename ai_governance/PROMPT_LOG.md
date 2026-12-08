# Prompt log

**AI use.** The code in `src/` and `notebooks/` was drafted with an LLM (Claude) from the prompts below, then reviewed, run and corrected by the module owner. Flaws caught in the AI outputs are listed in `AI_AUDIT.md`.

The prompts below build the project end to end, in order. Each one states the data schema, the leakage boundaries, the statistical assumptions to check and the expected output, instead of a bare request such as "build a model for this CSV".

## 1. Jérémie – Week 2 – Plan before implementation

> Before writing any code, review the repo and the LAB 5 brief and list what the Week 2 deliverable still lacks. Constraints: no code until we agree on a plan; the test set must not influence any preprocessing choice; B1 must stay as defined in the specification. Output: a table "missing item / why it matters" and numbered steps.

**Outcome:** plan reviewed and validated before coding: shared `src/` module, B1 kept minimal, extra cleaning steps tested as cross-validation variants instead of being applied by default.

## 2. Armand – Week 2 – Missing values and redundancy analysis

> SECOM: 1,567 samples × 590 anonymized numeric sensors, target Fail = 1 (6.6%). Using the **training set only** (`get_split`), answer: (1) do failing samples have more missing values than passing ones? Use a Mann-Whitney test, since the missing rates are not normally distributed. (2) Is the missingness of each sensor linked to failure? Use a Fisher exact test per sensor (small counts), with a Benjamini-Hochberg correction for the ~500 tests. (3) How many groups of near-duplicate sensors (|r| ≥ 0.98, at least 100 common rows)? Do not drop or impute anything here. Output: counts, a top-10 table (feature, missing %, fail rate if missing / present, p, q), and the cleaning steps worth testing.

**Outcome:** `02_data_preparation.ipynb`. Missingness is not predictive after correction; half of the sensors are redundant.

## 3. Jérémie – Week 2 – Leak-free preprocessing module

> Implement `src/secom.py` with `load_secom()`, `get_split()` and `make_preprocessor()`. Constraints: split before any preprocessing (stratified 80/20, seed 42); every fitted step is an sklearn transformer inside a Pipeline (median imputation, constant-feature removal, scaling, optional high-missing and correlation filters); Fail = 1; only the model may see y. Return the code and a check of the output shape for each variant.

**Outcome:** module used by every notebook. Review found a flaw in the correlation filter (AI_AUDIT #3).

## 4. Aurélien – Weeks 2–3 – Baselines and evaluation protocol

> Write `src/evaluation.py` and evaluate B0 (`DummyClassifier(strategy='prior')`) and B1 (balanced logistic regression on the preprocessed data). Constraints: RepeatedStratifiedKFold(5 folds × 3, seed 42) shared by every model; main metric average precision of the Fail class, plus recall, precision (zero_division=0), F1, balanced accuracy; accuracy is not used (93.4% by always predicting Pass); the test set is not touched. Models are compared on the same folds with the Nadeau-Bengio corrected t-test, because CV folds overlap. Output: one row per model, mean ± std.

**Outcome:** `03_baselines.ipynb` and the shared protocol. B1 AP ≈ 0.16 against 0.066 for B0.

## 5. Jérémie – Week 3 – Improved baseline and feature selection

> Starting from B1 **exactly as defined in notebook 03** (do not change its solver or settings), test regularization (C, L1 or L2) and the three selection families: ANOVA filter (SelectKBest), wrapper (RFE, 10% removed per step) and embedded (L1). Constraints: the selector is a Pipeline step refitted on each training fold; same CV and metrics as `src/evaluation.py`; report the number of sensors kept; compare with B1 by the corrected t-test; check the stability of the sensors selected by the **retained** model across the 15 folds. Output: comparison table and the choice of B1+.

**Outcome:** `04_feature_selection.ipynb`. B1+ = L1 logistic regression with 6 sensors, same AP as B1, half the variance. The constraints in bold were added after AI_AUDIT #5 and #6.

## 6. Armand – Week 3 – Models, imbalance and decision threshold

> Compare three families, each default then tuned by GridSearchCV on the shared CV: random forest, HistGradientBoosting (native missing values: no imputation) and RBF SVM. Imbalance: class weights only; justify not using SMOTE (590 features, 83 failures). Then a soft-voting ensemble of the best models. Choose the model on **AP only**: recall and F1 at the default 0.5 threshold are not comparable between models. Finally choose the decision threshold on **out-of-fold** training predictions as the highest threshold reaching 60% recall, and report precision and false alarms at that threshold. The test set is not used.

**Outcome:** `05_models.ipynb`. Tuned random forest chosen (best AP, not significantly above B1+). The "AP only" constraint was added after AI_AUDIT #7.

## 7. Aurélien – Week 4 – Final evaluation

> Refit B0, B1, B1+ and the final model once on the full training set, with the thresholds chosen on the training set, and evaluate them **once** on the test set (314 samples, 21 failures). Report AP, recall, precision, F1, balanced error rate and the confusion matrix, each with a 95% bootstrap confidence interval (2,000 resamples of the test set). Error analysis: score distribution of missed failures. Sensor importance by permutation **on the validation folds of a CV inside the training set**, never on the test set. Do not change any model or threshold after seeing the test results.

**Outcome:** `06_final_evaluation.ipynb`. Random forest: 15/21 failures caught on the test set, with wide confidence intervals. The bold constraint replaced "on the training set" after AI_AUDIT #8.
