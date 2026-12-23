# XGBoost — Complete Step-by-Step Guide (Hinglish)

A beginner-friendly, detailed Machine Learning notebook project that explains **what XGBoost is, how it works internally, and how to use it** — with runnable code, charts, experiments and a ready-to-use main code template.

**Dataset:** Breast Cancer Wisconsin (built-in in scikit-learn — no external dataset or internet required)
**Task:** Binary Classification — `malignant` (cancerous) vs `benign` (non-cancerous)
**Model:** `xgboost.XGBClassifier` (executed with `xgboost 3.5.0`)

---

## 📌 Project Overview

| Item | Detail |
|---|---|
| Dataset | Breast Cancer Wisconsin (`load_breast_cancer`) |
| Samples | 569 (malignant 212, benign 357) |
| Features | 30 numeric features |
| Train / Test split | 455 / 114 (80% / 20%, `stratify=y`, `random_state=42`) |
| Main model | `XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=3, ...)` |
| Objective | `binary:logistic` |
| Notebook | [`xgboost.ipynb`](xgboost.ipynb) — 52 cells, fully executed with outputs & charts |

---

## 📊 Results

### Main XGBoost model (300 trees, lr=0.05, max_depth=3)

| Metric | Score |
|---|---|
| Accuracy | **0.9561** |
| Precision | **0.9467** |
| Recall | **0.9861** |
| F1-Score | **0.9660** |
| ROC-AUC | **0.9934** |
| Logloss | **0.0952** |

**Confusion Matrix**

| Actual \ Predicted | Malignant | Benign |
|---|---|---|
| **Malignant** | 38 | 4 |
| **Benign** | 1 | 71 |

### Baseline comparison (Test set)

| Model | Train Acc | Test Acc | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|---|
| Decision Tree | 0.9758 | 0.9386 | 0.9452 | 0.9583 | 0.9517 | 0.9446 |
| Random Forest | 1.0000 | 0.9561 | 0.9589 | 0.9722 | 0.9655 | 0.9931 |
| Gradient Boosting (sklearn) | 1.0000 | 0.9561 | 0.9467 | 0.9861 | 0.9660 | 0.9911 |
| XGBoost (baseline) | 1.0000 | 0.9474 | 0.9459 | 0.9722 | 0.9589 | 0.9934 |

### Learning curve & Early stopping

| Item | Value |
|---|---|
| Best test logloss (300-tree run) | 0.0933 at round 161 |
| Final train logloss | 0.0082 |
| Final test logloss | 0.0952 |
| Early-stopping `best_iteration` | 160 |
| Trees actually built (early stopping) | 181 |
| Early-stopping accuracy / ROC-AUC / logloss | 0.9561 / 0.9947 / 0.0933 |

### 5-Fold Stratified Cross-Validation

Fold accuracies: `[1.0000, 0.9474, 0.9561, 0.9649, 0.9558]`
**Mean accuracy:** 0.9648 | **Std:** 0.0184

### Top 10 Features by Gain

| Feature | Gain | Weight | Cover |
|---|---|---|---|
| worst radius | 32.92 | 39 | 28.62 |
| worst perimeter | 31.39 | 50 | 29.20 |
| mean concave points | 13.74 | 42 | 19.00 |
| worst concave points | 10.33 | 80 | 20.22 |
| texture error | 4.65 | 10 | 22.94 |
| worst area | 3.26 | 60 | 10.62 |
| mean area | 2.58 | 32 | 11.03 |
| worst compactness | 2.52 | 12 | 17.40 |
| worst concavity | 2.25 | 46 | 12.35 |
| worst texture | 2.21 | 141 | 9.80 |

### Prediction on new samples (first 3 test rows)

| Actual | Predicted | P(benign) |
|---|---|---|
| malignant | malignant | 0.0005 |
| benign | benign | 0.9992 |
| malignant | malignant | 0.0037 |

---

## 🧠 XGBoost kya hai? (Short recap)

**XGBoost = eXtreme Gradient Boosting** — chhote decision trees ka ensemble jo **sequentially** banta hai. Har naya tree pichhle trees ki galtiyan (gradients) ko theek karne ke liye fit hota hai.

```
ŷ(x) = ŷ₀ + η·f₁(x) + η·f₂(x) + ... + η·f_K(x)
```

- **`f₁, f₂, ...`** = chhote decision trees
- **`η` (learning_rate)** = har tree ka step size
- **`K` (n_estimators)** = total boosting rounds
- **Regularization** built-in: `Ω(f) = γ·T + ½·λ·Σwⱼ²` → overfitting control
- **Gradient + Hessian:** naya tree `gᵢ = p − yᵢ` aur `hᵢ = p(1−p)` (binary logloss) use karke split gain maximize karta hai
- **Split gain:** `½[G_L²/(H_L+λ) + G_R²/(H_R+λ) − (G_L+G_R)²/(H_L+H_R+λ)] − γ`
- **Tabular data ka king:** CSV/Excel jaise rows-columns data par fast aur accurate

**Boosting vs Bagging:** Random Forest parallel independent trees banata hai (variance kam); XGBoost sequential trees banata hai jo errors sudharte hain (bias + variance dono kam).

---

## 🖼️ Visualizations

### Class Distribution

![Class Distribution](images/class_distribution.png)

### Feature Distributions by Class

![Feature Distributions](images/feature_distributions.png)

### Baseline Models Comparison

![Baseline Comparison](images/model_comparison.png)

### Confusion Matrix

![Confusion Matrix](images/xgb_confusion_matrix.png)

### ROC Curve

![ROC Curve](images/xgb_roc_curve.png)

### Learning Curve (Train vs Test Logloss)

![Learning Curve](images/xgb_learning_curve.png)

### Boosting Intuition (1-D Regression Demo)

![Boosting Intuition](images/xgb_boosting_intuition.png)

### Feature Importance (Top 15 by Gain)

![Feature Importance](images/xgb_feature_importance.png)

### Effect of `n_estimators`

![Effect of n_estimators](images/xgb_n_estimators.png)

### Effect of `max_depth`

![Effect of max_depth](images/xgb_max_depth.png)

### 5-Fold Cross-Validation Scores

![Cross Validation](images/xgb_cv_scores.png)

---

## 📁 Project Structure

```
XGBoost/
├── xgboost.ipynb          # Main notebook (52 cells, executed with outputs & charts)
├── README.md              # Project documentation + cell-by-cell guide
├── requirements.txt       # Python dependencies
└── images/                # Charts generated by the notebook
    ├── class_distribution.png
    ├── feature_distributions.png
    ├── model_comparison.png
    ├── xgb_confusion_matrix.png
    ├── xgb_roc_curve.png
    ├── xgb_learning_curve.png
    ├── xgb_boosting_intuition.png
    ├── xgb_feature_importance.png
    ├── xgb_n_estimators.png
    ├── xgb_max_depth.png
    └── xgb_cv_scores.png
```

---

## 🚀 How to Run

```bash
# 1. (Optional) Create and activate a virtual environment
python -m venv .venv
.venv\Scripts\activate        # Windows

# 2. Install dependencies
pip install -r requirements.txt

# 3. Open the notebook (from the XGBoost folder)
jupyter notebook xgboost.ipynb
```

Run all cells from top to bottom. Notebook `XGBoost/` folder ke andar se chalayein taaki `images/` charts wahi save hon. Koi external dataset ya internet connection required nahi hai.

---

## 🛠️ Requirements

- Python 3.10+
- xgboost >= 3.0 (tested with 3.5.0)
- scikit-learn
- pandas
- numpy
- matplotlib
- jupyter

See [`requirements.txt`](requirements.txt) for details.

---

## 🧭 Complete Cell-by-Cell Guide (Input → Expected Output → How it works)

Neeche notebook ki **har cell** (top se bottom, 1-based numbering) ka simple Hinglish explanation hai:
kya input jata hai, kaise kaam karta hai, aur expected output kya aana chahiye.

> **Note:** `In [n]` = code cell ka execution number. Notebook file ke andar cell indices `0–51` hote hain
> (yahan `#` 1-based hai, yaani `#1` = index `0`). Cells ko top-to-bottom chalayein kyunki aage wali cells
> pehle wali cells ke variables use karti hain.

**Flow ek nazar mein:**
`Breast Cancer data → EDA → 80/20 split → Baselines → XGBoost (main code) → Metrics + CM + ROC → Learning curve → Early stopping → 1-D demo → Feature importance → Parameter experiments → CV → New prediction → Save/Load`

| # | Cell (Type / `In`) | Kaise kaam karta hai | Input | Expected Output |
|---|---|---|---|---|
| 1 | Title + Roadmap — Markdown | Notebook ka intro aur section-wise roadmap (XGBoost basics, math, main code, experiments, templates). | — | Rendered heading + roadmap table |
| 2 | Section 1: XGBoost kya hai? — Markdown | XGBoost = eXtreme Gradient Boosting; sequential trees, errors ko sudharna, regularization, missing values handling, objectives, kya hai aur kya nahi hai. | — | Rendered explanation + tables |
| 3 | Section 2: Boosting vs Bagging — Markdown | Random Forest (parallel bagging) vs XGBoost (sequential boosting) ka comparison + exam wali analogy. | — | Rendered comparison table + analogy |
| 4 | Section 3: Math — Markdown | Objective function (`loss + regularization`), `Ω(f) = γT + ½λΣw²`, additive training, gradient/hessian (`g = p-y`, `h = p(1-p)`), split gain formula, best leaf weight. | — | Rendered formulas + explanation |
| 5 | Section 4 Heading — Markdown | "Setup — libraries import" heading. | — | Rendered heading |
| 6 | Imports — Code `In [1]` | `numpy`, `pandas`, `matplotlib`, sklearn utilities/metrics aur `xgboost` import karta hai; versions print karta hai. | — | `pandas : 2.2.2`, `numpy : 1.26.4`, `xgboost: 3.5.0` |
| 7 | Helper `save_show` — Code `In [2]` | `images/` folder banata hai aur `save_show(fig, filename)` define karta hai: figure ko PNG save karta hai, notebook mein show karta hai, phir close kar deta hai (RAM-friendly). | — | Koi print nahi; `images/` folder create hota hai |
| 8 | Section 5: Dataset intro — Markdown | Breast Cancer Wisconsin dataset: 569 samples, 30 features, 0 = malignant (212), 1 = benign (357), binary classification. | — | Rendered heading + bullets |
| 9 | Load Dataset — Code `In [3]` | `load_breast_cancer()` se DataFrame `df` banata hai (`30 features + target + target_name`), shape aur class counts print karta hai, selected columns ka head dikhata hai. | Built-in sklearn dataset | `Dataset shape (rows, columns): (569, 32)`; `benign 357`, `malignant 212`; first 5 rows table |
| 10 | Class Distribution Chart — Code `In [4]` | `target_name` ki counts nikalta hai aur bar chart banata hai (bar ke upar count + percentage). | `df['target_name']` | Bar chart saved `images/class_distribution.png` — benign 357 (62.7%), malignant 212 (37.3%) |
| 11 | Section 6: Quick EDA — Markdown | EDA heading + kya check karenge. | — | Rendered heading |
| 12 | EDA Checks + Histograms — Code `In [5]` | Missing values aur duplicate rows check karta hai; `mean radius` aur `mean concave points` ka class-wise histogram banata hai. | `df` | `Missing values: 0`, `Duplicate rows: 0` + chart `images/feature_distributions.png` |
| 13 | Section 7: Train/Test Split — Markdown | 80/20 split, `random_state=42` aur `stratify=y` ka matlab samjhata hai. | — | Rendered heading + bullets |
| 14 | Split Data — Code `In [6]` | `X` (30 features) aur `y` (target) banata hai; `train_test_split` se stratified 80/20 split; `df` delete karta hai; shapes aur class counts print karta hai. | 569 samples, 30 features | `X_train (455, 30)`, `X_test (114, 30)`; y_train: benign 285, malignant 170; y_test: benign 72, malignant 42 |
| 15 | Section 8: Baselines intro — Markdown | Baseline models kyun zaroori hain (Decision Tree, Random Forest, Gradient Boosting, XGBoost baseline). | — | Rendered heading + list |
| 16 | Train Baselines — Code `In [7]` | 4 models train karta hai aur train/test accuracy, precision, recall, F1, ROC-AUC nikal kar `baseline_df` table banata hai. | `X_train`, `y_train`, `X_test`, `y_test` | Table: Decision Tree test acc 0.9386, RF 0.9561, sklearn GB 0.9561, XGBoost baseline 0.9474 (full table upar README mein) |
| 17 | Baseline Comparison Chart — Code `In [8]` | Test Acc, F1, ROC-AUC ke grouped bars banata hai (bar ke upar values). | `baseline_df` | Grouped bar chart saved `images/model_comparison.png` |
| 18 | Section 9: Main Code intro — Markdown | XGBoost main code ka flow (`XGBClassifier` → `fit` → `predict` / `predict_proba`) + `n_jobs=1` reproducibility note. | — | Rendered heading + steps |
| 19 | Main XGBoost Train + Predict — Code `In [9]` | `XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=3, subsample=0.9, colsample_bytree=0.9, reg_lambda=1.0, objective='binary:logistic', ...)` banata hai; `eval_set` ke saath fit karta hai; `predict` se classes aur `predict_proba[:, 1]` se benign probability nikalta hai. | `X_train`, `y_train`, `X_test` | `Total boosted trees: 300`; first 5 classes `[0 1 0 0 0]`; first 5 P(benign) `[0.0005 0.9992 0.0037 0.3814 0.0006]` |
| 20 | Predictions Table — Code `In [10]` | Test set ke pehle 10 samples ka Actual, Predicted, P(benign) aur `Correct` table banata hai. | `y_test`, `y_pred`, `y_proba` | 10-row table — 9 correct, 1 wrong (row 3 actual benign, predicted malignant, P=0.3814) |
| 21 | Section 10: Evaluation Metrics — Markdown | Accuracy, Precision, Recall, F1, ROC-AUC, Logloss ka simple matlab. | — | Rendered heading + table |
| 22 | Compute Metrics — Code `In [11]` | `accuracy_score`, `precision_score`, `recall_score`, `f1_score`, `roc_auc_score`, `log_loss` aur `classification_report` print karta hai. | `y_test`, `y_pred`, `y_proba` | Accuracy 0.9561, Precision 0.9467, Recall 0.9861, F1 0.9660, ROC-AUC 0.9934, Logloss 0.0952 + classification report |
| 23 | CM & ROC intro — Markdown | Confusion matrix aur ROC curve kya dikhate hain. | — | Rendered text |
| 24 | Confusion Matrix — Code `In [12]` | `confusion_matrix(y_test, y_pred, labels=[0, 1])` nikalta hai; labelled table print karta hai aur Blues heatmap (counts ke saath) banata hai. | `y_test`, `y_pred` | Actual malignant → 38 malignant, 4 benign; Actual benign → 1 malignant, 71 benign + chart `images/xgb_confusion_matrix.png` |
| 25 | ROC Curve — Code `In [13]` | `roc_curve(y_test, y_proba)` se FPR/TPR nikalta hai aur AUC ke saath ROC curve plot karta hai. | `y_test`, `y_proba`, `roc_auc` | ROC curve chart saved `images/xgb_roc_curve.png` (AUC = 0.9934) |
| 26 | Section 11: Learning Curve intro — Markdown | `eval_set` se train/test logloss track karna, underfitting/overfitting/sweet spot ka matlab. | — | Rendered heading + bullets |
| 27 | Logloss Learning Curve — Code `In [14]` | `model.evals_result()` se train/test logloss nikalkar 300 rounds ka curve plot karta hai, best test round annotate karta hai, aur final values print karta hai. | `model` (trained with eval_set) | Chart `images/xgb_learning_curve.png`; best test logloss 0.0933 at round 161; final train 0.0082; final test 0.0952 |
| 28 | Section 12: Early Stopping — Markdown | Early stopping ka concept, `n_estimators=1000`, `early_stopping_rounds=20`, `best_iteration`; validation set aur xgboost 3.x API ka note. | — | Rendered heading + notes |
| 29 | Early Stopping Model — Code `In [15]` | `XGBClassifier(n_estimators=1000, ..., early_stopping_rounds=20)` train karta hai (test set as eval_set) aur best iteration, built trees, accuracy, ROC-AUC, logloss print karta hai. | `X_train`, `y_train`, `X_test`, `y_test` | `Best iteration: 160`, `Trees actually built: 181`, Accuracy 0.9561, ROC-AUC 0.9947, Logloss 0.0933 |
| 30 | Section 13: 1-D Boosting Demo — Markdown | 1 tree vs 3 vs 20 vs 200 trees se underfitting → good fit → overfitting ka intuition. | — | Rendered heading + bullets |
| 31 | Boosting Intuition Chart — Code `In [16]` | Synthetic noisy sine data (`y = sin(x) + noise`) par `XGBRegressor` ko 1, 3, 20, 200 trees ke saath fit karta hai aur 2×2 grid mein true curve vs predictions plot karta hai (title mein train MSE). | Synthetic 120 points, `X_1d`, `y_1d` | 4-panel chart saved `images/xgb_boosting_intuition.png`; 1 tree underfit, 200 trees closely fit (MSE sabse kam) |
| 32 | Section 14: Feature Importance — Markdown | gain, weight, cover ka matlab aur kaunsa useful hai. | — | Rendered heading + table |
| 33 | Importance Table — Code `In [17]` | Booster se gain/weight/cover scores nikalta hai, feature names map karta hai, gain se sort karke top 10 table dikhata hai. | Trained `model` (booster) | Top 10 table: worst radius gain 32.92, worst perimeter 31.39, mean concave points 13.74, ... |
| 34 | Importance Chart — Code `In [18]` | Top 15 features by gain ka horizontal bar chart banata hai. | `importance` DataFrame | Chart saved `images/xgb_feature_importance.png` |
| 35 | Section 15: Hyperparameters — Markdown | Har parameter (`n_estimators`, `learning_rate`, `max_depth`, `min_child_weight`, `subsample`, `colsample_bytree`, `gamma`, `reg_alpha`, `reg_lambda`, `objective`, `eval_metric`, `tree_method`, `n_jobs`, `random_state`, `scale_pos_weight`) ka kaam aur badhane ka asar. | — | Rendered heading + table |
| 36 | Experiment 1 intro — Markdown | `n_estimators` badalne ka asar: underfit → sweet spot → flat validation. | — | Rendered heading + bullets |
| 37 | `n_estimators` Loop — Code `In [19]` | 7 models train karta hai: n = 10, 25, 50, 100, 200, 300, 500 (lr=0.05, depth=3) aur Train/Test Acc, Test Logloss, ROC-AUC table banata hai. | `X_train`, `y_train`, `X_test`, `y_test` | 7-row table: 10 → logloss 0.3950; 25 → 0.2395; 50 → 0.1419; 100 → 0.0988; 200 → 0.0947; 300 → 0.0952; 500 → 0.0930 |
| 38 | `n_estimators` Chart — Code `In [20]` | Test logloss vs n_estimators line chart banata hai. | `n_est_df` | Chart saved `images/xgb_n_estimators.png` |
| 39 | Experiment 2 intro — Markdown | `max_depth` ka asar (lr=0.5, n_estimators=200): depth 1 underfit, depth 3 best balance, zyada depth par test logloss badhti hai. | — | Rendered heading + bullets |
| 40 | `max_depth` Loop — Code `In [21]` | Depth = 1, 2, 3, 4, 5, 6, 8, 10 ke liye models train karke Train/Test Acc aur Train/Test Logloss table banata hai. | `X_train`, `y_train`, `X_test`, `y_test` | 8-row table: depth 1 → test logloss 0.1215; depth 3 → 0.0928 (best); depth 4 → 0.1034; depth 5+ → 0.1185 |
| 41 | `max_depth` Chart — Code `In [22]` | Train logloss vs Test logloss ko max_depth ke against plot karta hai. | `depth_df` | Chart saved `images/xgb_max_depth.png` |
| 42 | Experiment 3 intro — Markdown | `learning_rate` ka asar (n_estimators=100, depth=3): 0.01 underfit, 0.05–0.1 balanced, 0.5+ unstable. | — | Rendered heading + bullets |
| 43 | `learning_rate` Loop — Code `In [23]` | lr = 0.01, 0.05, 0.1, 0.3, 0.5, 0.8 ke liye train/test logloss, test accuracy, ROC-AUC table banata hai. | `X_train`, `y_train`, `X_test`, `y_test` | 6-row table: lr 0.01 → test logloss 0.2860 (underfit); 0.05 → 0.1140; 0.1 → 0.1060; 0.3 → 0.1167; 0.5 → 0.0938; 0.8 → 0.1177 |
| 44 | Section 16: Cross-Validation — Markdown | Single split ki jagah 5-fold stratified CV kyun better estimate deta hai. | — | Rendered heading + text |
| 45 | 5-Fold CV — Code `In [24]` | `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` + `cross_val_score` se 5 fold accuracies nikalta hai; mean/std print karta hai aur fold bar chart banata hai. | Poora `X`, `y` | Folds `[1.0, 0.9474, 0.9561, 0.9649, 0.9558]`; Mean 0.9648; Std 0.0184; chart `images/xgb_cv_scores.png` |
| 46 | Section 17: New Data Prediction — Markdown | Naye sample par prediction ka tarika aur feature order ka note. | — | Rendered heading + note |
| 47 | Predict New Patients — Code `In [25]` | `X_test.iloc[:3]` ko naya data maan kar `predict` aur `predict_proba` chalata hai aur Actual/Predicted/P(benign) table banata hai. | `X_test` ke pehle 3 rows | Table: malignant→malignant (0.0005), benign→benign (0.9992), malignant→malignant (0.0037) |
| 48 | Section 18: Save & Load — Markdown | Model ko JSON file mein save/load karna. | — | Rendered heading + text |
| 49 | Save/Load Check — Code `In [26]` | Temporary folder mein `model.save_model('xgb_model.json')` karta hai, naye `XGBClassifier()` mein load karta hai, aur predictions compare karta hai. | Trained `model`, `X_test` | `Saved & loaded model predictions match: True` |
| 50 | Section 19: Ready-to-use Main Code — Markdown | Copy-paste templates: binary classification, multiclass classification aur regression. | — | Rendered code blocks |
| 51 | Section 20: Common Mistakes & Tips — Markdown | Leakage, validation set, xgboost version API, categorical/missing values, imbalanced data, tuning, GPU, metrics. | — | Rendered heading + list |
| 52 | Section 21: Summary — Markdown | Pooray notebook ke key takeaways ka revision. | — | Rendered bullet list |

---

## 💡 Quick Main Code (Binary Classification)

```python
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = xgb.XGBClassifier(
    n_estimators=1000,
    learning_rate=0.05,
    max_depth=3,
    subsample=0.9,
    colsample_bytree=0.9,
    reg_lambda=1.0,
    objective='binary:logistic',
    eval_metric='logloss',
    tree_method='hist',
    early_stopping_rounds=20,
    random_state=42,
)
model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)

pred = model.predict(X_test)
proba = model.predict_proba(X_test)[:, 1]
print('Accuracy:', accuracy_score(y_test, pred))
print('ROC-AUC :', roc_auc_score(y_test, proba))
print(classification_report(y_test, pred))
```

> Notebook mein detailed comments ke saath yehi main code step-by-step explain kiya gaya hai (Section 9).
