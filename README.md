# KNN Text Classification — TF-IDF + K-Nearest Neighbors

A beginner-friendly end-to-end Machine Learning project that classifies news headlines as **Sports** or **Technology** using **TF-IDF** text vectorization and a **K-Nearest Neighbors (KNN)** classifier.

The notebook explains every step in detail — including how raw text is converted into a TF-IDF vector — and visualizes the results.

---

## 📌 Project Overview

| Item | Detail |
|---|---|
| Task | Binary text classification |
| Classes | `Sports`, `Technology` |
| Dataset | 60 built-in news headlines (30 Sports + 30 Technology) |
| Vectorizer | `TfidfVectorizer(stop_words='english')` |
| Features | 303 TF-IDF features |
| Model | `KNeighborsClassifier(n_neighbors=5)` |
| Train / Test split | 48 / 12 (80% / 20%, `random_state=42`, stratified) |

---

## 📊 Results

| Metric | Score |
|---|---|
| Accuracy | **0.8333** |
| Precision (weighted) | **0.8333** |
| Recall (weighted) | **0.8333** |
| F1-Score (weighted) | **0.8333** |

**Confusion Matrix**

| Actual \ Predicted | Sports | Technology |
|---|---|---|
| **Sports** | 5 | 1 |
| **Technology** | 1 | 5 |

10 out of 12 test headlines were classified correctly.

### Accuracy vs K (number of neighbors)

| k | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Accuracy | 1.00 | 0.92 | 1.00 | 0.83 | 0.83 | 0.75 | 0.67 | 0.75 | 0.75 | 0.75 | 0.75 | 0.83 | 0.75 | 0.67 | 0.58 |

### Predictions on new unseen text

| New Text | Predicted Category |
|---|---|
| "The striker scored two goals to win the football match" | Sports |
| "A new machine learning algorithm improves image recognition" | Technology |
| "The team celebrated their victory in the championship final" | Sports |

---

## 🖼️ Visualizations

### Class Distribution

![Class Distribution](images/class_distribution.png)

### TF-IDF Vector of a Sample Text

![TF-IDF Vector](images/tfidf_vector_text1.png)

### Confusion Matrix

![Confusion Matrix](images/confusion_matrix.png)

### Performance Metrics

![Model Metrics](images/model_metrics.png)

### Accuracy vs Number of Neighbors (k)

![Accuracy vs k](images/accuracy_vs_k.png)

---

## 📁 Project Structure

```
KNN_Text_Classification/
├── knn.ipynb                         # Main notebook (executed with outputs & charts)
├── README.md                         # Project documentation
├── requirements.txt                  # Python dependencies
├── .gitignore                        # Files ignored by git
└── images/                           # Charts exported from the notebook
    ├── class_distribution.png
    ├── tfidf_vector_text1.png
    ├── confusion_matrix.png
    ├── model_metrics.png
    └── accuracy_vs_k.png
```

---

## 🧠 What's inside `knn.ipynb`

1. **Imports** — pandas, numpy, scikit-learn.
2. **Dataset creation** — 60 labeled headlines + class distribution chart.
3. **Train/Test split & TF-IDF** — TF-IDF features built from `X_train`.
4. **TF-IDF Step-by-Step** — how raw text becomes a vector:
   - Raw input texts
   - Preprocessing: lowercase → tokenize → remove stop words
   - Vocabulary building & IDF values
   - Sparse TF-IDF matrix & its non-zero entries (no dense conversion)
   - Manual TF-IDF calculation for verification:
     `TF-IDF = TF × IDF`, where `IDF = log((1 + N) / (1 + df)) + 1`, followed by L2 normalization
   - Bar chart of a single text's TF-IDF vector
   - `transform()` on new text using the existing vocabulary
5. **Train KNN** — `KNeighborsClassifier(n_neighbors=5)` and prediction table.
6. **Evaluation** — accuracy, precision, recall, F1, classification report, confusion matrix.
7. **Charts** — confusion matrix heatmap, metrics bar chart.
8. **Effect of K** — accuracy plot for `k = 1 … 15`.
9. **New text predictions** — classify unseen headlines.

### Memory-friendly practices used

- TF-IDF matrices stay **sparse** — `.toarray()` is never called; rows/entries are read directly from the sparse matrix.
- Temporary objects hold **only what is needed**: raw text lists are freed after building the DataFrame, and fit-only demo objects are deleted after use.
- Every Matplotlib figure is **closed** right after it is shown.
- The k-sweep **reuses one** `KNeighborsClassifier` instead of creating a new model per k.

---

## 🧭 Complete Cell-by-Cell Guide (Input → Expected Output → How it works)

Neeche notebook ki **har cell** (top se bottom, 1-based numbering) ka simple Hinglish explanation hai:
kya input jata hai, kaise kaam karta hai, aur expected output kya aana chahiye.

> **Note:** `In [n]` = code cell ka execution number. Notebook file ke andar cell indices `0–29` hote hain
> (yahan `#` 1-based hai, yaani `#1` = index `0`). Cells ko top-to-bottom chalayein kyunki aage wali cells
> pehle wali cells ke variables use karti hain.

**Flow ek nazar mein:**
`Raw text → Train/Test split → TF-IDF (sparse matrix) → KNN (k=5) → Metrics + Confusion Matrix → Charts → K-sweep → New text prediction`

| # | Cell (Type / `In`) | Kaise kaam karta hai | Input | Expected Output |
|---|---|---|---|---|
| 1 | Project Title — Markdown | Notebook ka intro: TF-IDF, KNN, evaluation metrics, charts aur dataset (60 headlines: 30 Sports + 30 Technology) batata hai. | — | Rendered heading + bullet list |
| 2 | Libraries Import — Code `In [1]` | Zaroori libraries load karta hai: `pandas`, `numpy`, `train_test_split`, `TfidfVectorizer`, `KNeighborsClassifier` aur metrics (`accuracy_score`, `precision_score`, `recall_score`, `f1_score`, `confusion_matrix`, `classification_report`). | — | Koi print nahi; cell bina error complete hota hai |
| 3 | Matplotlib Setup — Code `In [2]` | `matplotlib.pyplot` import karta hai, `%matplotlib inline` se charts notebook ke andar dikhte hain, aur DataFrame column width 80 set karta hai. | — | `Libraries imported successfully!` |
| 4 | Section 1 Heading — Markdown | "1. Create the Dataset" section ka intro. | — | Rendered heading + text |
| 5 | Dataset Creation — Code `In [3]` | 30 Sports + 30 Technology headlines ki lists banata hai, unse `data` DataFrame (`text`, `label` columns) banata hai, temporary lists `del` karta hai, shape print karta hai aur pehli 10 rows dikhata hai. | Hardcoded 60 headlines (30 + 30) | `Dataset shape: (60, 2)` + 10 rows ki table (`text`, `label`) |
| 6 | Class Distribution — Code `In [4]` | `data['label'].value_counts()` se har class ki count nikalta hai, print karta hai aur bar chart banata hai (har bar ke upar count likha hota hai); chart show ke baad close. | `data['label']` (60 labels) | `Sports 30`, `Technology 30` + bar chart (`images/class_distribution.png`) |
| 7 | Section 2 Heading — Markdown | "2. Train/Test Split and TF-IDF Vectorization" ka intro. | — | Rendered heading + text |
| 8 | Split + TF-IDF — Code `In [5]` | `X = text`, `y = label`; `train_test_split(test_size=0.2, random_state=42, stratify=y)` se 80/20 split; temporary `data`, `X`, `y` free. `TfidfVectorizer(stop_words='english')` sirf `X_train` par `fit_transform` hota hai aur `X_test` par sirf `transform` (vocabulary train se hi banti hai). | 60 texts + 60 labels | `Training samples: 48`, `Testing samples : 12`, shapes `(48, 303)` aur `(12, 303)` (303 = vocabulary words) |
| 9 | Section 3 Heading — Markdown | "TF-IDF Step-by-Step" ka intro + TF-IDF formula table (TF, IDF, normalization). | — | Rendered heading + table |
| 10 | TF-IDF Preprocessing Demo — Code `In [6]` | 3 chhote `sample_docs` leta hai; har text ko lowercase karta hai, `re.findall(r'[a-z]+', ...)` se tokens banata hai, `ENGLISH_STOP_WORDS` wale common words remove karta hai, aur clean tokens ko wapas join karke `clean_docs` banata hai. | 3 hardcoded sample sentences | Har text ke liye `lowercase`, `tokens`, `removed`, `clean` print + clean texts (Text 1 → `striker scored goals football match`) |
| 11 | Vocabulary + IDF + Sparse Matrix — Code `In [7]` | `demo_vectorizer` ko 3 `sample_docs` par fit karta hai; 15 unique words ki vocabulary, har word ka IDF (`idf_table`) aur sparse TF-IDF matrix (sirf non-zero entries) dikhata hai. Har word 3 mein se 1 document mein hai, isliye IDF sabka `1.6931`. | 3 `sample_docs` | Vocabulary list (15 words), IDF table (sab `1.6931`), sparse matrix shape `(3, 15)` with values `0.4472` / `0.4082` / `0.5` |
| 12 | Non-zero Entries Table — Code `In [8]` | `demo_matrix.tocoo()` se sparse matrix ke sirf non-zero entries nikalta hai aur `Text`, `Word`, `TF-IDF` ki table banata hai — dense matrix banaye bina. | `demo_matrix` (3 × 15 sparse) | 15-row table: Text 1 ke 5 words `0.447`, Text 2 ke 6 words `0.408`, Text 3 ke 4 words `0.500` |
| 13 | Manual TF-IDF Verification — Code `In [9]` | Text 1 ke word `football` ke liye manually: TF = 1/5 = 0.2, IDF = `log((1+3)/(1+1)) + 1` = 1.6931, TF×IDF = 0.3386; phir poore vector ka L2 norm (0.7572) se divide karke final value 0.4472 nikalta hai aur sklearn matrix se match karta hai. | `football`, `doc_index=0`, `sample_docs`, `tokens_list`, `feature_names`, `demo_vectorizer`, `demo_matrix` | Calculation print lines; `Final normalized TF-IDF value : 0.4472` aur `Value in sklearn matrix : 0.4472` (dono match) |
| 14 | Text 1 TF-IDF Chart — Code `In [10]` | `demo_matrix.getrow(0)` se sirf Text 1 ki non-zero values nikalta hai, `pd.Series` mein daal kar ascending sort karta hai aur horizontal bar chart banata hai. | `demo_matrix` ki row 0 (Text 1) + `feature_names` | Horizontal bar chart: `match`, `scored`, `goals`, `football`, `striker` — sab ~0.45 weight (`images/tfidf_vector_text1.png`) |
| 15 | `transform()` on New Text — Code `In [11]` | Naya sentence `The football team scored a goal in the final` leta hai aur usi `demo_vectorizer` se `transform()` karta hai (vocabulary wahi 15 words rehti hai, dobara fit nahi hota); phir non-zero values print karta hai. Aakhir mein demo objects `del` kar deta hai. | 1 naya sentence | `Vector shape : (1, 15)` + non-zero values: `final`, `football`, `scored`, `team` → har ek `0.5000` |
| 16 | Demo Note — Markdown | Batata hai ki `demo_vectorizer` sirf samjhane ke liye 3 texts par fit hua tha; asli `vectorizer` (Step 2) `X_train` par fit hota hai. | — | Rendered note |
| 17 | Section 4 Heading — Markdown | "4. Train the KNN Model" heading (k = 5). | — | Rendered heading + text |
| 18 | Train KNN + Predictions — Code `In [12]` | `KNeighborsClassifier(n_neighbors=5)` banata hai, `X_train_tfidf` + `y_train` par fit karta hai, `X_test_tfidf` par predict karta hai, aur `Text`, `Actual`, `Predicted`, `Correct` wali 12-row table banata hai. | `X_train_tfidf`, `y_train`, `X_test_tfidf`, `y_test` | 12-row table: 10 rows `Correct = True`, 2 rows `False` (Chipmaker → Sports, League standings → Technology) |
| 19 | Section 5 Heading — Markdown | "5. Model Evaluation Metrics" heading. | — | Rendered heading |
| 20 | Metrics + Report — Code `In [13]` | `y_test` aur `y_pred` compare karke accuracy, weighted precision, recall, F1 nikalta hai (`zero_division=0`) aur `classification_report` print karta hai. | `y_test`, `y_pred` | `Accuracy : 0.8333`, `Precision: 0.8333`, `Recall : 0.8333`, `F1 Score : 0.8333` + report (dono class ka precision/recall/f1 0.83, support 6) |
| 21 | Confusion Matrix Print — Code `In [14]` | `labels=['Sports', 'Technology']` ke saath `confusion_matrix(y_test, y_pred)` nikalta hai aur pandas DataFrame mein labelled table ki tarah print karta hai. | `y_test`, `y_pred` | Actual Sports → 5 predicted Sports, 1 predicted Technology; Actual Technology → 1 predicted Sports, 5 predicted Technology |
| 22 | Section 6 Heading — Markdown | "6. Visualize the Confusion Matrix" heading. | — | Rendered heading |
| 23 | Confusion Matrix Heatmap — Code `In [15]` | `ax.imshow(cm, cmap='Blues')` se heatmap banata hai, colorbar lagata hai, x/y labels set karta hai aur har cell mein count likhta hai. | `cm`, `labels` | 2×2 blue heatmap with counts (`images/confusion_matrix.png`) |
| 24 | Section 7 Heading — Markdown | "7. Visualize the Evaluation Metrics" heading. | — | Rendered heading |
| 25 | Metrics Bar Chart — Code `In [16]` | `[accuracy, precision, recall, f1]` ki values ko bar chart par dikhata hai (alag colors, bar ke upar value). | `accuracy`, `precision`, `recall`, `f1` | 4 bars wala chart — sab `0.83` (`images/model_metrics.png`) |
| 26 | Section 8 Heading — Markdown | "8. Effect of K on Accuracy" heading. | — | Rendered heading + text |
| 27 | K-Sweep (k = 1…15) — Code `In [17]` | Ek hi `KNeighborsClassifier` leke loop mein `set_params(n_neighbors=k)` karta hai, fit karta hai, test par predict karta hai aur accuracy collect karta hai; phir accuracy vs k ka line plot aur table banata hai. | `X_train_tfidf`, `y_train`, `X_test_tfidf`, `y_test`; k = 1…15 | Line chart (`images/accuracy_vs_k.png`) + table: k=1 → 1.0000, 2 → 0.9167, 3 → 1.0000, 4 → 0.8333, 5 → 0.8333, 6 → 0.7500, 7 → 0.6667, 8 → 0.7500, 9 → 0.7500, 10 → 0.7500, 11 → 0.7500, 12 → 0.8333, 13 → 0.7500, 14 → 0.6667, 15 → 0.5833 |
| 28 | Section 9 Heading — Markdown | "9. Predict on New Unseen Text" heading. | — | Rendered heading |
| 29 | New Text Predictions — Code `In [18]` | 3 naye sentences ko pehle wale trained `vectorizer` se `transform` karta hai aur trained `knn` se predict karta hai. | 3 unseen headlines | Table: `The striker scored...` → Sports, `A new machine learning...` → Technology, `The team celebrated...` → Sports |
| 30 | Summary — Markdown | Key takeaways + memory-friendly practices ka summary. | — | Rendered bullet list |

---

## 🚀 How to Run

```bash
# 1. (Optional) Create and activate a virtual environment
python -m venv .venv
.venv\Scripts\activate        # Windows

# 2. Install dependencies
pip install -r requirements.txt

# 3. Open the notebook
jupyter notebook knn.ipynb
```

Run all cells from top to bottom. No external dataset or internet connection is required.

---

## 🛠️ Requirements

- Python 3.10+
- pandas
- numpy
- scikit-learn
- matplotlib
- jupyter

See [`requirements.txt`](requirements.txt) for details.
