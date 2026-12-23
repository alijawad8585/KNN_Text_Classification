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
   - Sparse & dense TF-IDF matrix
   - Manual TF-IDF calculation for verification:
     `TF-IDF = TF × IDF`, where `IDF = log((1 + N) / (1 + df)) + 1`, followed by L2 normalization
   - Bar chart of a single text's TF-IDF vector
   - `transform()` on new text using the existing vocabulary
5. **Train KNN** — `KNeighborsClassifier(n_neighbors=5)` and prediction table.
6. **Evaluation** — accuracy, precision, recall, F1, classification report, confusion matrix.
7. **Charts** — confusion matrix heatmap, metrics bar chart.
8. **Effect of K** — accuracy plot for `k = 1 … 15`.
9. **New text predictions** — classify unseen headlines.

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
