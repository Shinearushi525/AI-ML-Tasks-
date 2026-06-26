<div align="center">

# 🧠 Machine Learning Mini Projects

### Two beginner-to-intermediate ML projects built with Python & scikit-learn

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)

</div>

---

## 📑 Table of Contents

- [Overview](#-overview)
- [Project 1 — Student Performance Predictor](#-project-1--student-performance-predictor)
- [Project 2 — Flower Classifier](#-project-2--flower-classifier)
- [Tech Stack](#-tech-stack)
- [Project Structure](#-project-structure)
- [Getting Started](#-getting-started)
- [Results at a Glance](#-results-at-a-glance)
- [Key Learnings](#-key-learnings)
- [License](#-license)

---

## 📌 Overview

This repository contains two hands-on machine learning projects that walk through the **full ML workflow** — from data exploration to model training and evaluation — using two classic, beginner-friendly datasets:

| Project | Type | Dataset | Algorithm |
|---|---|---|---|
| 🎓 Student Performance Predictor | Regression | Custom dataset (Hours vs. Score) | Linear Regression |
| 🌸 Flower Classifier | Classification | Iris dataset (built-in) | k-Nearest Neighbors (k-NN) |

Each project is broken into clear, incremental tasks — making this repo a great reference for anyone learning the fundamentals of supervised machine learning.

---

## 🎓 Project 1 — Student Performance Predictor

**Goal:** Predict a student's exam score based on the number of hours studied.

**Tools:** Python · pandas · scikit-learn · matplotlib

<details open>
<summary><b>Task 1 — Load & Explore the Data</b></summary>
<br>

Created a small dataset of `Hours Studied` vs. `Exam Score` and explored its structure (`head()`, `describe()`, missing-value checks).

| Metric | Value |
|---|---|
| Total samples | 10 |
| Average hours studied | 5.5 |
| Average exam score | 64.8 |
| Hours ↔ Score correlation | **0.997** (very strong) |

</details>

<details open>
<summary><b>Task 2 — Train a Linear Regression Model</b></summary>
<br>

Split the data (80% train / 20% test) and trained a `LinearRegression` model to map hours → score.

| Parameter | Value |
|---|---|
| Slope (coefficient) | 6.78 |
| Intercept | 27.06 |
| Learned equation | `Score = 6.78 × Hours + 27.06` |

</details>

<details open>
<summary><b>Task 3 — Evaluate & Make Predictions</b></summary>
<br>

Evaluated the trained model on unseen test data using **Mean Absolute Error (MAE)**, then used it to predict a new score.

| Metric | Value |
|---|---|
| Mean Absolute Error | **2.25 points** |
| Prediction for 4.5 hours studied | **57.59** |

</details>

---

## 🌸 Project 2 — Flower Classifier

**Goal:** Classify iris flowers into three species — *setosa*, *versicolor*, and *virginica* — based on petal and sepal measurements.

**Tools:** Python · pandas · scikit-learn (Iris dataset built-in)

<details open>
<summary><b>Task 4 — Prepare the Data (Train/Test Split)</b></summary>
<br>

Loaded the classic Iris dataset and split it into training (70%) and testing (30%) sets.

| Metric | Value |
|---|---|
| Total samples | 150 |
| Training samples | 105 |
| Test samples | 45 |

</details>

<details open>
<summary><b>Task 5 — Train a k-Nearest Neighbors (k-NN) Classifier</b></summary>
<br>

Trained a `KNeighborsClassifier` (k=3) to classify flowers by majority vote among their nearest neighbors.

| Metric | Value |
|---|---|
| k (neighbors) | 3 |
| Test accuracy | **97.78%** |

</details>

<details open>
<summary><b>Task 6 — Improve with Feature Scaling & Full Evaluation</b></summary>
<br>

Scaled all features to a 0–1 range with `MinMaxScaler`, re-trained k-NN, and ran a full evaluation.

| Metric | Value |
|---|---|
| Unscaled accuracy | 97.78% |
| Scaled accuracy | 97.78% |
| Misclassifications | 1 (*versicolor* → predicted as *virginica*) |

**Confusion Matrix**

```
[[14  0  0]
 [ 0 18  0]
 [ 0  1 12]]
```

**Classification Report**

```
              precision    recall  f1-score   support
      setosa       1.00      1.00      1.00        14
  versicolor       0.95      1.00      0.97        18
   virginica       1.00      0.92      0.96        13
```

</details>

---

## 🛠 Tech Stack

| Category | Tools |
|---|---|
| Language | Python 3.10+ |
| Data Handling | pandas |
| Machine Learning | scikit-learn |
| Environment | Google Colab / Jupyter Notebook |

---

## 📂 Project Structure

```
.
├── project-1-student-performance/
│   ├── task1_data_exploration.py
│   ├── task2_train_linear_regression.py
│   └── task3_evaluate_predict.py
│
├── project-2-flower-classifier/
│   ├── task4_prepare_iris_data.py
│   ├── task5_knn_classifier.py
│   └── task6_scaling_evaluation.py
│
└── README.md
```

---

## 🚀 Getting Started

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/<your-repo-name>.git
cd <your-repo-name>

# 2. Install dependencies
pip install pandas scikit-learn matplotlib

# 3. Run any task script
python project-1-student-performance/task1_data_exploration.py
```

> 💡 No external downloads needed — the Iris dataset ships built-in with scikit-learn.

---

## 📊 Results at a Glance

| Task | Model | Result |
|---|---|---|
| Task 2 | Linear Regression | Score = 6.78 × Hours + 27.06 |
| Task 3 | Linear Regression | MAE = 2.25 points |
| Task 5 | k-NN (k=3) | 97.78% accuracy |
| Task 6 | k-NN + Scaling | 97.78% accuracy, 1 misclassification |

---

## 💡 Key Learnings

- 📈 **Regression** — A single strong feature (hours studied) can predict outcomes with very low error when the relationship is near-linear.
- 🌸 **Classification** — k-NN performs excellently on well-separated data like Iris, even without feature scaling.
- ⚖️ **Scaling** — Important for distance-based algorithms in general, though its impact depends on how the original features are measured.
- 🧩 **Confusion Matrices** — Reveal *which* classes get confused, not just *how often* — crucial for diagnosing real-world models.

---

## 📄 License

This project is licensed under the **MIT License** — feel free to use, modify, and share.

---

<div align="center">

Made with 🐍 Python and ☕ curiosity

</div>
