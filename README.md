

# 🚢 Titanic Survival Prediction Using Machine Learning

Predicting passenger survival on the Titanic disaster using classification models and historical passenger data.

---

## 📌 Table of Contents

* <a href="#overview">Overview</a>
* <a href="#business-problem">Business Problem</a>
* <a href="#dataset">Dataset</a>
* <a href="#tools--technologies">Tools & Technologies</a>
* <a href="#project-structure">Project Structure</a>
* <a href="#data-preparation">Data Preparation</a>
* <a href="#model-training">Model Training</a>
* <a href="#how-to-run-this-project">How to Run This Project</a>
* <a href="#final-recommendations">Final Recommendations</a>
* <a href="#author--contact">Author & Contact</a>

---

<h2><a class="anchor" id="overview"></a>Overview</h2>

This project predicts **whether a passenger survived or not** in the Titanic disaster.
It uses **Python** and **Machine Learning classification algorithms** to analyze features like age, gender, and ticket class.

---

<h2><a class="anchor" id="business-problem"></a>Business Problem</h2>

* The Titanic disaster dataset is a **classic benchmark problem** in data science
* Predicting survival helps in understanding **impact of socio-economic and demographic factors**
* Useful for **learning classification modeling, feature engineering, and data preprocessing**

---

<h2><a class="anchor" id="dataset"></a>Dataset</h2>

* Dataset: Titanic Passenger Dataset (`titanic.csv`)
* Features include:

  * `PassengerId`, `Pclass`, `Name`, `Sex`, `Age`, `SibSp`, `Parch`, `Ticket`, `Fare`, `Cabin`, `Embarked`
* Target Variable: `Survived` (0 = No, 1 = Yes)

---

<h2><a class="anchor" id="tools--technologies"></a>Tools & Technologies</h2>

* Python (Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn)
* Jupyter Notebook
* Git & GitHub

---

<h2><a class="anchor" id="project-structure"></a>Project Structure</h2>

```
Titanic-Prediction/
│
├── README.md
├── .gitignore
├── requirements.txt
│
├── data/
│   └── titanic.csv
│
├── notebooks/
│   ├── exploratory_data_analysis.ipynb
│   └── titanic_modeling.ipynb
│
├── src/
│   ├── data_preparation.py
│   └── train_model.py
│
└── models/
    └── titanic_model.pkl
```

---

<h2><a class="anchor" id="data-preparation"></a>Data Preparation</h2>

* Handle missing values (`Age`, `Cabin`, `Embarked`)
* Encode categorical variables (`Sex`, `Embarked`)
* Feature scaling for numerical values
* Train-test split applied

---

<h2><a class="anchor" id="model-training"></a>Model Training</h2>

* Classification models used:

  * Logistic Regression
  * Random Forest Classifier
  * Support Vector Machine (SVM)
* Evaluation metrics: **Accuracy, Precision, Recall, F1-score, ROC-AUC**
* Best model saved as `models/titanic_model.pkl`

---

<h2><a class="anchor" id="how-to-run-this-project"></a>How to Run This Project</h2>

1. Clone the repository:

```bash
git clone https://github.com/yourusername/Titanic-Prediction.git
```

2. Activate virtual environment and install dependencies:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

3. Run data preparation:

```bash
python src/data_preparation.py
```

4. Train the model:

```bash
python src/train_model.py
```

5. Explore notebooks:

```
notebooks/exploratory_data_analysis.ipynb
notebooks/titanic_modeling.ipynb
```

---

<h2><a class="anchor" id="final-recommendations"></a>Final Recommendations</h2>

* Logistic Regression is good for interpretability
* Random Forest or SVM gives higher accuracy
* Feature engineering (family size, title extraction from names) can improve results further

---

<h2><a class="anchor" id="author--contact"></a>Author & Contact</h2>

*Prince Rajak*
Aspiring Data Scientist
📧 Email: [rajakprince30112002@gmail.com](mailto:rajakprince30112002@gmail.com)


