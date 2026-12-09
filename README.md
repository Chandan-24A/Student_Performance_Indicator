# Student Performance Indicator — End-to-End ML Project

An end-to-end machine learning web application that predicts a student's **Mathematics Score** (`0–100`) from demographic attributes, educational context, and reading/writing scores using scikit-learn, CatBoost, XGBoost, and Flask.

---

## Overview

- **Problem Type**: Regression (predicting `math score`)
- **Dataset**: `notebook/data/StudentsPerformance.csv` (1,000 student records)
- **Web Interface**: Flask app with a landing page (`/`) and an interactive prediction form (`/predictdata`)

### Dataset Features

| Feature | Type | Values / Range |
| :--- | :--- | :--- |
| `gender` | Categorical | `female`, `male` |
| `race/ethnicity` | Categorical | `group A`, `group B`, `group C`, `group D`, `group E` |
| `parental level of education` | Categorical | `some high school`, `high school`, `some college`, `associate's degree`, `bachelor's degree`, `master's degree` |
| `lunch` | Categorical | `standard`, `free/reduced` |
| `test preparation course` | Categorical | `none`, `completed` |
| `reading score` | Numerical | `0 – 100` |
| `writing score` | Numerical | `0 – 100` |
| **`math score` (Target)** | Numerical | `0 – 100` |

---

## Project Structure

```text
Student_Performance_Indicator/
├── app.py                              # Flask application (/ and /predictdata routes)
├── requirements.txt                    # Python dependencies
├── setup.py                            # Package setup (ML_Project v0.0.1)
├── artifacts/                          # Generated data splits, preprocessor.pkl, and model.pkl
├── notebook/
│   ├── EDA _Student_Performance.ipynb  # Exploratory data analysis
│   ├── Model_Training.ipynb            # Model experimentation
│   └── data/
│       └── StudentsPerformance.csv     # Raw dataset
├── src/
│   ├── exception.py                    # CustomException with script/line traceback details
│   ├── logger.py                       # Timestamped file logging to logs/
│   ├── utils.py                        # save_object, load_object, evaluate_model (GridSearchCV)
│   ├── components/
│   │   ├── data_ingestion.py           # Reads CSV, performs 75/25 train-test split, runs pipeline
│   │   ├── data_transformation.py      # ColumnTransformer preprocessing & preprocessor.pkl export
│   │   └── model_trainer.py            # Hyperparameter tuning across 8 regressors & model.pkl export
│   └── pipeline/
│       ├── predict_pipeline.py         # CustomData & PredictPipeline for inference
│       └── train_pipeline.py
└── templates/
    ├── index.html                      # Home page (/)
    └── home.html                       # Prediction input form & result page (/predictdata)
```

---

## ML Pipeline

1. **Data Ingestion** (`src/components/data_ingestion.py`):
   - Loads `notebook/data/StudentsPerformance.csv`, saves `artifacts/raw.csv`, and splits into `artifacts/train.csv` (75%) and `artifacts/test.csv` (25%) with `random_state=42`.
2. **Data Transformation** (`src/components/data_transformation.py`):
   - **Numerical pipeline**: `SimpleImputer(strategy="median")` → `StandardScaler()`.
   - **Categorical pipeline**: `SimpleImputer(strategy="most_frequent")` → `OneHotEncoder()` → `StandardScaler()`.
   - Saves the fitted `ColumnTransformer` to `artifacts/preprocessor.pkl`.
3. **Model Training** (`src/components/model_trainer.py`):
   - Tunes and evaluates 8 regression models via 3-fold `GridSearchCV` (scored by $R^2$):
     - Random Forest
     - Decision Tree
     - Gradient Boosting
     - Linear Regression
     - K-Nearest Neighbour Regressor
     - XGBRegressor
     - CatBoost Regressor
     - AdaBoost Regressor
   - Saves the top-performing model (requiring test $R^2 \ge 0.6$) to `artifacts/model.pkl`.
4. **Prediction Pipeline** (`src/pipeline/predict_pipeline.py`):
   - `CustomData` formats form inputs into a DataFrame matching the trained preprocessor columns (`gender`, `race/ethnicity`, `parental level of education`, `lunch`, `test preparation course`, `reading score`, `writing score`).
   - `PredictPipeline` loads `artifacts/preprocessor.pkl` and `artifacts/model.pkl` to return the predicted math score.

---

## Setup & Usage

### 1. Create / Activate Environment & Install Dependencies

```bash
pip install -r requirements.txt
```

To install `ML_Project` in editable mode from `setup.py`:

```bash
pip install -e .
```

### 2. Run Training Pipeline (Generate Artifacts)

```bash
python src/components/data_ingestion.py
```

This runs data ingestion, data transformation, and model training, saving outputs in `artifacts/`.

### 3. Start the Flask Web Application

```bash
python app.py
```

The server starts on `0.0.0.0:5000`:
- **Home Page**: `http://127.0.0.1:5000/` (`templetes/index.html`)
- **Prediction Form**: `http://127.0.0.1:5000/predictdata` (`templetes/home.html`)

---

## Author

- **Chandan Kumar Sahoo** (`sahoochandankumar96@gmail.com`)
