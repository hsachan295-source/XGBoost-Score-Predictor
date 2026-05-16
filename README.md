# XGBoost Student Score Predictor

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://xgboost-score-predictor-owypx692zb6a7knrqwqkq2.streamlit.app/)

> A production-ready machine learning web application that predicts student academic performance using an optimised XGBoost Regressor. Built with Streamlit and deployed with a premium dark-mode dashboard UI.

---

## 🚀 Live Demo

🔗 **[https://xgboost-score-predictor-owypx692zb6a7knrqwqkq2.streamlit.app/](https://xgboost-score-predictor-owypx692zb6a7knrqwqkq2.streamlit.app/)**

---

## Project Overview

This application predicts a student's exam score based on seven key academic and lifestyle features. The underlying model is a tuned **XGBoost Regressor** (200 trees, max depth 3, learning rate 0.1) trained with `reg:squarederror` as the objective. Categorical inputs are handled via pre-fitted `LabelEncoder` objects persisted alongside the model.

---

## Project Structure

```
29-XGBoost-Score-Predictor/
│
├── app.py                  # Streamlit UI – main entry point
├── predictor.py            # Model loading & prediction logic
├── utils.py                # Feature importance helpers & chart builders
│
├── best_xgb_model.pkl      # Trained XGBoost model (persisted)
├── label_encoders.pkl      # Dict of LabelEncoders for categorical columns
│
├── requirements.txt        # Python dependencies
└── README.md               # This file
```

---

## Features

| Feature | Type | Description |
|---|---|---|
| `study_hours` | Numeric | Daily study hours (0 – 12) |
| `class_attendance` | Numeric | Attendance percentage (0 – 100) |
| `sleep_hours` | Numeric | Nightly sleep hours (4 – 10) |
| `sleep_quality` | Categorical | `poor` / `average` / `good` |
| `study_method` | Categorical | `self-study` / `group study` / `coaching` / `online videos` / `mixed` |
| `facility_rating` | Categorical | `low` / `medium` / `high` |
| `exam_difficulty` | Categorical | `easy` / `moderate` / `hard` |

---

## Model Details

| Parameter | Value |
|---|---|
| Algorithm | XGBoost Regressor |
| n_estimators | 200 |
| max_depth | 3 |
| learning_rate | 0.1 |
| objective | reg:squarederror |

### Feature Importance

| Rank | Feature | Importance |
|---|---|---|
| 1 | study_hours | 60.2% |
| 2 | class_attendance | 11.9% |
| 3 | sleep_quality | 9.9% |
| 4 | study_method | 7.4% |
| 5 | facility_rating | 7.1% |
| 6 | sleep_hours | 2.9% |
| 7 | exam_difficulty | 0.5% |

---

## Getting Started

### 1. Clone / Download

```bash
cd "d:/Data science course/10-Machine learning/29-XGBoost-Score-Predictor"
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the Application

```bash
streamlit run app.py
```

The app will open automatically in your default browser at `http://localhost:8501`.

---

## File Descriptions

### `app.py`
Main Streamlit application. Defines the full dashboard UI including the sidebar input form, prediction display panel, feature importance chart, and model information cards.

### `predictor.py`
Encapsulates all model I/O logic:
- Loads `best_xgb_model.pkl` and `label_encoders.pkl` once via `@st.cache_resource`.
- Accepts raw user inputs, applies label encoding to categoricals, and returns the predicted score.

### `utils.py`
Utility helpers:
- `get_feature_importance_df()` – returns a sorted DataFrame of feature names and importances.
- `build_importance_chart()` – returns a Plotly horizontal bar chart for the Streamlit dashboard.

---

## Requirements

- Python 3.9+
- See `requirements.txt` for minimum package versions (compatible with Streamlit Cloud).

---

## License

For educational purposes only.
