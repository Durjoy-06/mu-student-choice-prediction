# MU Student Choice Prediction

A machine learning project that predicts student choice categories for Metropolitan University using academic, financial, social, and campus-related factors.

## Project Overview
This project analyzes student profiles and predicts the most likely choice category based on input variables such as GPA, academic background, fee affordability, location, faculty friendliness, and recommendation factors.

## Dataset
- 250 final records
- 17 features
- Target variable: `Choice_Category`

## Best Model
The Random Forest model performed best among the evaluated models.

## Performance Metrics
- Accuracy: 94%
- Weighted Precision: 94.16%
- Weighted Recall: 94%
- Weighted F1-score: 94%

## Project Structure
- `app_ui.py` — Streamlit web application
- `EDA.ipynb` — Exploratory data analysis notebook
- `metropolitan_university_student_choice_250.csv` — dataset
- `best_model.pkl` — trained model artifact
- `best_tuned_model.pkl` — tuned model artifact
- `retrained_best_model.pkl` — retrained model artifact
- `project_summary.json` — project summary and metrics

## Run the App
```bash
streamlit run app_ui.py
```

## Tech Stack
- Python
- pandas
- NumPy
- scikit-learn
- Streamlit
- joblib

## Goal
To build a practical prediction system that helps understand which factors influence student choice decisions in a university context.
