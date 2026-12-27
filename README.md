# Medical Insurance Charges Prediction

A linear regression model that estimates medical insurance charges from basic personal
and lifestyle attributes (age, sex, BMI, number of children, smoking status, and region),
served through an interactive [Streamlit](https://streamlit.io/) web app.

## Demo

Enter a few details — age, sex, BMI, children, smoker status, and region — and the app
returns an estimated insurance charge.

## Dataset

The model is trained on [`insurance.csv`](insurance.csv), a public dataset of 1,338
individuals with the following columns:

| Column     | Description                                  |
|------------|-----------------------------------------------|
| `age`      | Age of the primary beneficiary                 |
| `sex`      | `male` / `female`                              |
| `bmi`      | Body mass index                                |
| `children` | Number of dependents covered                   |
| `smoker`   | `yes` / `no`                                   |
| `region`   | Residential area in the US (4 regions)         |
| `charges`  | Individual medical costs billed (target)       |

## Approach

The full exploration, cleaning, and training workflow lives in
[`insurance.ipynb`](insurance.ipynb):

1. **EDA** — distribution, boxplots, and a correlation heatmap for the numeric features.
2. **Cleaning / encoding** — duplicates dropped; `sex` and `smoker` mapped to binary
   flags (`is_female`, `is_smoker`); `region` one-hot encoded; a `bmi_category`
   (Underweight / Normal / Overweight / Obese) engineered from BMI and one-hot encoded.
3. **Feature selection** — Pearson correlation and chi-squared tests against binned
   charges used to narrow down to the most informative features.
4. **Scaling** — `age`, `bmi`, and `children` standardized with `StandardScaler`.
5. **Modeling** — `LinearRegression` from scikit-learn, trained on an 80/20 split.
6. **Feature engineering gain** — adding a `smoker_obese` interaction term (smoker × obese)
   noticeably improved the fit over the base model:

   | Model               | R²    | Adjusted R² | MAE      | RMSE     |
   |---------------------|-------|--------------|----------|----------|
   | Base features        | 0.804 | 0.798        | 4296.48  | 6001.13  |
   | + `smoker_obese`      | **0.905** | **0.902** | **2351.04** | **4178.59** |

The final model and its preprocessing (`StandardScaler` + expected column order) are
serialized together into [`insurance_model.joblib`](insurance_model.joblib).

## Final features used

```
age, is_female, bmi, children, is_smoker,
region_southeast, bmi_category_Obese, region_northwest, smoker_obese
```

## Project structure

```
.
├── app.py                      # Streamlit app
├── insurance.ipynb             # EDA, feature engineering, and model training
├── insurance_model.joblib      # Saved model + scaler + column order
├── insurance.csv               # Training data
└── README.md
```

## Getting started

### Requirements

- Python 3.9+
- pandas
- scikit-learn
- joblib
- streamlit

Install dependencies:

```bash
pip install pandas scikit-learn joblib streamlit
```

### Run the app

```bash
streamlit run app.py
```

Then open the local URL Streamlit prints (typically `http://localhost:8501`) in your browser.

### Retrain the model

Open `insurance.ipynb` and run all cells. This regenerates `insurance_model.joblib` from
`insurance.csv`.

## How prediction works

`app.py` loads the saved artifact (model, scaler, and expected column order) and, for a
given input:

1. Scales `age`, `bmi`, and `children` using the saved `StandardScaler`.
2. Derives `is_smoker`, `is_female`, region flags, a `bmi_category_Obese` flag
   (BMI ≥ 30), and the `smoker_obese` interaction term.
3. Assembles the row in the exact column order the model was trained on and calls
   `model.predict(...)`.
4. Displays the estimated charge, floored at 0.

## Notes / limitations

- The model is a simple linear regression intended as a learning/demo project, not a
  production actuarial tool.
- BMI is cast to an integer before scaling/prediction (matching how the training
  notebook processed it), which introduces minor rounding.
- Predictions are estimates based on historical data and should not be used for real
  insurance pricing or medical decisions.


