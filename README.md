
# Karachi WaterWise 💧

**Household Water Scarcity Prediction**

Karachi WaterWise is a Streamlit-based machine learning application that estimates whether a household's characteristics resemble those of households that reported water scarcity in a Karachi household survey.

> The application reflects patterns in survey responses. It does not measure live water availability or predict the timing of future shortages.

## ✨ Project Overview

- **Dataset:** 938 household survey records
- **Input features:** 15 household characteristics
- **Target:** Reported water scarcity (`1`) or no reported water scarcity (`0`)
- **Models evaluated:** Logistic Regression, Decision Tree, Random Forest and K-Means clustering
- **Primary prediction model:** Logistic Regression
- **Application:** Streamlit

## 📊 Model Evaluation

The classification models were evaluated using a stratified train-test split of 750 training records and 188 test records.

| Metric | Logistic Regression | Decision Tree | Random Forest |
|---|---:|---:|---:|
| Accuracy | 90.43% | 86.17% | 87.77% |
| Precision | 92.31% | 96.69% | 89.19% |
| Recall | 94.96% | 84.17% | 94.96% |
| F1-score | 93.62% | 90.00% | 91.99% |
| ROC-AUC | 92.01% | 91.09% | 93.62% |

Logistic Regression is used as the primary model because it achieved the highest accuracy and F1-score, while tying Random Forest on recall. Decision Tree achieved the highest precision, and Random Forest achieved the highest ROC-AUC.

These are results on the held-out test set; they are not guarantees of performance on new households.

## 🧠 Machine Learning Workflow

1. Clean and prepare the household survey data.
2. Encode the target as `1` (reported scarcity) and `0` (no reported scarcity).
3. Prepare the 15 household input features.
4. Split the data into training and testing sets using stratification.
5. Train and evaluate Logistic Regression, Decision Tree and Random Forest.
6. Apply K-Means clustering to explore household segments.
7. Use the saved Logistic Regression pipeline in the Streamlit prediction interface.

The saved classification pipeline performs its preprocessing internally. The application does not retrain the models when it starts.

## 🖥️ Application Features

The Streamlit application contains two pages:

- **Home:** Project introduction and a brief explanation of the workflow.
- **Household Prediction:** Enter household characteristics and receive a predicted category with an estimated probability of reported water scarcity.

The prediction form uses these 15 features:

`household_members`, `house_size`, `district`, `area_name`, `education`, `house_type`, `entitlement`, `rent`, `income_rank`, `expenditure_rank`, `has_piped`, `supply_days`, `fixed_timing`, `has_underground`, `has_overhead`.

## 📁 Repository Structure

```text
Karachi-WaterWise/
├── app.py
├── README.md
├── requirements.txt
├── .gitignore
├── data/
├── models/
├── outputs/
├── demo/
│   └── Karachi WaterWise Demo Video.mp4
├── presentation/
│   └── Karachi WaterWise Presentation.pptx
├── report/
│   └── Karachi WaterWise Project Report.pdf
├── tests/
├── tools/
└── utils/
```

- `app.py` — Main Streamlit application.
- `data/` — Survey datasets, split indices and data dictionary.
- `models/` — Saved machine learning pipelines and model metadata.
- `outputs/` — Evaluation metrics, visualizations and analysis results.
- `demo/` — Project demonstration video.
- `presentation/` — Project presentation slides.
- `report/` — Detailed project report.
- `tests/` — Basic project smoke checks.
- `tools/` — Supporting data/model preparation scripts.
- `utils/` — Schema, validation, prediction and model-loading modules.

## 📄 Project Report

[View Karachi WaterWise Project Report](report/Karachi%20WaterWise%20Project%20Report.pdf)

## 🎬 Demo Video

[Watch Karachi WaterWise Project Demo](demo/Karachi%20WaterWise%20Demo%20Video.mp4)

## 📽️ Project Presentation

[View Karachi WaterWise Presentation](presentation/Karachi%20WaterWise%20Presentation.pptx)

## ⚙️ Installation and Setup

**Recommended environment:** Python 3.12.

The saved model artifacts require **scikit-learn 1.6.1 exactly**. Keep the pinned dependency versions in `requirements.txt`.

### Windows PowerShell

```powershell
# 1. Create a virtual environment
py -3.12 -m venv .venv

# 2. Activate it
.venv\Scripts\Activate.ps1

# 3. Upgrade pip
python -m pip install --upgrade pip

# 4. Install project dependencies
pip install -r requirements.txt

# 5. Run the Streamlit application
streamlit run app.py
```

### macOS / Linux

```bash
# 1. Create a virtual environment
python3.12 -m venv .venv

# 2. Activate it
source .venv/bin/activate

# 3. Upgrade pip
python -m pip install --upgrade pip

# 4. Install project dependencies
pip install -r requirements.txt

# 5. Run the Streamlit application
streamlit run app.py
```

The application should open in your browser at:

`http://localhost:8501`

## 🧪 Running the Smoke Checks

After installing the dependencies, run:

```bash
python tests/smoke_checks.py
```

## 🔎 Important Notes

- The target represents the household's survey response; it is not a direct sensor measurement.
- The model does not forecast future shortages, inspect live pipelines, measure water quality or establish the causes of scarcity.
- If house size or rent is unknown, the application passes a missing value to the saved pipeline's median imputer.
- If a household has no piped connection, supply days are set to `0` and fixed timing is set to `Not_Applicable`.
- The saved models were created with scikit-learn 1.6.1. Using a different version may cause compatibility problems.

## 📦 Dependencies

Dependencies and pinned versions are listed in [`requirements.txt`](requirements.txt).
