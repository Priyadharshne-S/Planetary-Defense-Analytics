# 🪐 Planetary Defense Analytics

### Machine Learning-Based Asteroid Classification and Diameter Prediction

[![Python](https://img.shields.io/badge/Python-3.13-blue)](https://www.python.org/)
[![Scikit-learn](https://img.shields.io/badge/Scikit--learn-Machine%20Learning-orange)](https://scikit-learn.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-red)](https://streamlit.io/)
[![Status](https://img.shields.io/badge/Project-Completed-success)]()

---

## 📌 Project Overview

**Planetary Defense Analytics** is a data science and machine learning project that explores asteroid characteristics and develops predictive models for Potentially Hazardous Asteroid (PHA) classification and asteroid diameter estimation.

The project uses a large NASA asteroid dataset containing orbital parameters, physical characteristics, and classification information.

Using Python, Pandas, NumPy, Scikit-learn, and Streamlit, the project covers the complete machine learning workflow, including data preparation, exploratory data analysis, feature engineering, model development, evaluation, hyperparameter tuning, and interactive dashboard development.

The project addresses two major machine learning problems:

1. **PHA Classification:** Predict whether an asteroid is classified as a Potentially Hazardous Asteroid (PHA).
2. **Asteroid Diameter Prediction:** Estimate an asteroid's diameter in kilometers using its physical and orbital characteristics.

An interactive Streamlit dashboard provides an interface for exploring the project and generating predictions using the trained models.

> **Disclaimer:** This project is intended for educational and analytical purposes. Its predictions are not official astronomical hazard assessments and must not be used as a substitute for professional asteroid monitoring and risk evaluation.

---

## 🎯 Project Objectives

- Understand and analyze a large asteroid dataset.
- Perform data cleaning and preprocessing.
- Conduct exploratory data analysis (EDA).
- Investigate feature relationships and multicollinearity.
- Engineer meaningful orbital features.
- Address severe class imbalance in PHA classification.
- Develop and compare multiple classification and regression models.
- Perform feature selection and feature importance analysis.
- Optimize model hyperparameters using cross-validation.
- Evaluate models using appropriate performance metrics.
- Save and verify trained machine learning pipelines.
- Develop an interactive Streamlit dashboard for predictions and model insights.

---

## 🛠️ Technologies and Libraries

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Data manipulation and analysis |
| NumPy | Numerical computing |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Scikit-learn | Machine learning and preprocessing |
| Imbalanced-learn | Handling class imbalance |
| XGBoost | Gradient boosting classification |
| Joblib | Saving and loading trained models |
| Streamlit | Interactive dashboard development |
| Plotly | Interactive visualizations |
| VS Code | Development environment |

---

## 📂 Dataset Description

The project uses a large asteroid dataset containing:

- **Total records:** 958,524
- **Total features:** 45
- **Records with PHA classification available:** 938,603
- **Records with diameter information available:** 136,209

The dataset contains asteroid identification details, physical properties, orbital characteristics, and hazard classification information.

### Important Dataset Features

| Feature | Description |
|---|---|
| `pha` | Potentially Hazardous Asteroid classification |
| `diameter` | Estimated asteroid diameter in kilometers |
| `H` | Absolute magnitude |
| `albedo` | Surface reflectivity |
| `e` | Orbital eccentricity |
| `a` | Semi-major axis |
| `q` | Perihelion distance |
| `i` | Orbital inclination |
| `om` | Longitude of ascending node |
| `w` | Argument of perihelion |
| `ma` | Mean anomaly |

### Dataset Preparation

Separate datasets were prepared for the two machine learning tasks.

**Classification dataset:**
- Training features: 750,882 records
- Testing features: 187,721 records
- Features used: 11
- Target: `pha`

**Regression dataset:**
- Training features: 108,967 records
- Testing features: 27,242 records
- Features used: 12
- Target: `diameter`

The target variables were handled separately to ensure that each machine learning task used the appropriate observations and predictors.

**Dataset availability:** The original 437.33 MB dataset is excluded from this GitHub repository because of its size. Processed datasets and trained model artifacts are maintained separately in the project structure.

---

## 🧹 Data Cleaning and Preparation

The dataset was inspected and prepared before performing exploratory data analysis and machine learning.

The preparation process included:

- Inspecting dataset dimensions and column types.
- Checking missing values and duplicate records.
- Removing records with missing target values for the respective prediction tasks.
- Identifying identifier and unsuitable columns.
- Selecting relevant features for classification and regression.
- Converting orbital angular measurements into sine and cosine features.
- Splitting data into training and testing datasets.
- Handling missing predictor values through preprocessing pipelines.

### Data Quality Considerations

- No duplicate full records were identified.
- No duplicate asteroid IDs or SPKIDs were identified.
- Four records with non-positive semi-major axis values were identified and investigated rather than automatically discarded, since hyperbolic orbital cases can be valid.
- Missing predictor values were handled within preprocessing pipelines.
- Imputation and preprocessing were fitted using training data to reduce data leakage.

### Orbital Feature Engineering

Orbital angles were converted into sine and cosine components:

- `om` → `om_sin`, `om_cos`
- `w` → `w_sin`, `w_cos`
- `ma` → `ma_sin`, `ma_cos`

This transformation helps represent the circular nature of orbital angles in machine learning models.

---

## 📊 Exploratory Data Analysis (EDA)

Exploratory Data Analysis was performed to understand asteroid characteristics, examine distributions, identify patterns, and investigate relationships between important features.

The analysis included:

- PHA classification distribution.
- Asteroid diameter distribution.
- Absolute magnitude distribution.
- Albedo distribution.
- Orbital class distribution.
- Correlation analysis.
- Feature importance analysis.
- Perihelion distance analysis.
- Multicollinearity investigation.

### PHA Class Imbalance

The labelled classification dataset contains:

- Non-PHA observations: 936,537
- PHA observations: 2,066
- Positive PHA proportion: approximately 0.22%

This severe class imbalance makes PHA classification challenging. Consequently, accuracy alone is not sufficient to evaluate model performance.

### Perihelion Distance and PHA Classification

The analysis identified a strong relationship between perihelion distance (`q`) and PHA classification.

| PHA Classification | Mean Perihelion Distance |
|---|---:|
| Non-PHA | 2.401 AU |
| PHA | 0.760 AU |

All PHA-labelled observations in the analysed dataset had perihelion distances below 1.3 AU.

However, a perihelion distance below 1.3 AU alone does not establish PHA status. It is associated with Near-Earth Object classification, while PHA classification requires additional criteria.

Therefore, perihelion distance was retained as a predictive feature, with its strong relationship to the target documented as a methodological consideration.

### Feature Ablation Experiment: Classification Without Perihelion Distance

An additional experiment was conducted by training an Extra Trees classifier without perihelion distance (`q`), using the same training and testing datasets and model configuration.

| Metric | With q | Without q |
|---|---:|---:|
| Precision | 0.5185 | 0.8500 |
| Recall | 0.6780 | 0.0412 |
| F1 Score | 0.5876 | 0.0785 |
| ROC-AUC | 0.9986 | 0.9967 |

Removing `q` caused a substantial decrease in recall and F1 score.

Although precision increased, the model missed most of the actual PHA observations.

This experiment indicates that perihelion distance contributes important predictive information to the classification model. The original all-feature model was therefore retained as the primary classifier.

### Regression Feature Importance Analysis

Permutation importance was used to investigate the contribution of individual features to asteroid diameter prediction.

The most influential features were:

| Feature | Increase in RMSE |
|---|---:|
| H | 10.881 km |
| Albedo | 2.478 km |
| om_cos | 0.054 km |
| om_sin | 0.042 km |
| a | 0.037 km |
| e | 0.016 km |

Absolute magnitude (`H`) was the most influential feature, followed by albedo.

Other orbital features showed substantially smaller contributions.

Some features produced slightly negative permutation importance values, indicating that shuffling those features marginally improved test performance in the experiment.

Permutation importance measures predictive contribution rather than causation, and correlated features can affect individual importance estimates.

### Multicollinearity Analysis

Multicollinearity was investigated using correlation matrices and Variance Inflation Factor (VIF).

**Classification:**
- All feature VIF values were below 1.43.
- Highest VIF: H (1.42).
- No serious multicollinearity was identified.

**Regression:**
- All feature VIF values were below 2.23.
- Highest VIF: perihelion distance (q), approximately 2.22.
- The correlation between eccentricity (e) and perihelion distance (q) was moderately negative.

**Conclusion:** Both datasets showed acceptable multicollinearity levels. No features were removed solely based on correlation or VIF analysis.

---

## 📈 EDA Visualizations

The following visualizations were generated and saved in the `visualizations/` directory.

| Visualization | Purpose |
|---|---|
| `pha_distribution.png` | Distribution of PHA and non-PHA asteroids |
| `diameter_distribution.png` | Distribution of asteroid diameters |
| `magnitude_distribution.png` | Distribution of absolute magnitude |
| `albedo_distribution.png` | Distribution of asteroid albedo |
| `orbital_class_distribution.png` | Distribution of orbital classes |
| `correlation_heatmap.png` | Overall numerical feature correlations |
| `classification_correlation_heatmap.png` | Classification feature correlations |
| `regression_correlation_heatmap.png` | Regression feature correlations |
| `perihelion_distance_by_pha.png` | Perihelion distance by PHA classification |
| `classification_feature_importance.png` | Classification feature importance |
| `regression_feature_importance.png` | Regression feature importance |
| `classification_permutation_importance.png` | Classification permutation importance |
| `regression_permutation_importance.png` | Regression permutation importance |

---

## ☄️ Machine Learning Task 1: PHA Classification

### Objective

Predict whether an asteroid belongs to the Potentially Hazardous Asteroid category.

The target variable is `pha`, with two classes:

- `Y` – Potentially Hazardous Asteroid
- `N` – Not classified as a Potentially Hazardous Asteroid

### Class Imbalance Handling

Since PHA-positive observations represent approximately 0.22% of labelled records, different approaches were investigated:

- Class weighting.
- SMOTE (Synthetic Minority Over-sampling Technique).
- XGBoost with adjusted positive-class weights.

Preprocessing and model training were organized using machine learning pipelines.

### Classification Models Evaluated

Five classification approaches were compared:

1. Logistic Regression with class weighting.
2. Random Forest with balanced class weights.
3. Extra Trees Classifier with balanced class weights.
4. Logistic Regression with SMOTE.
5. XGBoost with adjusted class weights.

### Selected Classification Model: Extra Trees Classifier

The Extra Trees Classifier was selected as the primary classification model based on its balance between precision and recall, measured using the F1 score.

**Test-set performance:**

| Metric | Result |
|---|---:|
| Accuracy | 0.9979 |
| Precision | 0.5185 |
| Recall | 0.6780 |
| F1 Score | 0.5876 |
| ROC-AUC | 0.9986 |

### Classification Model Interpretation

The selected model identifies approximately 67.8% of actual PHA cases in the test dataset.

The high ROC-AUC indicates strong ranking performance. However, precision and recall provide a more practical understanding of its ability to identify positive PHA observations.

Because missing a potentially hazardous object is an important consideration, recall is particularly relevant when interpreting classification performance.

### Classification Hyperparameter Tuning

A Random Forest classifier was also optimized using RandomizedSearchCV.

The search evaluated selected hyperparameter combinations using cross-validation and F1-score optimization.

The best parameters included:

- `n_estimators`: 50
- `max_depth`: 15
- `min_samples_split`: 5
- `min_samples_leaf`: 2
- `max_features`: sqrt

**Tuned Random Forest test results:**

| Metric | Result |
|---|---:|
| Accuracy | 0.9963 |
| Precision | 0.3750 |
| Recall | 0.9952 |
| F1 Score | 0.5447 |
| ROC-AUC | 0.9987 |

The tuned Random Forest achieved substantially higher recall but lower precision than the primary Extra Trees model.

It was retained as an alternative high-recall model rather than replacing the primary classifier.

---

## 📏 Machine Learning Task 2: Asteroid Diameter Prediction

### Objective

Estimate asteroid diameter in kilometers using physical and orbital characteristics.

The target variable is `diameter`.

### Regression Models Evaluated

Three regression algorithms were developed and compared:

1. Linear Regression.
2. Random Forest Regressor.
3. Gradient Boosting Regressor.

### Selected Regression Model: Gradient Boosting Regressor

The original Gradient Boosting Regressor was selected as the primary regression model based on its test-set R² score and RMSE.

**Test-set performance:**

| Metric | Result |
|---|---:|
| R² Score | 0.9382 |
| RMSE | 2.4977 km |
| MAE | 0.5360 km |

### Regression Model Interpretation

The selected model achieved an R² score of approximately 0.9382 on the test dataset.

Its Mean Absolute Error was approximately 0.536 km, representing the average absolute difference between predicted and actual asteroid diameters.

The RMSE was approximately 2.498 km. The difference between RMSE and MAE indicates that larger prediction errors have a noticeable influence on the overall error measure.

### Regression Hyperparameter Tuning

Gradient Boosting was further optimized using RandomizedSearchCV with cross-validation and negative RMSE scoring.

The best parameters included:

- `n_estimators`: 100
- `learning_rate`: 0.05
- `max_depth`: 3
- `min_samples_leaf`: 2

**Tuned Gradient Boosting test results:**

| Metric | Result |
|---|---:|
| R² Score | 0.9355 |
| RMSE | 2.5503 km |
| MAE | 0.6232 km |

The tuned model performed slightly worse than the original Gradient Boosting model on all three test metrics.

Therefore, the original Gradient Boosting model was retained as the primary regression model, while the tuned model was preserved for comparison.

### Regression Feature Selection

Formal feature selection was performed using Scikit-learn's `SelectFromModel`.

The selection process identified:

- Original regression features: 12
- Selected regression features: H and albedo
- Number of selected features: 2

An experimental comparison using the selected features produced:

| Metric | All 12 Features | Selected 2 Features |
|---|---:|---:|
| R² Score | 0.9375 | 0.9655 |
| RMSE | 2.5116 km | 1.8646 km |
| MAE | 0.5419 km | 0.5386 km |

The selected-feature experiment showed improved performance, particularly in R² and RMSE.

These results represent a feature-selection comparison experiment. Further validation and model optimization would be appropriate before replacing the primary deployed regression model.

---

## 🔍 Feature Selection and Importance

Feature selection was conducted separately for classification and regression using `SelectFromModel`.

**Classification selected features:**
- H
- e
- q

**Regression selected features:**
- H
- albedo

The selection estimators were fitted using training data only. Median imputation was applied to missing regression predictors before fitting the selection estimator.

Permutation importance and built-in feature importance were also examined to understand the contribution of individual predictors.

The results showed that:

- Perihelion distance, eccentricity, and absolute magnitude were important classification predictors.
- Absolute magnitude and albedo were the most influential regression predictors.

The selected-feature classification model achieved higher recall but lower F1 score than the original all-feature model. Therefore, the original Extra Trees model remained the primary classifier.

---

## 💾 Model Saving and Verification

The trained machine learning pipelines were saved using Joblib and successfully reloaded for prediction verification.

### Saved Model Files

**Primary models:**
- `models/best_pha_classification_model.pkl`
- `models/best_diameter_regression_model.pkl`

**Tuned alternative models:**
- `models/tuned_pha_classification_model.pkl`
- `models/tuned_diameter_regression_model.pkl`

Both primary models were integrated into the Streamlit dashboard.

---

## 🖥️ Interactive Streamlit Dashboard

An interactive dashboard was developed using Streamlit to present asteroid analysis and machine learning predictions.

### Dashboard Pages

**1. Overview**
- Introduces the project.
- Displays key dataset statistics.
- Summarizes the two machine learning tasks.

**2. PHA Classification**
- Accepts asteroid orbital parameters.
- Predicts whether an asteroid is classified as a PHA.
- Displays the predicted classification.
- Displays the estimated PHA probability.

**3. Diameter Prediction**
- Accepts asteroid physical and orbital parameters.
- Estimates asteroid diameter in kilometers.
- Displays the regression prediction.

**4. Model Information**
- Presents the selected classification and regression algorithms.
- Displays model evaluation metrics.
- Provides information about model performance.

### Dashboard Technologies

- Streamlit for the interactive application.
- Joblib for loading trained model pipelines.
- Pandas and NumPy for input preparation.
- Custom CSS for dashboard styling and layout.
- Plotly and visualization libraries for analytical presentation.

### Running the Dashboard Locally

```bash
python -m streamlit run app/streamlit_app.py
```

The dashboard loads the saved models and allows users to generate predictions through an interactive interface.

---

## 📁 Project Structure

```text
Planetary_Defense_Analytics/
│
├── app/
│   └── streamlit_app.py
│
├── data/
│   └── processed/
│       ├── X_train_classification.csv
│       ├── X_test_classification.csv
│       ├── y_train_classification.csv
│       ├── y_test_classification.csv
│       ├── X_train_regression.csv
│       ├── X_test_regression.csv
│       ├── y_train_regression.csv
│       ├── y_test_regression.csv
│       ├── classification_model_comparison.csv
│       ├── regression_model_comparison.csv
│       ├── classification_feature_importance.csv
│       ├── regression_feature_importance.csv
│       ├── classification_permutation_importance.csv
│       ├── regression_permutation_importance.csv
│       ├── classification_vif.csv
│       ├── regression_vif.csv
│       └── Additional analysis and evaluation CSV files
│
├── models/
│   ├── best_pha_classification_model.pkl
│   ├── best_diameter_regression_model.pkl
│   ├── tuned_pha_classification_model.pkl
│   └── tuned_diameter_regression_model.pkl
│
├── notebooks/
│   └── Python scripts for data preparation,
│       EDA, modeling, tuning, and evaluation
│
├── visualizations/
│   └── EDA, correlation, and model evaluation charts
│
├── README.md
├── requirements.txt
└── .gitignore
```

**Note:** The original `data/pha_dataset.csv` file and the Python virtual environment are excluded from the GitHub repository.

---

## ⚙️ Installation and Setup

Follow these steps to run the project locally.

### 1. Clone the Repository

```bash
git clone https://github.com/Priyadharshne-S/Planetary-Defense-Analytics.git
```

### 2. Navigate to the Project Folder

```bash
cd Planetary_Defense_Analytics
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

### 4. Activate the Virtual Environment

For Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 5. Install Required Libraries

```bash
pip install -r requirements.txt
```

### 6. Run the Streamlit Dashboard

```bash
python -m streamlit run app/streamlit_app.py
```

The application will open locally in your web browser.

### Dataset Availability

The original NASA asteroid dataset is not included in this repository because of its large file size.
To reproduce the complete data preparation and modeling workflow, obtain the original dataset and place it at:

data/pha_dataset.csv

The processed datasets and saved models are maintained separately within the project.

⚠️ Project Limitations

Class Imbalance: PHA-positive observations represent approximately 0.22% of labelled records, making classification challenging.

Classification Limitations: Predictions depend on the available orbital features and learned patterns. They do not replace official astronomical hazard assessments.

Perihelion Distance: The strong relationship between perihelion distance and PHA classification should be considered when interpreting model predictions.

Diameter Data Availability: Diameter measurements are available for only a subset of the complete asteroid dataset.

Regression Limitations: Diameter predictions can be affected by missing physical measurements, data quality, and the distribution of asteroid sizes.

Model Generalization: Test-set performance may not represent performance on every newly observed asteroid.

Dataset Representation: The models learn from the available dataset and may not generalize equally well to all asteroid populations.

🚀 Future Improvements

Potential future enhancements include:

Exploring additional machine learning algorithms.

Improving PHA classification through advanced imbalance-handling techniques.

Investigating classification probability calibration.

Evaluating alternative classification thresholds based on recall and precision requirements.

Further optimizing regression models.

Exploring additional feature engineering approaches.

Enhancing model explainability.

Evaluating models on additional asteroid datasets.

Expanding dashboard visualizations and interactive analytical features.

Deploying the Streamlit application as a publicly accessible web application.

📌 Conclusion

Planetary Defense Analytics demonstrates the application of data analysis and machine learning techniques to a large asteroid dataset.

By combining data preparation, exploratory data analysis, feature engineering, classification, regression, feature selection, model optimization, and interactive dashboard development, the project provides an integrated environment for exploring asteroid characteristics and generating predictive estimates.

The classification experiments highlight the challenges of severe class imbalance and the importance of recall, precision, and F1 score when evaluating rare positive events.

The regression experiments demonstrate the predictive contribution of absolute magnitude and albedo to asteroid diameter estimation.

The project also emphasizes the importance of data quality, leakage prevention, appropriate evaluation metrics, and responsible interpretation of machine learning predictions.

👩‍💻 Project Information

Project: Planetary Defense Analytics
Domain: Data Science and Machine Learning
Primary Language: Python
Application Framework: Streamlit
Machine Learning Tasks: Binary Classification and Regression
## 📸 Dashboard Screenshots

### 1. Dashboard Overview
![Dashboard Overview](screenshots/Dashboard.png)

### 2. PHA Classification
![PHA Classification](screenshots/PHA_classification.png)

### 3. Diameter Regression
![Diameter Regression](screenshots/Diameter_Prediction.png)

### 4. Data Analysis
![Data Analysis](screenshots/Model Information.png)


