# MLPA-Project
EV charging congestion analysis and predictive modeling

Description
---------
Machine learning project analyzing electric vehicle (EV) charging congestion in urban areas. The work includes data preprocessing, exploratory/correlation analysis, feature engineering, and predictive modeling to inform charging-station distribution and congestion mitigation.

Repository highlights
-------------------
- Notebooks (primary work):
  - EV_Charging_Data_Preprocessing.ipynb — data cleaning and preprocessing
  - Model_Training_Improved.ipynb — improved feature engineering and model training (LSTM, XGBoost, Random Forest, Linear Regression) with full experimental results
  - Model_Training.ipynb — original/alternate model training notebook (small)

- Python scripts and reports:
  - filter_dataset.py, analyze_dataset_quality.py, correlation_analysis.py, visual_explanation.py
  - dataset_analysis_report.md, filtering_report.md, correlation_explanation.md

- Artifacts:
  - correlation_results.csv, correlation_matrix_heatmap.png, correlation_analysis_charts.png
  - linear_regression_model.pkl, linear_regression_model_improved.pkl

Key dataset information
-----------------------
- Expected dataset file used by notebooks: `dataset/ev_charging_dataset_features.csv` (not committed here).
- In Model_Training_Improved.ipynb the loaded dataset shape: 64,945 rows × 37 columns (before feature expansion).
- Target variable: `Charging_Load_kW`
  - mean ≈ 39.98 kW
  - std ≈ 9.99 kW (coefficient of variation ≈ 25%)

Feature engineering
-------------------
- The improved notebook adds 7 new features (3 lag features + 4 rolling statistics), producing 43 features total.
  - Lag features: `Charging_Load_lag1`, `Charging_Load_lag24`, `Charging_Load_lag168`
  - Rolling stats: `Charging_Load_rolling_mean_24h`, `Charging_Load_rolling_std_24h`, `Charging_Load_rolling_mean_168h`, `Charging_Load_rolling_std_168h`

Correlation summary
-------------------
- `correlation_results.csv` shows all linear correlations with the target are extremely weak (absolute correlations < ~0.012).
- Best absolute correlation: `Queue_Time_mins` ≈ 0.01008.

Models and exact results (from Model_Training_Improved.ipynb and dataset_analysis_report.md)
------------------------------------------------------------------------------------------
- Baseline (predict mean):
  - RMSE: 10.1202 kW
  - MAE: 8.0675 kW
  - R²: ≈ 0.0

- LSTM (Improved deep LSTM):
  - RMSE: 10.1331 kW
  - MAE: 8.0832 kW
  - R²: -0.0026

- XGBoost (improved hyperparameters):
  - RMSE: 9.9908 kW
  - MAE: 7.9722 kW
  - R²: 0.0254

- Random Forest (improved hyperparameters):
  - RMSE: 9.9253 kW
  - MAE: 7.9145 kW
  - R²: 0.0381

- Linear Regression (best model reported):
  - RMSE: 9.8997 kW
  - MAE: 7.8921 kW
  - R²: 0.0431 (≈ 4.3% variance explained)

- Improvement over baseline: ≈ 2.18% RMSE improvement (Linear Regression vs baseline)

Interpretation & recommendations
--------------------------------
- Predictive performance is low: best R² ≈ 0.0431. This indicates most variance in charging load is unexplained by available features.
- Likely causes identified in analysis:
  - Very weak linear correlations between features and target
  - High target variability and possible randomness/noise
  - Missing critical predictive features (charging-event metadata, user behavior, pricing, events)
  - Limited data diversity (notes in analysis mention single Vehicle_ID / single Charging_Station_ID in portions of data)
  - Possible synthetic / generated dataset characteristics

Recommendations included in repository (summary):
- Verify whether the dataset is real or synthetic and review data collection methods.
- Acquire richer features (charging event timestamps, user-level info, pricing, grid load, holidays/events).
- Consider reframing the problem (e.g., classification for high/low congestion or aggregated forecasts) if exact kW prediction is infeasible with current data.

How to run
----------
1. Clone the repository:
   git clone https://github.com/anasjameel300/MLPA-Project.git

2. Create and activate a Python environment (example):
   python -m venv .venv
   source .venv/bin/activate   # macOS / Linux
   .\.venv\Scripts\activate  # Windows

3. Install dependencies:
   pip install -r requirements.txt

4. Place the dataset at `dataset/ev_charging_dataset_features.csv` or update notebook paths.

5. Launch Jupyter and run notebooks in this order:
   - EV_Charging_Data_Preprocessing.ipynb
   - Model_Training_Improved.ipynb
   - (Optional) Model_Training.ipynb

Notes on reproducibility
------------------------
- Model_Training_Improved.ipynb uses an 80/20 sequential (time-series) split and MinMax scaling.
- LSTM configuration: 24 timesteps, architecture [128, 64, 32], early stopping (patience=15).
- XGBoost params: n_estimators=200, max_depth=8, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, random_state=42.
- RandomForest params: n_estimators=200, max_depth=15, min_samples_split=5, min_samples_leaf=2, random_state=42.

Files of interest
-----------------
- Model_Training_Improved.ipynb — run this to reproduce experiments and metrics above.
- dataset_analysis_report.md — detailed diagnosis and recommendations.
- correlation_results.csv, correlation_matrix_heatmap.png — correlation outputs.
- linear_regression_model_improved.pkl — pickled improved linear model for quick inference.

License & contribution
----------------------
- No LICENSE file detected. Add a license if you want others to reuse the code (e.g., MIT).
- Contributions: fork → create branch → PR. Consider adding CONTRIBUTING.md for guidelines.

Contact
-------
Maintained by @anasjameel300 (https://github.com/anasjameel300). Add your email in the README or repo settings if you want contact info included.
