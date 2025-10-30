import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import time
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor

try:
	from xgboost import XGBRegressor
	has_xgb = True
except Exception:
	has_xgb = False


def _progress_bar(current: int, total: int, prefix: str = "") -> None:
	width = 40
	filled = int(width * (current / max(total, 1)))
	bar = "#" * filled + "-" * (width - filled)
	pct = (current / max(total, 1)) * 100
	print(f"\r{prefix} [{bar}] {pct:6.2f}%", end="")
	if current >= total:
		print()


def _print_metrics(name: str, y_true: np.ndarray, y_pred: np.ndarray) -> dict:
	r2 = r2_score(y_true, y_pred)
	rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
	mae = float(mean_absolute_error(y_true, y_pred))
	print(f"   {name:<10} R2={r2:8.4f}  RMSE={rmse:10.4f}  MAE={mae:10.4f}")
	return {"R2": r2, "RMSE": rmse, "MAE": mae}


def build_datasets():
	print("=" * 80)
	print("CHARGING_LOAD_KW BASELINE TRAINING (Full Feature Set)")
	print("=" * 80)

	print("1) Loading data...")
	df = pd.read_csv('dataset/cleaned_dataset/ev_charging_cleaned.csv')
	target = 'Charging_Load_kW'
	if target not in df.columns:
		raise ValueError(f"Target '{target}' not found in dataset")

	# Exclude leakage-prone engineered features and obvious identifiers
	exclude_columns = [
		'Date_Time', 'Vehicle_ID', target,
		'Battery_Efficiency',      # contains State_of_Charge_% logic
		'Distance_Efficiency',     # contains Energy_Consumption_Rate
		'Environmental_Impact'     # composite engineered metric
	]

	feature_columns = [c for c in df.columns if c not in exclude_columns]
	X = df[feature_columns].copy()
	y = df[target].copy()
	print(f"   • Samples: {len(df):,}")
	print(f"   • Features (raw): {len(feature_columns)}")

	print("\n2) Preprocessing...")
	# Encode categoricals
	categorical_cols = X.select_dtypes(include=['object']).columns.tolist()
	if categorical_cols:
		print(f"   • Encoding {len(categorical_cols)} categorical features")
		for i, col in enumerate(categorical_cols, start=1):
			_progress_bar(i - 1, len(categorical_cols), prefix="   Encoding")
			le = LabelEncoder()
			X[col] = le.fit_transform(X[col].astype(str))
			_progress_bar(i, len(categorical_cols), prefix="   Encoding")

	# Remove constant columns
	constant = [c for c in X.columns if X[c].nunique() <= 1]
	if constant:
		X = X.drop(columns=constant)
		print(f"   • Removed constant features: {constant}")
	print(f"   • Final feature count: {X.shape[1]}")

	# Train/Val/Test split 70/15/15
	X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.30, random_state=42)
	X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.50, random_state=42)
	print(f"\n3) Splits:")
	print(f"   • Train: {X_train.shape}")
	print(f"   • Val:   {X_val.shape}")
	print(f"   • Test:  {X_test.shape}")

	# Scalers for models that need it (linear, mlp)
	scaler = StandardScaler()
	X_train_scaled = scaler.fit_transform(X_train)
	X_val_scaled = scaler.transform(X_val)
	X_test_scaled = scaler.transform(X_test)

	return {
		"X_train": X_train,
		"X_val": X_val,
		"X_test": X_test,
		"y_train": y_train,
		"y_val": y_val,
		"y_test": y_test,
		"X_train_scaled": X_train_scaled,
		"X_val_scaled": X_val_scaled,
		"X_test_scaled": X_test_scaled,
		"feature_names": X.columns.tolist()
	}


def train_and_evaluate(datasets):
	results = []

	X_train = datasets["X_train"]
	X_val = datasets["X_val"]
	X_test = datasets["X_test"]
	y_train = datasets["y_train"]
	y_val = datasets["y_val"]
	y_test = datasets["y_test"]

	X_train_scaled = datasets["X_train_scaled"]
	X_val_scaled = datasets["X_val_scaled"]
	X_test_scaled = datasets["X_test_scaled"]

	print("\n4) Training models...")

	# Linear Regression
	print("\n• LinearRegression")
	start = time.time()
	lr = LinearRegression()
	lr.fit(X_train_scaled, y_train)
	train = _print_metrics("Train", y_train, lr.predict(X_train_scaled))
	val = _print_metrics("Val", y_val, lr.predict(X_val_scaled))
	test = _print_metrics("Test", y_test, lr.predict(X_test_scaled))
	results.append({"Model": "LinearRegression", **train, **{"Val_R2": val["R2"], "Test_R2": test["R2"], "FitTimeSec": time.time()-start}})

	# Random Forest
	print("\n• RandomForestRegressor")
	start = time.time()
	rf = RandomForestRegressor(n_estimators=300, max_depth=10, random_state=42, n_jobs=-1)
	rf.fit(X_train, y_train)
	train = _print_metrics("Train", y_train, rf.predict(X_train))
	val = _print_metrics("Val", y_val, rf.predict(X_val))
	test = _print_metrics("Test", y_test, rf.predict(X_test))
	results.append({"Model": "RandomForest", **train, **{"Val_R2": val["R2"], "Test_R2": test["R2"], "FitTimeSec": time.time()-start}})

	# XGBoost (optional)
	if has_xgb:
		print("\n• XGBRegressor")
		start = time.time()
		xgb = XGBRegressor(
			n_estimators=500,
			max_depth=8,
			learning_rate=0.05,
			subsample=0.9,
			colsample_bytree=0.9,
			random_state=42,
			n_jobs=-1,
			reg_lambda=1.0,
		)
		xgb.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
		train = _print_metrics("Train", y_train, xgb.predict(X_train))
		val = _print_metrics("Val", y_val, xgb.predict(X_val))
		test = _print_metrics("Test", y_test, xgb.predict(X_test))
		results.append({"Model": "XGBoost", **train, **{"Val_R2": val["R2"], "Test_R2": test["R2"], "FitTimeSec": time.time()-start}})
	else:
		print("\n• XGBRegressor (skipped - xgboost not installed)")

	# MLP Regressor (small)
	print("\n• MLPRegressor")
	start = time.time()
	mlp = MLPRegressor(hidden_layer_sizes=(128, 64), activation='relu', solver='adam',
					alpha=1e-4, learning_rate='adaptive', max_iter=300, random_state=42)
	mlp.fit(X_train_scaled, y_train)
	train = _print_metrics("Train", y_train, mlp.predict(X_train_scaled))
	val = _print_metrics("Val", y_val, mlp.predict(X_val_scaled))
	test = _print_metrics("Test", y_test, mlp.predict(X_test_scaled))
	results.append({"Model": "MLPRegressor", **train, **{"Val_R2": val["R2"], "Test_R2": test["R2"], "FitTimeSec": time.time()-start}})

	return pd.DataFrame(results)


def compare_and_plot(results_df: pd.DataFrame):
	print("\n5) Results summary:")
	print(results_df)
	results_df.to_csv('charging_load_model_results.csv', index=False)
	print("   • charging_load_model_results.csv saved")

	plt.figure(figsize=(10, 6))
	models = results_df['Model']
	test_r2 = results_df['Test_R2']
	bars = plt.bar(models, test_r2, color=['#7fc97f', '#fdc086', '#386cb0', '#f0027f'][:len(models)])
	plt.ylabel('Test R2')
	plt.ylim(0, 1)
	plt.title('Charging_Load_kW: Test R2 by Model')
	for bar, val in zip(bars, test_r2):
		plt.text(bar.get_x() + bar.get_width()/2., max(val, 0) + 0.02, f"{val:.3f}", ha='center')
	plt.grid(axis='y', alpha=0.3)
	plt.tight_layout()
	plt.savefig('charging_load_model_comparison.png', dpi=300, bbox_inches='tight')
	plt.show()
	print("   • charging_load_model_comparison.png saved")


def main():
	datasets = build_datasets()
	results_df = train_and_evaluate(datasets)
	compare_and_plot(results_df)


if __name__ == '__main__':
	main()
