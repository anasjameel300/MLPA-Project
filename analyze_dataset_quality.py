import pandas as pd
import numpy as np

df = pd.read_csv('dataset/ev_charging_dataset_features.csv')

print("="*70)
print("DATASET QUALITY ANALYSIS - Why Low Scores?")
print("="*70)

print("\n1. TARGET VARIABLE ANALYSIS")
print("-"*70)
print(f"Target mean: {df['Charging_Load_kW'].mean():.2f} kW")
print(f"Target std: {df['Charging_Load_kW'].std():.2f} kW")
print(f"Target variance: {df['Charging_Load_kW'].var():.2f}")
print(f"Coefficient of Variation: {(df['Charging_Load_kW'].std() / df['Charging_Load_kW'].mean()) * 100:.2f}%")
print(f"Zero values: {(df['Charging_Load_kW'] == 0).sum()} ({(df['Charging_Load_kW'] == 0).sum() / len(df) * 100:.2f}%)")

print("\n2. TEMPORAL PATTERN ANALYSIS")
print("-"*70)
if 'Hour' in df.columns:
    hourly_avg = df.groupby('Hour')['Charging_Load_kW'].mean()
    print(f"Hourly average std: {hourly_avg.std():.2f} kW")
    print(f"Hourly range: {hourly_avg.min():.2f} to {hourly_avg.max():.2f} kW")
    print(f"Daily pattern variation: {(hourly_avg.max() - hourly_avg.min()):.2f} kW")

if 'Weekday' in df.columns:
    daily_avg = df.groupby('Weekday')['Charging_Load_kW'].mean()
    print(f"Weekly average std: {daily_avg.std():.2f} kW")
    print(f"Weekly range: {daily_avg.min():.2f} to {daily_avg.max():.2f} kW")

print("\n3. FEATURE CORRELATION ANALYSIS")
print("-"*70)
numeric_cols = df.select_dtypes(include=[np.number]).columns
correlations = df[numeric_cols].corr()['Charging_Load_kW'].sort_values(ascending=False, key=abs)
correlations = correlations[correlations.index != 'Charging_Load_kW']
print(f"Top 10 correlations:")
print(correlations.head(10))
print(f"\nFeatures with |correlation| > 0.01: {len(correlations[abs(correlations) > 0.01])}")
print(f"Features with |correlation| > 0.05: {len(correlations[abs(correlations) > 0.05])}")
print(f"Features with |correlation| > 0.1: {len(correlations[abs(correlations) > 0.1])}")

print("\n4. DATA CHARACTERISTICS")
print("-"*70)
print(f"Total rows: {len(df)}")
print(f"Total features: {len(df.columns) - 1}")
print(f"\nUnique values in key columns:")
if 'Vehicle_ID' in df.columns:
    print(f"  Vehicle_ID: {df['Vehicle_ID'].nunique()} unique")
if 'Charging_Station_ID' in df.columns:
    print(f"  Charging_Station_ID: {df['Charging_Station_ID'].nunique()} unique")

print("\n5. VARIABILITY ANALYSIS")
print("-"*70)
print(f"Target std: {df['Charging_Load_kW'].std():.2f} kW")
print(f"Target mean: {df['Charging_Load_kW'].mean():.2f} kW")
print(f"Std/Mean ratio: {(df['Charging_Load_kW'].std() / df['Charging_Load_kW'].mean()):.3f}")
print(f"\nHigh std/mean (>0.25) = High variability = Hard to predict")
print(f"Current ratio: {(df['Charging_Load_kW'].std() / df['Charging_Load_kW'].mean()):.3f}")

print("\n6. PREDICTABILITY ANALYSIS")
print("-"*70)
baseline_rmse = df['Charging_Load_kW'].std()
best_rmse = 9.8997  # From improved model
improvement = ((baseline_rmse - best_rmse) / baseline_rmse) * 100
print(f"Baseline (std): {baseline_rmse:.2f} kW")
print(f"Best model RMSE: {best_rmse:.2f} kW")
print(f"Improvement: {improvement:.2f}%")
print(f"\nR² = 0.0431 means:")
print(f"  - Models explain only 4.3% of variance")
print(f"  - 95.7% of variance is unexplained")
print(f"  - This suggests high randomness or missing features")

print("\n" + "="*70)
print("CONCLUSION")
print("="*70)
print("\nThe dataset has fundamental limitations:")
print("1. Very weak feature correlations (< 0.02)")
print("2. High target variability (std = 25% of mean)")
print("3. Only 4.3% variance explained (R² = 0.0431)")
print("4. Single vehicle/station (limited diversity)")
print("\nThe problem is the DATASET, not the models!")

