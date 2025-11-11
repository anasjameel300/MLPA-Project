"""
Dataset Filtering Script
This script filters the preprocessed dataset based on correlation analysis
and feature selection recommendations.
"""

import pandas as pd
import numpy as np

print("="*70)
print("DATASET FILTERING BASED ON CORRELATION ANALYSIS")
print("="*70)

# Load the preprocessed dataset
try:
    data = pd.read_csv('dataset/ev_charging_dataset_preprocessed.csv')
    print(f"\n[OK] Loaded preprocessed dataset: {data.shape}")
except FileNotFoundError:
    print("\n[ERROR] Preprocessed dataset not found!")
    print("Please run EV_Charging_Data_Preprocessing.ipynb first!")
    exit(1)

print(f"Original columns: {len(data.columns)}")
print(f"Original rows: {len(data)}")

# ============================================================================
# 1. COLUMNS TO EXCLUDE
# ============================================================================
print("\n" + "="*70)
print("STEP 1: IDENTIFYING COLUMNS TO EXCLUDE")
print("="*70)

# Columns to exclude (low correlation, not useful, or redundant)
exclude_columns = [
    # Identifiers (single value for all rows)
    'Vehicle_ID',
    'Charging_Station_ID',
    
    # Location coordinates (very weak correlation, not predictive)
    'Current_Latitude',
    'Current_Longitude',
    'Destination_Latitude',
    'Destination_Longitude',
    
    # Very weak correlation features
    'Battery_Capacity_kWh',  # Correlation: 0.0005
    'Traffic_Data',          # Correlation: -0.0009
    'Fleet_Size',            # Correlation: 0.0003
    'Temperature_C',         # Correlation: -0.0003
    'Session_Start_Hour',    # Redundant with Hour
    
    # Note: We keep Date_Time for reference but won't use it as a feature
    # (we already extracted all temporal features from it)
]

# Check which columns actually exist in the dataset
exclude_columns = [col for col in exclude_columns if col in data.columns]

print(f"\nColumns to exclude ({len(exclude_columns)}):")
for col in exclude_columns:
    print(f"  - {col}")

# ============================================================================
# 2. COLUMNS TO KEEP
# ============================================================================
print("\n" + "="*70)
print("STEP 2: IDENTIFYING COLUMNS TO KEEP")
print("="*70)

# Target variable (must keep)
target_column = 'Charging_Load_kW'

# Categories of features to keep
keep_categories = {
    'Top Correlated Features': [
        'Queue_Time_mins',           # Correlation: 0.0101 (highest positive)
        'Charging_Rate_kW',          # Correlation: 0.0060
        'Precipitation_mm',          # Correlation: -0.0074
        'Fleet_Schedule',            # Correlation: 0.0056
        'Station_Capacity_EV',       # Correlation: -0.0050
        'State_of_Charge_%',         # Correlation: -0.0047
        'Wind_Speed_m/s',            # Correlation: -0.0046
    ],
    
    'Moderate Correlation Features': [
        'Energy_Consumption_Rate_kWh/km',  # Correlation: -0.0039
        'Distance_to_Destination_km',      # Correlation: -0.0038
        'Charging_Preferences',            # Correlation: -0.0033
        'Year',                            # Correlation: -0.0031
        'Time_Spent_Charging_mins',        # Correlation: -0.0030
        'Energy_Drawn_kWh',                # Correlation: 0.0019
    ],
    
    'Temporal Features (Basic)': [
        'Hour',
        'Day',
        'Month',
        'Year',
        'Weekday',
        'DayOfYear',
        'WeekOfYear',
        'IsWeekend',
        'Season',
    ],
    
    'Cyclical Encodings': [
        'Hour_sin',
        'Hour_cos',
        'Weekday_sin',
        'Weekday_cos',
        'Month_sin',
        'Month_cos',
        'DayOfYear_sin',
        'DayOfYear_cos',
    ],
    
    'Categorical Encodings': [
        'Weather_Clear',
        'Weather_Cloudy',
        'Weather_Rain',
        'Weather_Storm',
        'Road_Average',
        'Road_Good',
        'Road_Poor',
    ],
    
    'Additional Features': [
        'IsWeekend',  # Already included in temporal, but important
    ],
    
    'Reference Columns': [
        'Date_Time',  # Keep for reference but won't use as feature
    ]
}

# Flatten the list and remove duplicates
keep_columns = []
for category, columns in keep_categories.items():
    for col in columns:
        if col not in keep_columns:
            keep_columns.append(col)

# Add target column
if target_column not in keep_columns:
    keep_columns.append(target_column)

# Filter to only columns that exist in the dataset
keep_columns = [col for col in keep_columns if col in data.columns]

print(f"\nColumns to keep ({len(keep_columns)}):")
print(f"\n  Target Variable:")
print(f"    - {target_column}")

print(f"\n  Feature Categories:")
for category, columns in keep_categories.items():
    existing_cols = [col for col in columns if col in data.columns and col != 'Date_Time']
    if existing_cols:
        print(f"\n    {category} ({len(existing_cols)} features):")
        for col in existing_cols:
            print(f"      - {col}")

# ============================================================================
# 3. CREATE FILTERED DATASET
# ============================================================================
print("\n" + "="*70)
print("STEP 3: CREATING FILTERED DATASET")
print("="*70)

# Create filtered dataset
filtered_data = data[keep_columns].copy()

print(f"\nFiltered dataset shape: {filtered_data.shape}")
print(f"  Rows: {filtered_data.shape[0]}")
print(f"  Columns: {filtered_data.shape[1]}")

# Show columns removed
removed_count = len(data.columns) - len(filtered_data.columns)
print(f"\nColumns removed: {removed_count}")
print(f"Columns kept: {len(filtered_data.columns)}")

# ============================================================================
# 4. SEPARATE FEATURES AND TARGET
# ============================================================================
print("\n" + "="*70)
print("STEP 4: SEPARATING FEATURES AND TARGET")
print("="*70)

# Remove Date_Time and target from features (for modeling)
feature_columns = [col for col in filtered_data.columns 
                   if col not in [target_column, 'Date_Time']]

print(f"\nFeature columns ({len(feature_columns)}):")
print("  (These will be used for model training)")

# Group features by category
feature_categories = {}
for category, columns in keep_categories.items():
    if category != 'Reference Columns':
        existing_cols = [col for col in columns if col in feature_columns]
        if existing_cols:
            feature_categories[category] = existing_cols

print(f"\nFeature breakdown:")
for category, cols in feature_categories.items():
    print(f"  {category}: {len(cols)} features")

# ============================================================================
# 5. SAVE FILTERED DATASET
# ============================================================================
print("\n" + "="*70)
print("STEP 5: SAVING FILTERED DATASET")
print("="*70)

# Save features dataset (for modeling - excludes Date_Time)
features_data = filtered_data[feature_columns + [target_column]]
features_file = 'dataset/ev_charging_dataset_features.csv'
features_data.to_csv(features_file, index=False)
print(f"\n[OK] Saved features dataset to: {features_file}")
print(f"  Shape: {features_data.shape}")
print(f"  Features: {len(feature_columns)}")
print(f"  Target: {target_column}")

# ============================================================================
# 6. SUMMARY REPORT
# ============================================================================
print("\n" + "="*70)
print("FILTERING SUMMARY")
print("="*70)

print(f"\nOriginal Dataset:")
print(f"  Rows: {data.shape[0]}")
print(f"  Columns: {data.shape[1]}")

print(f"\nFiltered Dataset:")
print(f"  Rows: {features_data.shape[0]}")
print(f"  Columns: {features_data.shape[1]}")
print(f"  Features: {len(feature_columns)}")
print(f"  Target: 1 ({target_column})")

print(f"\nColumns Removed: {len(data.columns) - len(features_data.columns)}")
print(f"Columns Kept: {len(features_data.columns)}")

print(f"\nFeature Categories:")
total_features = 0
for category, cols in feature_categories.items():
    print(f"  {category}: {len(cols)} features")
    total_features += len(cols)
print(f"\n  Total Features: {total_features}")

print("\n" + "="*70)
print("FILTERING COMPLETE!")
print("="*70)
print("\nNext steps:")
print("1. Use 'dataset/ev_charging_dataset_features.csv' for model training")
print("2. Your model will use", len(feature_columns), "features to predict", target_column)
print("="*70)

