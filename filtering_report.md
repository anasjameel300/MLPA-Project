# Dataset Filtering Report

## Summary

This report documents the dataset filtering process based on correlation analysis and feature selection recommendations.

## Original Dataset

- **Rows**: 64,945
- **Columns**: 51 (after preprocessing)
- **Source**: `dataset/ev_charging_dataset_preprocessed.csv`

## Filtering Criteria

### Columns Excluded (11 columns)

1. **Identifiers** (not predictive):
   - `Vehicle_ID` - Single value (106) for all rows
   - `Charging_Station_ID` - Single value (1) for all rows

2. **Location Coordinates** (very weak correlation, not predictive):
   - `Current_Latitude` - Correlation: 0.0026
   - `Current_Longitude` - Correlation: 0.0033
   - `Destination_Latitude` - Correlation: 0.0023
   - `Destination_Longitude` - Correlation: 0.0044

3. **Very Weak Correlation Features** (correlation < 0.001):
   - `Battery_Capacity_kWh` - Correlation: 0.0005
   - `Traffic_Data` - Correlation: -0.0009
   - `Fleet_Size` - Correlation: 0.0003
   - `Temperature_C` - Correlation: -0.0003

4. **Redundant Features**:
   - `Session_Start_Hour` - Redundant with `Hour` (extracted from Date_Time)

### Columns Kept (38 columns)

#### 1. Target Variable (1 column)
- `Charging_Load_kW` - The variable we want to predict

#### 2. Top Correlated Features (7 columns)
- `Queue_Time_mins` - Correlation: 0.0101 (highest positive)
- `Charging_Rate_kW` - Correlation: 0.0060
- `Precipitation_mm` - Correlation: -0.0074
- `Fleet_Schedule` - Correlation: 0.0056
- `Station_Capacity_EV` - Correlation: -0.0050
- `State_of_Charge_%` - Correlation: -0.0047
- `Wind_Speed_m/s` - Correlation: -0.0046

#### 3. Moderate Correlation Features (6 columns)
- `Energy_Consumption_Rate_kWh/km` - Correlation: -0.0039
- `Distance_to_Destination_km` - Correlation: -0.0038
- `Charging_Preferences` - Correlation: -0.0033
- `Year` - Correlation: -0.0031
- `Time_Spent_Charging_mins` - Correlation: -0.0030
- `Energy_Drawn_kWh` - Correlation: 0.0019

#### 4. Temporal Features (9 columns)
- `Hour` - Hour of day (0-23)
- `Day` - Day of month (1-31)
- `Month` - Month of year (1-12)
- `Year` - Year (2017-2024)
- `Weekday` - Day of week (0-6)
- `DayOfYear` - Day of year (1-365/366)
- `WeekOfYear` - Week of year (1-52)
- `IsWeekend` - Is weekend? (0 or 1)
- `Season` - Season (1-4)

**Note**: Despite weak linear correlation, temporal features are crucial for time series models as they capture cyclical patterns (daily, weekly, seasonal cycles).

#### 5. Cyclical Encodings (8 columns)
- `Hour_sin`, `Hour_cos` - Cyclical encoding of Hour
- `Weekday_sin`, `Weekday_cos` - Cyclical encoding of Weekday
- `Month_sin`, `Month_cos` - Cyclical encoding of Month
- `DayOfYear_sin`, `DayOfYear_cos` - Cyclical encoding of DayOfYear

**Note**: Cyclical encodings help models understand that time features are cyclical (hour 23 is close to hour 0, not far away).

#### 6. Categorical Encodings (7 columns)
- `Weather_Clear`, `Weather_Cloudy`, `Weather_Rain`, `Weather_Storm` - Weather conditions (one-hot encoded)
- `Road_Average`, `Road_Good`, `Road_Poor` - Road conditions (one-hot encoded)

#### 7. Reference Column (1 column)
- `Date_Time` - Kept for reference but not used as a feature (all temporal features already extracted)

## Filtered Dataset

### Features Dataset (for modeling)
- **File**: `dataset/ev_charging_dataset_features.csv`
- **Shape**: (64,945, 37)
- **Features**: 36 columns
- **Target**: 1 column (`Charging_Load_kW`)
- **Use**: Model training
- **Note**: Date_Time is excluded (all temporal features already extracted)

## Feature Breakdown

### For Model Training (36 features):

1. **Top Correlated Features**: 7 features
2. **Moderate Correlation Features**: 6 features
3. **Temporal Features**: 9 features
4. **Cyclical Encodings**: 8 features
5. **Categorical Encodings**: 7 features

**Total**: 36 features + 1 target = 37 columns

## Rationale for Feature Selection

### Why Exclude Weak Correlation Features?
- Features with correlation < 0.001 show minimal linear relationship with the target
- These features are unlikely to contribute to model performance
- Removing them reduces dimensionality and potential noise

### Why Keep Temporal Features Despite Weak Correlation?
- **Correlation measures LINEAR relationships only**
- Temporal features create **CYCLICAL patterns** (daily, weekly, seasonal cycles)
- Time series models (LSTM, XGBoost) can learn cyclical patterns even with weak linear correlation
- Real-world patterns: "8 AM Monday" is different from "8 AM Sunday"
- Temporal features capture meaningful patterns that correlation doesn't detect

### Why Keep Cyclical Encodings?
- Raw temporal features (Hour, Weekday, Month) are integers that don't capture cyclical nature
- Cyclical encodings (sin/cos) help models understand that hour 23 is close to hour 0
- Models perform better with cyclical encodings for time series data

## Next Steps

1. **Load the filtered dataset** for model training:
   ```python
   import pandas as pd
   data = pd.read_csv('dataset/ev_charging_dataset_features.csv')
   X = data.drop('Charging_Load_kW', axis=1)
   y = data['Charging_Load_kW']
   ```

2. **Train multiple models**:
   - LSTM (for time series patterns)
   - XGBoost (for feature interactions)
   - Random Forest (baseline)
   - Linear Regression (baseline)

3. **Compare model performance** using:
   - RMSE (Root Mean Squared Error)
   - MAE (Mean Absolute Error)
   - R² Score
   - MAPE (Mean Absolute Percentage Error)

## Files Generated

1. `dataset/ev_charging_dataset_features.csv` - Filtered dataset ready for modeling (36 features + 1 target)
2. `filter_dataset.py` - Script used for filtering
3. `filtering_report.md` - This report

