import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
import warnings
warnings.filterwarnings('ignore')

def clean_and_prepare_data():
    """
    Comprehensive data cleaning and preparation for EV charging dataset
    """
    print("Loading EV Charging Dataset...")
    df = pd.read_csv('dataset/ev_charging_dataset.csv')
    
    print(f"Original dataset shape: {df.shape}")
    print(f"Missing values: {df.isnull().sum().sum()}")
    
    # Create a copy for processing
    df_clean = df.copy()
    
    # 1. DATETIME FEATURE ENGINEERING
    print("\n1. Creating DateTime features...")
    df_clean['Date_Time'] = pd.to_datetime(df_clean['Date_Time'])
    
    # Extract time features
    df_clean['Year'] = df_clean['Date_Time'].dt.year
    df_clean['Month'] = df_clean['Date_Time'].dt.month
    df_clean['Day'] = df_clean['Date_Time'].dt.day
    df_clean['Hour'] = df_clean['Date_Time'].dt.hour
    df_clean['Day_of_Week'] = df_clean['Date_Time'].dt.dayofweek  # 0=Monday, 6=Sunday
    df_clean['Day_of_Year'] = df_clean['Date_Time'].dt.dayofyear
    
    # Create derived time features
    df_clean['Is_Weekend'] = (df_clean['Day_of_Week'] >= 5).astype(int)
    
    # Time of day categories
    def get_time_of_day(hour):
        if 6 <= hour < 12:
            return 'Morning'
        elif 12 <= hour < 18:
            return 'Afternoon'
        elif 18 <= hour < 24:
            return 'Evening'
        else:
            return 'Night'
    
    df_clean['Time_of_Day'] = df_clean['Hour'].apply(get_time_of_day)
    
    # Season based on month
    def get_season(month):
        if month in [12, 1, 2]:
            return 'Winter'
        elif month in [3, 4, 5]:
            return 'Spring'
        elif month in [6, 7, 8]:
            return 'Summer'
        else:
            return 'Fall'
    
    df_clean['Season'] = df_clean['Month'].apply(get_season)
    
    print("DateTime features created successfully!")
    
    # 2. CATEGORICAL VARIABLE ENCODING
    print("\n2. Encoding categorical variables...")
    
    # Road Conditions (ordinal encoding)
    road_conditions_map = {'Good': 0, 'Average': 1, 'Poor': 2}
    df_clean['Road_Conditions_encoded'] = df_clean['Road_Conditions'].map(road_conditions_map)
    
    # Weather Conditions (label encoding)
    le_weather = LabelEncoder()
    df_clean['Weather_Conditions_encoded'] = le_weather.fit_transform(df_clean['Weather_Conditions'])
    
    # Time of Day (label encoding)
    le_time = LabelEncoder()
    df_clean['Time_of_Day_encoded'] = le_time.fit_transform(df_clean['Time_of_Day'])
    
    # Season (label encoding)
    le_season = LabelEncoder()
    df_clean['Season_encoded'] = le_season.fit_transform(df_clean['Season'])
    
    print("Categorical variables encoded successfully!")
    
    # 3. FEATURE ENGINEERING
    print("\n3. Creating engineered features...")
    
    # Energy efficiency features
    df_clean['Battery_Efficiency'] = df_clean['State_of_Charge_%'] / df_clean['Battery_Capacity_kWh']
    df_clean['Charging_Efficiency'] = df_clean['Energy_Drawn_kWh'] / (df_clean['Time_Spent_Charging_mins'] + 1e-6)  # Add small value to avoid division by zero
    df_clean['Station_Utilization'] = df_clean['Charging_Load_kW'] / (df_clean['Station_Capacity_EV'] + 1e-6)
    
    # Distance-based features
    df_clean['Distance_Efficiency'] = 1 / (df_clean['Energy_Consumption_Rate_kWh/km'] + 1e-6)
    
    # Environmental impact score (higher is worse for efficiency)
    df_clean['Environmental_Impact'] = (
        df_clean['Temperature_C'].abs() * 0.1 +  # Temperature deviation from optimal
        df_clean['Wind_Speed_m/s'] * 0.2 +        # Wind resistance
        df_clean['Precipitation_mm'] * 0.3 +      # Rain impact
        (df_clean['Road_Conditions_encoded'] * 0.2)  # Road condition impact
    )
    
    print("Engineered features created successfully!")
    
    # 4. DATA VALIDATION
    print("\n4. Validating data quality...")
    
    # Check for unrealistic values
    validation_issues = []
    
    # Energy consumption rate should be reasonable (0.1-0.5 kWh/km typical)
    invalid_energy = df_clean[(df_clean['Energy_Consumption_Rate_kWh/km'] < 0.05) | 
                             (df_clean['Energy_Consumption_Rate_kWh/km'] > 1.0)]
    if len(invalid_energy) > 0:
        validation_issues.append(f"Energy consumption rate outliers: {len(invalid_energy)} records")
    
    # State of charge should be 0-100%
    invalid_soc = df_clean[(df_clean['State_of_Charge_%'] < 0) | 
                          (df_clean['State_of_Charge_%'] > 100)]
    if len(invalid_soc) > 0:
        validation_issues.append(f"State of charge outliers: {len(invalid_soc)} records")
    
    # Temperature should be reasonable (-50 to 50°C)
    invalid_temp = df_clean[(df_clean['Temperature_C'] < -50) | 
                           (df_clean['Temperature_C'] > 50)]
    if len(invalid_temp) > 0:
        validation_issues.append(f"Temperature outliers: {len(invalid_temp)} records")
    
    if validation_issues:
        print("Data validation issues found:")
        for issue in validation_issues:
            print(f"  - {issue}")
    else:
        print("Data validation passed - no major issues found!")
    
    # 5. PREPARE FEATURES FOR MODELING
    print("\n5. Preparing features for modeling...")
    
    # Define feature columns for the model
    feature_columns = [
        # Original numerical features
        'Battery_Capacity_kWh', 'State_of_Charge_%', 'Current_Latitude', 'Current_Longitude',
        'Destination_Latitude', 'Destination_Longitude', 'Distance_to_Destination_km',
        'Traffic_Data', 'Charging_Station_ID', 'Charging_Rate_kW', 'Queue_Time_mins',
        'Station_Capacity_EV', 'Time_Spent_Charging_mins', 'Energy_Drawn_kWh',
        'Session_Start_Hour', 'Fleet_Size', 'Fleet_Schedule', 'Temperature_C',
        'Wind_Speed_m/s', 'Precipitation_mm', 'Weekday', 'Charging_Preferences',
        'Charging_Load_kW',
        
        # DateTime features
        'Year', 'Month', 'Day', 'Hour', 'Day_of_Week', 'Day_of_Year', 'Is_Weekend',
        
        # Encoded categorical features
        'Road_Conditions_encoded', 'Weather_Conditions_encoded', 'Time_of_Day_encoded', 'Season_encoded',
        
        # Engineered features
        'Battery_Efficiency', 'Charging_Efficiency', 'Station_Utilization', 
        'Distance_Efficiency', 'Environmental_Impact'
    ]
    
    # Create feature matrix and target
    X = df_clean[feature_columns]
    y = df_clean['Energy_Consumption_Rate_kWh/km']  # Our target variable
    
    print(f"Feature matrix shape: {X.shape}")
    print(f"Target variable shape: {y.shape}")
    
    # 6. DATA SPLITTING
    print("\n6. Splitting data into train/validation/test sets...")
    
    # First split: 70% train, 30% temp (for validation + test)
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=None
    )
    
    # Second split: 15% validation, 15% test from the 30%
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=42
    )
    
    print(f"Training set: {X_train.shape[0]} samples ({X_train.shape[0]/len(X)*100:.1f}%)")
    print(f"Validation set: {X_val.shape[0]} samples ({X_val.shape[0]/len(X)*100:.1f}%)")
    print(f"Test set: {X_test.shape[0]} samples ({X_test.shape[0]/len(X)*100:.1f}%)")
    
    # 7. FEATURE SCALING (Optional - for some models)
    print("\n7. Scaling features...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)
    
    # 8. SAVE PROCESSED DATA
    print("\n8. Saving processed data...")
    
    # Save as CSV files
    pd.DataFrame(X_train, columns=feature_columns).to_csv('X_train.csv', index=False)
    pd.DataFrame(X_val, columns=feature_columns).to_csv('X_val.csv', index=False)
    pd.DataFrame(X_test, columns=feature_columns).to_csv('X_test.csv', index=False)
    
    y_train.to_csv('y_train.csv', index=False)
    y_val.to_csv('y_val.csv', index=False)
    y_test.to_csv('y_test.csv', index=False)
    
    # Save scaled versions
    pd.DataFrame(X_train_scaled, columns=feature_columns).to_csv('X_train_scaled.csv', index=False)
    pd.DataFrame(X_val_scaled, columns=feature_columns).to_csv('X_val_scaled.csv', index=False)
    pd.DataFrame(X_test_scaled, columns=feature_columns).to_csv('X_test_scaled.csv', index=False)
    
    # Save the full cleaned dataset
    df_clean.to_csv('ev_charging_cleaned.csv', index=False)
    
    print("Data saved successfully!")
    
    # 9. SUMMARY REPORT
    print("\n" + "="*50)
    print("DATA CLEANING SUMMARY REPORT")
    print("="*50)
    print(f"Original dataset: {df.shape[0]} rows, {df.shape[1]} columns")
    print(f"Cleaned dataset: {df_clean.shape[0]} rows, {df_clean.shape[1]} columns")
    print(f"New features created: {df_clean.shape[1] - df.shape[1]}")
    print(f"Missing values: {df_clean.isnull().sum().sum()}")
    print(f"Target variable: Energy_Consumption_Rate_kWh/km")
    print(f"Feature count: {len(feature_columns)}")
    print("\nFiles created:")
    print("- ev_charging_cleaned.csv (full cleaned dataset)")
    print("- X_train.csv, X_val.csv, X_test.csv (feature sets)")
    print("- y_train.csv, y_val.csv, y_test.csv (target sets)")
    print("- X_train_scaled.csv, X_val_scaled.csv, X_test_scaled.csv (scaled features)")
    print("\nReady for model training!")
    
    return {
        'X_train': X_train, 'X_val': X_val, 'X_test': X_test,
        'y_train': y_train, 'y_val': y_val, 'y_test': y_test,
        'X_train_scaled': X_train_scaled, 'X_val_scaled': X_val_scaled, 'X_test_scaled': X_test_scaled,
        'feature_columns': feature_columns,
        'scaler': scaler,
        'df_clean': df_clean
    }

if __name__ == "__main__":
    # Run the data cleaning process
    data = clean_and_prepare_data()
    
    # Display some basic statistics
    print("\n" + "="*50)
    print("TARGET VARIABLE STATISTICS")
    print("="*50)
    print(f"Mean Energy Consumption Rate: {data['y_train'].mean():.4f} kWh/km")
    print(f"Std Energy Consumption Rate: {data['y_train'].std():.4f} kWh/km")
    print(f"Min Energy Consumption Rate: {data['y_train'].min():.4f} kWh/km")
    print(f"Max Energy Consumption Rate: {data['y_train'].max():.4f} kWh/km")
    
    print("\nData cleaning completed successfully!")
    print("You can now proceed with model training using the provided Random Forest code.")
