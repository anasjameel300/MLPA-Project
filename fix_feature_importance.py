import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.model_selection import GridSearchCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import time
import warnings
warnings.filterwarnings('ignore')

def fix_feature_importance_analysis():
    """Fixed feature importance analysis without data leakage"""
    
    print("=" * 80)
    print("🔧 FIXED FEATURE IMPORTANCE ANALYSIS")
    print("=" * 80)
    
    # Load the data
    print("1. Loading data...")
    X_train = pd.read_csv('dataset/cleaned_dataset/X_train.csv')
    X_val = pd.read_csv('dataset/cleaned_dataset/X_val.csv')
    X_test = pd.read_csv('dataset/cleaned_dataset/X_test.csv')
    y_train = pd.read_csv('dataset/cleaned_dataset/y_train.csv').values.ravel()
    y_val = pd.read_csv('dataset/cleaned_dataset/y_val.csv').values.ravel()
    y_test = pd.read_csv('dataset/cleaned_dataset/y_test.csv').values.ravel()
    
    print(f"   • Training data shape: {X_train.shape}")
    print(f"   • Target variable: Energy_Consumption_Rate_kWh/km")
    
    # Remove features that cause data leakage
    print("\n2. Removing data leakage features...")
    
    # Features to remove (derived from target variable)
    leakage_features = [
        'Distance_Efficiency',  # 1 / Energy_Consumption_Rate_kWh/km
        'Charging_Efficiency',  # Energy_Drawn_kWh / Time_Spent_Charging_mins (might be correlated)
    ]
    
    # Remove leakage features
    X_train_clean = X_train.drop(columns=leakage_features, errors='ignore')
    X_val_clean = X_val.drop(columns=leakage_features, errors='ignore')
    X_test_clean = X_test.drop(columns=leakage_features, errors='ignore')
    
    print(f"   • Removed features: {leakage_features}")
    print(f"   • Clean training data shape: {X_train_clean.shape}")
    
    # Also remove constant features
    constant_features = []
    for col in X_train_clean.columns:
        if X_train_clean[col].nunique() <= 1:
            constant_features.append(col)
    
    if constant_features:
        X_train_clean = X_train_clean.drop(columns=constant_features)
        X_val_clean = X_val_clean.drop(columns=constant_features)
        X_test_clean = X_test_clean.drop(columns=constant_features)
        print(f"   • Removed constant features: {constant_features}")
    
    print(f"   • Final feature count: {X_train_clean.shape[1]}")
    
    # Show remaining features
    print(f"\n3. Remaining features:")
    for i, col in enumerate(X_train_clean.columns, 1):
        print(f"   {i:2d}. {col}")
    
    # Train Random Forest with hyperparameter tuning
    print(f"\n4. Training Random Forest...")
    
    # Define parameter grid
    param_grid = {
        'n_estimators': [100, 200, 300],
        'max_depth': [None, 5, 10],
        'min_samples_split': [2, 5, 10]
    }
    
    print(f"   • Testing {len(param_grid['n_estimators']) * len(param_grid['max_depth']) * len(param_grid['min_samples_split'])} parameter combinations...")
    
    # Grid search
    grid_search = GridSearchCV(
        estimator=RandomForestRegressor(random_state=42),
        param_grid=param_grid,
        cv=3,
        n_jobs=-1,
        scoring='r2',
        verbose=1
    )
    
    grid_search.fit(X_train_clean, y_train)
    
    # Get best model
    best_rf = grid_search.best_estimator_
    
    print(f"\n✅ BEST PARAMETERS:")
    print(f"   • n_estimators: {grid_search.best_params_['n_estimators']}")
    print(f"   • max_depth: {grid_search.best_params_['max_depth']}")
    print(f"   • min_samples_split: {grid_search.best_params_['min_samples_split']}")
    print(f"   • Best CV Score (R²): {grid_search.best_score_:.4f}")
    
    # Evaluate model performance
    print(f"\n5. Evaluating model performance...")
    
    # Make predictions
    y_train_pred = best_rf.predict(X_train_clean)
    y_val_pred = best_rf.predict(X_val_clean)
    y_test_pred = best_rf.predict(X_test_clean)
    
    # Calculate metrics
    train_r2 = r2_score(y_train, y_train_pred)
    val_r2 = r2_score(y_val, y_val_pred)
    test_r2 = r2_score(y_test, y_test_pred)
    
    train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
    val_rmse = np.sqrt(mean_squared_error(y_val, y_val_pred))
    test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))
    
    print(f"\n📈 MODEL PERFORMANCE:")
    print(f"{'Dataset':<12} {'R² Score':<10} {'RMSE':<10}")
    print("-" * 35)
    print(f"{'Training':<12} {train_r2:<10.4f} {train_rmse:<10.4f}")
    print(f"{'Validation':<12} {val_r2:<10.4f} {val_rmse:<10.4f}")
    print(f"{'Test':<12} {test_r2:<10.4f} {test_rmse:<10.4f}")
    
    # Analyze feature importance
    print(f"\n6. Analyzing feature importance...")
    
    importances = best_rf.feature_importances_
    feature_names = X_train_clean.columns
    
    # Create importance DataFrame
    importance_df = pd.DataFrame({
        'Feature': feature_names,
        'Importance': importances
    }).sort_values('Importance', ascending=False)
    
    print(f"\n🎯 TOP 15 MOST IMPORTANT FEATURES:")
    print("-" * 60)
    for i, (_, row) in enumerate(importance_df.head(15).iterrows(), 1):
        print(f"{i:2d}. {row['Feature']:<35} {row['Importance']:.4f}")
    
    # Check importance distribution
    print(f"\n📊 IMPORTANCE DISTRIBUTION:")
    print(f"   • Total features: {len(importance_df)}")
    print(f"   • Non-zero importance: {(importance_df['Importance'] > 1e-6).sum()}")
    print(f"   • Max importance: {importance_df['Importance'].max():.4f}")
    print(f"   • Min importance: {importance_df['Importance'].min():.4f}")
    print(f"   • Mean importance: {importance_df['Importance'].mean():.4f}")
    
    # Create visualizations
    print(f"\n7. Creating visualizations...")
    
    # Set up plotting
    plt.rcParams['figure.figsize'] = (12, 8)
    plt.rcParams['font.size'] = 10
    
    # Create comprehensive visualization
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(20, 12))
    
    # Plot 1: Top 20 features
    top_20 = importance_df.head(20)
    bars1 = ax1.barh(range(len(top_20)), top_20['Importance'], color='skyblue', alpha=0.7)
    ax1.set_yticks(range(len(top_20)))
    ax1.set_yticklabels(top_20['Feature'], fontsize=9)
    ax1.set_xlabel('Feature Importance', fontsize=12, fontweight='bold')
    ax1.set_title('Top 20 Most Important Features (Fixed)', fontsize=14, fontweight='bold')
    ax1.grid(axis='x', alpha=0.3)
    
    # Add value labels
    for i, bar in enumerate(bars1):
        width = bar.get_width()
        ax1.text(width + width*0.01, bar.get_y() + bar.get_height()/2, 
                f'{width:.3f}', ha='left', va='center', fontsize=8)
    
    # Plot 2: Importance distribution
    ax2.hist(importance_df['Importance'], bins=20, color='lightcoral', alpha=0.7, edgecolor='black')
    ax2.set_xlabel('Feature Importance', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Number of Features', fontsize=12, fontweight='bold')
    ax2.set_title('Distribution of Feature Importances', fontsize=14, fontweight='bold')
    ax2.grid(alpha=0.3)
    
    # Plot 3: Model performance
    datasets = ['Training', 'Validation', 'Test']
    r2_scores = [train_r2, val_r2, test_r2]
    bars3 = ax3.bar(datasets, r2_scores, color=['lightgreen', 'orange', 'lightcoral'])
    ax3.set_ylabel('R² Score', fontsize=12, fontweight='bold')
    ax3.set_title('Model Performance Across Datasets', fontsize=14, fontweight='bold')
    ax3.set_ylim(0, 1)
    ax3.grid(axis='y', alpha=0.3)
    
    # Add value labels
    for bar, val in zip(bars3, r2_scores):
        height = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                f'{val:.3f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    # Plot 4: Prediction vs Actual
    ax4.scatter(y_test, y_test_pred, alpha=0.6, color='blue', s=20)
    ax4.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
    ax4.set_xlabel('Actual Energy Consumption Rate (kWh/km)', fontsize=12, fontweight='bold')
    ax4.set_ylabel('Predicted Energy Consumption Rate (kWh/km)', fontsize=12, fontweight='bold')
    ax4.set_title('Prediction vs Actual (Test Set)', fontsize=14, fontweight='bold')
    ax4.grid(alpha=0.3)
    
    # Add R² score
    ax4.text(0.05, 0.95, f'R² = {test_r2:.3f}', transform=ax4.transAxes, 
            fontsize=12, fontweight='bold', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    plt.tight_layout()
    plt.savefig('fixed_feature_importance_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Generate insights
    print(f"\n" + "="*80)
    print("🎯 BUSINESS INSIGHTS & RECOMMENDATIONS")
    print("="*80)
    
    # Top 5 features
    top_5 = importance_df.head(5)
    print(f"\n🔝 TOP 5 MOST CRITICAL FACTORS:")
    print("-" * 50)
    for i, (_, row) in enumerate(top_5.iterrows(), 1):
        print(f"{i}. {row['Feature']:<35} (Importance: {row['Importance']:.4f})")
    
    # Performance assessment
    print(f"\n📊 MODEL PERFORMANCE ASSESSMENT:")
    if test_r2 > 0.8:
        print("✅ EXCELLENT: Model explains >80% of energy consumption variance")
    elif test_r2 > 0.7:
        print("✅ GOOD: Model explains >70% of energy consumption variance")
    elif test_r2 > 0.6:
        print("⚠️  MODERATE: Model explains >60% of energy consumption variance")
    else:
        print("❌ POOR: Model needs improvement")
    
    print(f"   • R² Score: {test_r2:.4f}")
    print(f"   • RMSE: {test_rmse:.4f} kWh/km")
    
    # Category analysis
    print(f"\n💡 FEATURE CATEGORY INSIGHTS:")
    
    # Battery features
    battery_features = [f for f in importance_df['Feature'] if 'Battery' in f or 'State_of_Charge' in f]
    if battery_features:
        battery_importance = importance_df[importance_df['Feature'].isin(battery_features)]['Importance'].mean()
        print(f"   🔋 Battery factors: {battery_importance:.4f} average importance")
    
    # Environmental features
    env_features = [f for f in importance_df['Feature'] if any(x in f for x in ['Temperature', 'Wind', 'Precipitation', 'Weather', 'Environmental'])]
    if env_features:
        env_importance = importance_df[importance_df['Feature'].isin(env_features)]['Importance'].mean()
        print(f"   🌡️  Environmental factors: {env_importance:.4f} average importance")
    
    # Time features
    time_features = [f for f in importance_df['Feature'] if any(x in f for x in ['Hour', 'Day', 'Month', 'Season', 'Time_of_Day'])]
    if time_features:
        time_importance = importance_df[importance_df['Feature'].isin(time_features)]['Importance'].mean()
        print(f"   ⏰ Time factors: {time_importance:.4f} average importance")
    
    # Location features
    location_features = [f for f in importance_df['Feature'] if any(x in f for x in ['Latitude', 'Longitude', 'Distance'])]
    if location_features:
        location_importance = importance_df[importance_df['Feature'].isin(location_features)]['Importance'].mean()
        print(f"   📍 Location factors: {location_importance:.4f} average importance")
    
    # Save results
    print(f"\n💾 SAVING RESULTS...")
    importance_df.to_csv('fixed_feature_importance_results.csv', index=False)
    print(f"   • fixed_feature_importance_results.csv saved")
    print(f"   • fixed_feature_importance_analysis.png saved")
    
    print(f"\n" + "="*80)
    print("✅ FIXED FEATURE IMPORTANCE ANALYSIS COMPLETED!")
    print("="*80)
    print("The data leakage issue has been resolved!")
    print("Now you have realistic feature importance scores.")

if __name__ == "__main__":
    fix_feature_importance_analysis()
