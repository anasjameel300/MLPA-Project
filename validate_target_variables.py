import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import cross_val_score
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from scipy.stats import pearsonr, spearmanr
import warnings
warnings.filterwarnings('ignore')

def validate_target_variables():
    """Comprehensive validation of potential target variables for data sufficiency and predictability"""
    
    print("=" * 80)
    print("TARGET VARIABLE VALIDATION & SELECTION")
    print("=" * 80)
    
    # Load data
    print("1. Loading and preparing data...")
    df_clean = pd.read_csv('dataset/cleaned_dataset/ev_charging_cleaned.csv')
    
    print(f"   • Dataset shape: {df_clean.shape}")
    print(f"   • Total samples: {len(df_clean):,}")
    
    # Define potential target variables (excluding State_of_Charge_% which we know is problematic)
    potential_targets = [
        'Energy_Drawn_kWh',
        'Time_Spent_Charging_mins', 
        'Charging_Load_kW',
        'Energy_Consumption_Rate_kWh/km',
        'Queue_Time_mins',
        'Distance_to_Destination_km'
    ]
    
    # Features to exclude from prediction (these would cause data leakage)
    exclude_columns = [
        'Date_Time', 'Vehicle_ID',
        'Battery_Efficiency',  # Contains State_of_Charge_% directly
        'Distance_Efficiency',  # Contains Energy_Consumption_Rate
        'Environmental_Impact'  # Might contain target-related calculations
    ]
    
    # Get feature columns
    feature_columns = [col for col in df_clean.columns if col not in exclude_columns + potential_targets]
    X = df_clean[feature_columns]
    
    print(f"   • Available features: {len(feature_columns)}")
    print(f"   • Potential targets: {len(potential_targets)}")
    
    # Process features (handle categorical variables)
    print("\n2. Processing features...")
    X_processed = X.copy()
    categorical_columns = X_processed.select_dtypes(include=['object']).columns
    
    for col in categorical_columns:
        le = LabelEncoder()
        X_processed[col] = le.fit_transform(X_processed[col].astype(str))
    
    # Remove constant features
    constant_features = []
    for col in X_processed.columns:
        if X_processed[col].nunique() <= 1:
            constant_features.append(col)
    
    if constant_features:
        X_processed = X_processed.drop(columns=constant_features)
        print(f"   • Removed constant features: {len(constant_features)}")
    
    # Fill NaN values
    X_processed = X_processed.fillna(X_processed.mean())
    print(f"   • Final feature count: {X_processed.shape[1]}")
    
    # Analyze each potential target
    print(f"\n3. Analyzing potential target variables...")
    
    results = []
    
    for target in potential_targets:
        if target not in df_clean.columns:
            print(f"   • {target}: NOT FOUND in dataset")
            continue
            
        print(f"\n   Analyzing: {target}")
        y = df_clean[target]
        
        # Basic statistics
        n_samples = len(y)
        n_missing = y.isnull().sum()
        n_valid = n_samples - n_missing
        missing_pct = (n_missing / n_samples) * 100
        
        # Data quality metrics
        variance = y.var()
        std = y.std()
        mean = y.mean()
        median = y.median()
        min_val = y.min()
        max_val = y.max()
        range_val = max_val - min_val
        cv = std / mean if mean != 0 else 0  # Coefficient of variation
        
        # Check for sufficient variance (CV > 0.1 is good)
        sufficient_variance = cv > 0.1
        
        # Check for reasonable range (not too many zeros or constants)
        zero_pct = (y == 0).sum() / len(y) * 100
        constant_pct = (y == y.mode().iloc[0]).sum() / len(y) * 100 if len(y.mode()) > 0 else 0
        
        # Correlation analysis with features
        correlations = []
        for col in X_processed.columns:
            if X_processed[col].dtype in ['int64', 'float64']:
                pearson_corr, _ = pearsonr(X_processed[col], y)
                spearman_corr, _ = spearmanr(X_processed[col], y)
                max_corr = max(abs(pearson_corr), abs(spearman_corr))
                correlations.append(max_corr)
        
        max_correlation = max(correlations) if correlations else 0
        high_corr_features = sum(1 for c in correlations if c > 0.1)
        
        # Predictability test with simple models
        try:
            # Linear regression
            lr = LinearRegression()
            lr_scores = cross_val_score(lr, X_processed, y, cv=5, scoring='r2')
            lr_r2_mean = lr_scores.mean()
            lr_r2_std = lr_scores.std()
            
            # Random forest
            rf = RandomForestRegressor(n_estimators=50, random_state=42, n_jobs=-1)
            rf_scores = cross_val_score(rf, X_processed, y, cv=5, scoring='r2')
            rf_r2_mean = rf_scores.mean()
            rf_r2_std = rf_scores.std()
            
            # Best model performance
            best_r2 = max(lr_r2_mean, rf_r2_mean)
            best_model = "Linear" if lr_r2_mean > rf_r2_mean else "Random Forest"
            
        except Exception as e:
            lr_r2_mean = lr_r2_std = rf_r2_mean = rf_r2_std = best_r2 = 0
            best_model = "Error"
        
        # Overall assessment
        data_quality_score = 0
        if n_valid > 10000: data_quality_score += 2  # Sufficient data
        elif n_valid > 5000: data_quality_score += 1
        
        if missing_pct < 5: data_quality_score += 2  # Low missing data
        elif missing_pct < 15: data_quality_score += 1
        
        if sufficient_variance: data_quality_score += 2  # Good variance
        elif cv > 0.05: data_quality_score += 1
        
        if zero_pct < 20: data_quality_score += 1  # Not too many zeros
        if constant_pct < 50: data_quality_score += 1  # Not too constant
        
        if max_correlation > 0.3: data_quality_score += 3  # Strong correlations
        elif max_correlation > 0.1: data_quality_score += 2
        elif max_correlation > 0.05: data_quality_score += 1
        
        if best_r2 > 0.7: data_quality_score += 3  # High predictability
        elif best_r2 > 0.5: data_quality_score += 2
        elif best_r2 > 0.3: data_quality_score += 1
        
        # Store results
        results.append({
            'Target': target,
            'Samples': n_valid,
            'Missing_Pct': missing_pct,
            'Variance': variance,
            'CV': cv,
            'Range': range_val,
            'Zero_Pct': zero_pct,
            'Max_Correlation': max_correlation,
            'High_Corr_Features': high_corr_features,
            'LR_R2_Mean': lr_r2_mean,
            'RF_R2_Mean': rf_r2_mean,
            'Best_R2': best_r2,
            'Best_Model': best_model,
            'Data_Quality_Score': data_quality_score,
            'Sufficient_Variance': sufficient_variance
        })
        
        # Print summary
        print(f"      • Valid samples: {n_valid:,} ({100-missing_pct:.1f}%)")
        print(f"      • Variance: {variance:.2f} (CV: {cv:.3f})")
        print(f"      • Range: {min_val:.2f} - {max_val:.2f}")
        print(f"      • Max correlation: {max_correlation:.3f}")
        print(f"      • Features with corr > 0.1: {high_corr_features}")
        print(f"      • Best R²: {best_r2:.3f} ({best_model})")
        print(f"      • Data quality score: {data_quality_score}/12")
    
    # Create results DataFrame
    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values('Data_Quality_Score', ascending=False)
    
    print(f"\n" + "="*80)
    print("TARGET VARIABLE RANKING")
    print("="*80)
    
    print(f"\n{'Rank':<4} {'Target':<25} {'Samples':<8} {'CV':<6} {'Max_Corr':<8} {'Best_R²':<8} {'Score':<5} {'Status'}")
    print("-" * 80)
    
    for i, (_, row) in enumerate(results_df.iterrows(), 1):
        status = "EXCELLENT" if row['Data_Quality_Score'] >= 10 else \
                "GOOD" if row['Data_Quality_Score'] >= 7 else \
                "FAIR" if row['Data_Quality_Score'] >= 4 else "POOR"
        
        print(f"{i:<4} {row['Target']:<25} {row['Samples']:<8,} {row['CV']:<6.3f} {row['Max_Correlation']:<8.3f} {row['Best_R2']:<8.3f} {row['Data_Quality_Score']:<5} {status}")
    
    # Recommendations
    print(f"\n" + "="*80)
    print("RECOMMENDATIONS")
    print("="*80)
    
    best_target = results_df.iloc[0]
    print(f"\nBEST TARGET VARIABLE: {best_target['Target']}")
    print(f"   • Data Quality Score: {best_target['Data_Quality_Score']}/12")
    print(f"   • Expected R²: {best_target['Best_R2']:.3f}")
    print(f"   • Valid samples: {best_target['Samples']:,}")
    print(f"   • Coefficient of Variation: {best_target['CV']:.3f}")
    
    if best_target['Data_Quality_Score'] >= 10:
        print(f"\nEXCELLENT CHOICE: This target has high data quality and predictability")
    elif best_target['Data_Quality_Score'] >= 7:
        print(f"\nGOOD CHOICE: This target should work well for ML models")
    elif best_target['Data_Quality_Score'] >= 4:
        print(f"\nFAIR CHOICE: This target might work but may need feature engineering")
    else:
        print(f"\nPOOR CHOICE: This target may not be suitable for ML")
    
    # Create visualizations
    print(f"\n4. Creating validation visualizations...")
    
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
    
    # Plot 1: Data Quality Scores
    targets = results_df['Target']
    scores = results_df['Data_Quality_Score']
    colors = ['green' if s >= 10 else 'orange' if s >= 7 else 'red' for s in scores]
    
    bars1 = ax1.barh(range(len(targets)), scores, color=colors, alpha=0.7)
    ax1.set_yticks(range(len(targets)))
    ax1.set_yticklabels(targets, fontsize=10)
    ax1.set_xlabel('Data Quality Score (0-12)')
    ax1.set_title('Target Variable Data Quality Assessment')
    ax1.axvline(7, color='red', linestyle='--', alpha=0.7, label='Good threshold')
    ax1.legend()
    ax1.grid(axis='x', alpha=0.3)
    
    # Add value labels
    for i, bar in enumerate(bars1):
        width = bar.get_width()
        ax1.text(width + 0.1, bar.get_y() + bar.get_height()/2, 
                f'{width:.0f}', ha='left', va='center', fontsize=9)
    
    # Plot 2: Predictability (R² scores)
    r2_scores = results_df['Best_R2']
    bars2 = ax2.barh(range(len(targets)), r2_scores, color='skyblue', alpha=0.7)
    ax2.set_yticks(range(len(targets)))
    ax2.set_yticklabels(targets, fontsize=10)
    ax2.set_xlabel('Best R² Score')
    ax2.set_title('Target Variable Predictability')
    ax2.axvline(0.7, color='red', linestyle='--', alpha=0.7, label='Good threshold')
    ax2.legend()
    ax2.grid(axis='x', alpha=0.3)
    
    # Add value labels
    for i, bar in enumerate(bars2):
        width = bar.get_width()
        ax2.text(width + 0.01, bar.get_y() + bar.get_height()/2, 
                f'{width:.3f}', ha='left', va='center', fontsize=9)
    
    # Plot 3: Sample sizes
    sample_sizes = results_df['Samples']
    bars3 = ax3.barh(range(len(targets)), sample_sizes, color='lightcoral', alpha=0.7)
    ax3.set_yticks(range(len(targets)))
    ax3.set_yticklabels(targets, fontsize=10)
    ax3.set_xlabel('Number of Valid Samples')
    ax3.set_title('Data Availability')
    ax3.axvline(10000, color='red', linestyle='--', alpha=0.7, label='Good threshold')
    ax3.legend()
    ax3.grid(axis='x', alpha=0.3)
    
    # Add value labels
    for i, bar in enumerate(bars3):
        width = bar.get_width()
        ax3.text(width + width*0.01, bar.get_y() + bar.get_height()/2, 
                f'{width:,.0f}', ha='left', va='center', fontsize=9)
    
    # Plot 4: Coefficient of Variation
    cv_scores = results_df['CV']
    bars4 = ax4.barh(range(len(targets)), cv_scores, color='lightgreen', alpha=0.7)
    ax4.set_yticks(range(len(targets)))
    ax4.set_yticklabels(targets, fontsize=10)
    ax4.set_xlabel('Coefficient of Variation')
    ax4.set_title('Target Variable Variability')
    ax4.axvline(0.1, color='red', linestyle='--', alpha=0.7, label='Good threshold')
    ax4.legend()
    ax4.grid(axis='x', alpha=0.3)
    
    # Add value labels
    for i, bar in enumerate(bars4):
        width = bar.get_width()
        ax4.text(width + width*0.01, bar.get_y() + bar.get_height()/2, 
                f'{width:.3f}', ha='left', va='center', fontsize=9)
    
    plt.tight_layout()
    plt.savefig('target_variable_validation.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Save results
    results_df.to_csv('target_validation_results.csv', index=False)
    print(f"\n5. Saving results...")
    print(f"   • target_validation_results.csv saved")
    print(f"   • target_variable_validation.png saved")
    
    print(f"\n" + "="*80)
    print("NEXT STEPS")
    print("="*80)
    print(f"1. Use '{best_target['Target']}' as your target variable")
    print(f"2. Expected performance: R² = {best_target['Best_R2']:.3f}")
    print(f"3. You have {best_target['Samples']:,} valid samples for training")
    print(f"4. Proceed with feature engineering and model training")
    
    return best_target['Target'], results_df

if __name__ == "__main__":
    best_target, results_df = validate_target_variables()
