import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import time
import warnings
warnings.filterwarnings('ignore')

# Set up plotting style
plt.style.use('default')
sns.set_palette("husl")

def print_progress(step, total_steps, message, duration=None):
    """Print progress with visual indicator"""
    progress = (step / total_steps) * 100
    bar_length = 30
    filled_length = int(bar_length * step // total_steps)
    bar = '█' * filled_length + '-' * (bar_length - filled_length)
    
    if duration:
        print(f'\r[{bar}] {progress:.1f}% - {message} (Completed in {duration:.1f}s)', end='', flush=True)
    else:
        print(f'\r[{bar}] {progress:.1f}% - {message}', end='', flush=True)
    
    if step == total_steps:
        print()  # New line when complete

def load_and_prepare_data():
    """Load the cleaned dataset and prepare for analysis"""
    print("=" * 80)
    print("🚀 STARTING FEATURE IMPORTANCE ANALYSIS")
    print("=" * 80)
    
    print_progress(1, 8, "Loading cleaned dataset...")
    start_time = time.time()
    
    # Load the cleaned dataset
    df_clean = pd.read_csv('ev_charging_cleaned.csv')
    
    # Load the pre-split data
    X_train = pd.read_csv('X_train.csv')
    X_val = pd.read_csv('X_val.csv')
    X_test = pd.read_csv('X_test.csv')
    y_train = pd.read_csv('y_train.csv').values.ravel()
    y_val = pd.read_csv('y_val.csv').values.ravel()
    y_test = pd.read_csv('y_test.csv').values.ravel()
    
    duration = time.time() - start_time
    print_progress(1, 8, "Dataset loaded successfully", duration)
    
    print_progress(2, 8, "Preparing data for analysis...")
    start_time = time.time()
    
    # Get feature names
    feature_names = X_train.columns.tolist()
    
    # Display dataset information
    print(f"\n📊 DATASET INFORMATION:")
    print(f"   • Training samples: {X_train.shape[0]:,}")
    print(f"   • Validation samples: {X_val.shape[0]:,}")
    print(f"   • Test samples: {X_test.shape[0]:,}")
    print(f"   • Number of features: {len(feature_names)}")
    print(f"   • Target variable: Energy_Consumption_Rate_kWh/km")
    
    duration = time.time() - start_time
    print_progress(2, 8, "Data preparation completed", duration)
    
    return X_train, X_val, X_test, y_train, y_val, y_test, feature_names, df_clean

def perform_hyperparameter_tuning(X_train, y_train):
    """Perform hyperparameter tuning using GridSearchCV"""
    print_progress(3, 8, "Starting hyperparameter tuning...")
    start_time = time.time()
    
    # Define parameter grid (same as your senior's code)
    param_grid = {
        'n_estimators': [100, 200, 300],
        'max_depth': [None, 5, 10],
        'min_samples_split': [2, 5, 10]
    }
    
    print(f"\n🔧 HYPERPARAMETER TUNING:")
    print(f"   • Testing {len(param_grid['n_estimators']) * len(param_grid['max_depth']) * len(param_grid['min_samples_split'])} combinations")
    print(f"   • Using 3-fold cross-validation")
    print(f"   • This may take a few minutes...")
    
    # Grid search for hyperparameter tuning
    grid_search = GridSearchCV(
        estimator=RandomForestRegressor(random_state=42),
        param_grid=param_grid,
        cv=3,
        n_jobs=-1,
        scoring='r2',
        verbose=1  # Show progress
    )
    
    grid_search.fit(X_train, y_train)
    
    duration = time.time() - start_time
    print_progress(3, 8, "Hyperparameter tuning completed", duration)
    
    print(f"\n✅ BEST PARAMETERS FOUND:")
    print(f"   • n_estimators: {grid_search.best_params_['n_estimators']}")
    print(f"   • max_depth: {grid_search.best_params_['max_depth']}")
    print(f"   • min_samples_split: {grid_search.best_params_['min_samples_split']}")
    print(f"   • Best CV Score (R²): {grid_search.best_score_:.4f}")
    print(f"   • Tuning time: {duration:.1f} seconds")
    
    return grid_search

def train_final_model(grid_search, X_train, y_train):
    """Train the final model with best parameters"""
    print_progress(4, 8, "Training final model with best parameters...")
    start_time = time.time()
    
    # Get the best model
    best_rf = grid_search.best_estimator_
    
    # Train on full training set
    best_rf.fit(X_train, y_train)
    
    duration = time.time() - start_time
    print_progress(4, 8, "Final model training completed", duration)
    
    return best_rf

def evaluate_model_performance(best_rf, X_train, X_val, X_test, y_train, y_val, y_test):
    """Evaluate model performance on all datasets"""
    print_progress(5, 8, "Evaluating model performance...")
    start_time = time.time()
    
    # Make predictions
    y_train_pred = best_rf.predict(X_train)
    y_val_pred = best_rf.predict(X_val)
    y_test_pred = best_rf.predict(X_test)
    
    # Calculate metrics
    train_r2 = r2_score(y_train, y_train_pred)
    val_r2 = r2_score(y_val, y_val_pred)
    test_r2 = r2_score(y_test, y_test_pred)
    
    train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
    val_rmse = np.sqrt(mean_squared_error(y_val, y_val_pred))
    test_rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))
    
    train_mae = mean_absolute_error(y_train, y_train_pred)
    val_mae = mean_absolute_error(y_val, y_val_pred)
    test_mae = mean_absolute_error(y_test, y_test_pred)
    
    duration = time.time() - start_time
    print_progress(5, 8, "Model evaluation completed", duration)
    
    print(f"\n📈 MODEL PERFORMANCE METRICS:")
    print(f"{'Dataset':<12} {'R² Score':<10} {'RMSE':<10} {'MAE':<10}")
    print("-" * 45)
    print(f"{'Training':<12} {train_r2:<10.4f} {train_rmse:<10.4f} {train_mae:<10.4f}")
    print(f"{'Validation':<12} {val_r2:<10.4f} {val_rmse:<10.4f} {val_mae:<10.4f}")
    print(f"{'Test':<12} {test_r2:<10.4f} {test_rmse:<10.4f} {test_mae:<10.4f}")
    
    return {
        'train': {'r2': train_r2, 'rmse': train_rmse, 'mae': train_mae},
        'val': {'r2': val_r2, 'rmse': val_rmse, 'mae': val_mae},
        'test': {'r2': test_r2, 'rmse': test_rmse, 'mae': test_mae}
    }

def analyze_feature_importance(best_rf, feature_names):
    """Analyze and visualize feature importance"""
    print_progress(6, 8, "Analyzing feature importance...")
    start_time = time.time()
    
    # Get feature importance
    importances = best_rf.feature_importances_
    
    # Create DataFrame for analysis
    feat_imp_df = pd.DataFrame({
        'Feature': feature_names,
        'Importance': importances
    }).sort_values(by='Importance', ascending=False)
    
    duration = time.time() - start_time
    print_progress(6, 8, "Feature importance analysis completed", duration)
    
    print(f"\n🎯 TOP 15 MOST IMPORTANT FEATURES:")
    print("-" * 50)
    for i, (_, row) in enumerate(feat_imp_df.head(15).iterrows(), 1):
        print(f"{i:2d}. {row['Feature']:<30} {row['Importance']:.4f}")
    
    return feat_imp_df

def create_visualizations(feat_imp_df, performance_metrics, X_test, y_test, best_rf):
    """Create comprehensive visualizations"""
    print_progress(7, 8, "Creating visualizations...")
    start_time = time.time()
    
    # Set up the plotting
    plt.rcParams['figure.figsize'] = (12, 8)
    plt.rcParams['font.size'] = 10
    
    # PAGE 1: Feature Importance Overview
    print("\n📊 Creating Page 1: Feature Importance Overview...")
    fig1, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 8))
    
    # Top 20 features bar plot
    top_20 = feat_imp_df.head(20)
    bars1 = ax1.barh(range(len(top_20)), top_20['Importance'], color='skyblue', alpha=0.7)
    ax1.set_yticks(range(len(top_20)))
    ax1.set_yticklabels(top_20['Feature'], fontsize=9)
    ax1.set_xlabel('Feature Importance', fontsize=12, fontweight='bold')
    ax1.set_title('Top 20 Most Important Features', fontsize=14, fontweight='bold')
    ax1.grid(axis='x', alpha=0.3)
    
    # Add value labels on bars
    for i, bar in enumerate(bars1):
        width = bar.get_width()
        ax1.text(width + 0.001, bar.get_y() + bar.get_height()/2, 
                f'{width:.3f}', ha='left', va='center', fontsize=8)
    
    # Feature importance distribution
    ax2.hist(feat_imp_df['Importance'], bins=20, color='lightcoral', alpha=0.7, edgecolor='black')
    ax2.set_xlabel('Feature Importance', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Number of Features', fontsize=12, fontweight='bold')
    ax2.set_title('Distribution of Feature Importance', fontsize=14, fontweight='bold')
    ax2.grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('feature_importance_overview.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # PAGE 2: Detailed Feature Analysis
    print("📊 Creating Page 2: Detailed Feature Analysis...")
    fig2, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(20, 12))
    
    # Top 10 features with categories
    top_10 = feat_imp_df.head(10)
    colors = plt.cm.Set3(np.linspace(0, 1, len(top_10)))
    bars2 = ax1.bar(range(len(top_10)), top_10['Importance'], color=colors)
    ax1.set_xticks(range(len(top_10)))
    ax1.set_xticklabels(top_10['Feature'], rotation=45, ha='right', fontsize=9)
    ax1.set_ylabel('Importance', fontsize=12, fontweight='bold')
    ax1.set_title('Top 10 Features - Detailed View', fontsize=14, fontweight='bold')
    ax1.grid(axis='y', alpha=0.3)
    
    # Add value labels
    for i, bar in enumerate(bars2):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height + 0.001,
                f'{height:.3f}', ha='center', va='bottom', fontsize=8)
    
    # Feature importance by category (if we can categorize them)
    categories = {
        'Battery': [f for f in feat_imp_df['Feature'] if 'Battery' in f or 'State_of_Charge' in f],
        'Environmental': [f for f in feat_imp_df['Feature'] if any(x in f for x in ['Temperature', 'Wind', 'Precipitation', 'Weather', 'Environmental'])],
        'Time': [f for f in feat_imp_df['Feature'] if any(x in f for x in ['Hour', 'Day', 'Month', 'Season', 'Time_of_Day'])],
        'Location': [f for f in feat_imp_df['Feature'] if any(x in f for x in ['Latitude', 'Longitude', 'Distance'])],
        'Charging': [f for f in feat_imp_df['Feature'] if any(x in f for x in ['Charging', 'Energy', 'Station'])],
        'Other': []
    }
    
    # Find uncategorized features
    categorized = set()
    for cat_features in categories.values():
        categorized.update(cat_features)
    categories['Other'] = [f for f in feat_imp_df['Feature'] if f not in categorized]
    
    # Calculate average importance by category
    cat_importance = {}
    for cat, features in categories.items():
        if features:
            cat_imp = feat_imp_df[feat_imp_df['Feature'].isin(features)]['Importance'].mean()
            cat_importance[cat] = cat_imp
    
    # Plot category importance
    cats = list(cat_importance.keys())
    imp_values = list(cat_importance.values())
    colors2 = plt.cm.Pastel1(np.linspace(0, 1, len(cats)))
    bars3 = ax2.bar(cats, imp_values, color=colors2)
    ax2.set_ylabel('Average Importance', fontsize=12, fontweight='bold')
    ax2.set_title('Feature Importance by Category', fontsize=14, fontweight='bold')
    ax2.tick_params(axis='x', rotation=45)
    ax2.grid(axis='y', alpha=0.3)
    
    # Add value labels
    for bar, val in zip(bars3, imp_values):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height + 0.001,
                f'{val:.3f}', ha='center', va='bottom', fontsize=9)
    
    # Model performance comparison
    datasets = ['Training', 'Validation', 'Test']
    r2_scores = [performance_metrics['train']['r2'], 
                performance_metrics['val']['r2'], 
                performance_metrics['test']['r2']]
    
    bars4 = ax3.bar(datasets, r2_scores, color=['lightgreen', 'orange', 'lightcoral'])
    ax3.set_ylabel('R² Score', fontsize=12, fontweight='bold')
    ax3.set_title('Model Performance Across Datasets', fontsize=14, fontweight='bold')
    ax3.set_ylim(0, 1)
    ax3.grid(axis='y', alpha=0.3)
    
    # Add value labels
    for bar, val in zip(bars4, r2_scores):
        height = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                f'{val:.3f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    # Prediction vs Actual scatter plot
    y_test_pred = best_rf.predict(X_test)
    ax4.scatter(y_test, y_test_pred, alpha=0.6, color='blue', s=20)
    ax4.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
    ax4.set_xlabel('Actual Energy Consumption Rate (kWh/km)', fontsize=12, fontweight='bold')
    ax4.set_ylabel('Predicted Energy Consumption Rate (kWh/km)', fontsize=12, fontweight='bold')
    ax4.set_title('Prediction vs Actual (Test Set)', fontsize=14, fontweight='bold')
    ax4.grid(alpha=0.3)
    
    # Add R² score to the plot
    r2_test = performance_metrics['test']['r2']
    ax4.text(0.05, 0.95, f'R² = {r2_test:.3f}', transform=ax4.transAxes, 
            fontsize=12, fontweight='bold', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    plt.tight_layout()
    plt.savefig('detailed_feature_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # PAGE 3: Feature Importance Heatmap
    print("📊 Creating Page 3: Feature Importance Heatmap...")
    fig3, ax = plt.subplots(figsize=(16, 10))
    
    # Create a matrix for heatmap (top 25 features)
    top_25 = feat_imp_df.head(25)
    heatmap_data = top_25[['Importance']].T
    heatmap_data.columns = top_25['Feature']
    
    # Create heatmap
    sns.heatmap(heatmap_data, annot=True, fmt='.3f', cmap='YlOrRd', 
                cbar_kws={'label': 'Feature Importance'}, ax=ax)
    ax.set_title('Top 25 Features - Importance Heatmap', fontsize=16, fontweight='bold')
    ax.set_xlabel('Features', fontsize=12, fontweight='bold')
    ax.set_ylabel('Importance Score', fontsize=12, fontweight='bold')
    
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig('feature_importance_heatmap.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    duration = time.time() - start_time
    print_progress(7, 8, "All visualizations created successfully", duration)
    
    print(f"\n📁 VISUALIZATION FILES CREATED:")
    print(f"   • feature_importance_overview.png")
    print(f"   • detailed_feature_analysis.png") 
    print(f"   • feature_importance_heatmap.png")

def generate_insights_and_recommendations(feat_imp_df, performance_metrics):
    """Generate business insights and recommendations"""
    print_progress(8, 8, "Generating insights and recommendations...")
    start_time = time.time()
    
    print(f"\n" + "="*80)
    print("🎯 BUSINESS INSIGHTS & RECOMMENDATIONS")
    print("="*80)
    
    # Top 5 most important features
    top_5 = feat_imp_df.head(5)
    print(f"\n🔝 TOP 5 MOST CRITICAL FACTORS FOR ENERGY CONSUMPTION:")
    print("-" * 60)
    for i, (_, row) in enumerate(top_5.iterrows(), 1):
        print(f"{i}. {row['Feature']:<35} (Importance: {row['Importance']:.4f})")
    
    # Model performance insights
    test_r2 = performance_metrics['test']['r2']
    print(f"\n📊 MODEL PERFORMANCE INSIGHTS:")
    print("-" * 40)
    if test_r2 > 0.8:
        print("✅ EXCELLENT: Model explains >80% of energy consumption variance")
    elif test_r2 > 0.7:
        print("✅ GOOD: Model explains >70% of energy consumption variance")
    elif test_r2 > 0.6:
        print("⚠️  MODERATE: Model explains >60% of energy consumption variance")
    else:
        print("❌ POOR: Model needs improvement")
    
    print(f"   • R² Score: {test_r2:.4f}")
    print(f"   • RMSE: {performance_metrics['test']['rmse']:.4f} kWh/km")
    print(f"   • MAE: {performance_metrics['test']['mae']:.4f} kWh/km")
    
    # Business recommendations
    print(f"\n💡 BUSINESS RECOMMENDATIONS:")
    print("-" * 35)
    
    # Check if environmental factors are important
    env_features = [f for f in feat_imp_df['Feature'] if any(x in f for x in ['Temperature', 'Weather', 'Environmental'])]
    if env_features and feat_imp_df[feat_imp_df['Feature'].isin(env_features)]['Importance'].max() > 0.05:
        print("🌡️  ENVIRONMENTAL OPTIMIZATION:")
        print("   • Weather conditions significantly impact energy consumption")
        print("   • Consider weather-based charging strategies")
        print("   • Optimize charging times based on temperature patterns")
    
    # Check if time factors are important
    time_features = [f for f in feat_imp_df['Feature'] if any(x in f for x in ['Hour', 'Day', 'Season', 'Time_of_Day'])]
    if time_features and feat_imp_df[feat_imp_df['Feature'].isin(time_features)]['Importance'].max() > 0.05:
        print("\n⏰ TEMPORAL OPTIMIZATION:")
        print("   • Time of day affects energy consumption patterns")
        print("   • Implement time-based charging recommendations")
        print("   • Consider seasonal charging strategies")
    
    # Check if battery factors are important
    battery_features = [f for f in feat_imp_df['Feature'] if 'Battery' in f or 'State_of_Charge' in f]
    if battery_features and feat_imp_df[feat_imp_df['Feature'].isin(battery_features)]['Importance'].max() > 0.05:
        print("\n🔋 BATTERY OPTIMIZATION:")
        print("   • Battery state significantly impacts efficiency")
        print("   • Optimize charging based on current battery level")
        print("   • Consider battery health in charging decisions")
    
    print(f"\n🚀 NEXT STEPS FOR YOUR WEB APP:")
    print("-" * 40)
    print("1. Focus on the top 10 most important features for user input")
    print("2. Create user-friendly questions for each critical factor")
    print("3. Implement real-time predictions using this model")
    print("4. Add efficiency tips based on feature importance")
    print("5. Consider A/B testing different recommendation strategies")
    
    duration = time.time() - start_time
    print_progress(8, 8, "Analysis completed successfully", duration)
    
    print(f"\n" + "="*80)
    print("✅ FEATURE IMPORTANCE ANALYSIS COMPLETED!")
    print("="*80)
    print(f"Total analysis time: {time.time() - start_time:.1f} seconds")
    print(f"Model ready for web app integration!")

def main():
    """Main function to run the complete analysis"""
    try:
        # Step 1: Load and prepare data
        X_train, X_val, X_test, y_train, y_val, y_test, feature_names, df_clean = load_and_prepare_data()
        
        # Step 2: Hyperparameter tuning
        grid_search = perform_hyperparameter_tuning(X_train, y_train)
        
        # Step 3: Train final model
        best_rf = train_final_model(grid_search, X_train, y_train)
        
        # Step 4: Evaluate performance
        performance_metrics = evaluate_model_performance(best_rf, X_train, X_val, X_test, y_train, y_val, y_test)
        
        # Step 5: Analyze feature importance
        feat_imp_df = analyze_feature_importance(best_rf, feature_names)
        
        # Step 6: Create visualizations
        create_visualizations(feat_imp_df, performance_metrics, X_test, y_test, best_rf)
        
        # Step 7: Generate insights
        generate_insights_and_recommendations(feat_imp_df, performance_metrics)
        
        # Save results
        print(f"\n💾 SAVING RESULTS...")
        feat_imp_df.to_csv('feature_importance_results.csv', index=False)
        print(f"   • feature_importance_results.csv saved")
        print(f"   • Model ready for web app integration")
        
    except Exception as e:
        print(f"\n❌ ERROR: {str(e)}")
        print("Please check your data files and try again.")

if __name__ == "__main__":
    main()
