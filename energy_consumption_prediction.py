"""
EV Energy Consumption Prediction using Decision Tree
==================================================
This script predicts energy consumption rate (kWh/km) for electric vehicles
using a Decision Tree model with comprehensive visualizations and metrics.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.tree import DecisionTreeRegressor, plot_tree
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler
import warnings
import time
from tqdm import tqdm
import joblib

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

class EnergyConsumptionPredictor:
    def __init__(self):
        self.model = None
        self.scaler = StandardScaler()
        self.feature_names = None
        self.training_history = []
        
    def load_data(self, filepath):
        """Load and preprocess the optimized dataset"""
        print("[INFO] Loading dataset...")
        self.df = pd.read_csv(filepath)
        print(f"[SUCCESS] Dataset loaded: {self.df.shape[0]:,} records, {self.df.shape[1]} features")
        
        # Separate features and target
        self.target = 'Energy_Consumption_Rate_kWh/km'
        self.feature_names = [col for col in self.df.columns if col != self.target]
        self.X = self.df[self.feature_names]
        self.y = self.df[self.target]
        
        print(f"[INFO] Target variable: {self.target}")
        print(f"[INFO] Features: {len(self.feature_names)}")
        print(f"[INFO] Target range: {self.y.min():.3f} - {self.y.max():.3f} kWh/km")
        
        return self.X, self.y
    
    def visualize_data_distribution(self):
        """Create comprehensive data visualizations"""
        print("\n[INFO] Creating data visualizations...")
        
        # Set up the plotting style
        plt.style.use('seaborn-v0_8')
        fig = plt.figure(figsize=(20, 15))
        
        # 1. Target variable distribution
        plt.subplot(3, 4, 1)
        plt.hist(self.y, bins=50, alpha=0.7, color='skyblue', edgecolor='black')
        plt.title('Energy Consumption Rate Distribution', fontsize=12, fontweight='bold')
        plt.xlabel('Energy Consumption (kWh/km)')
        plt.ylabel('Frequency')
        plt.grid(True, alpha=0.3)
        
        # 2. Target variable box plot
        plt.subplot(3, 4, 2)
        plt.boxplot(self.y, patch_artist=True, boxprops=dict(facecolor='lightgreen'))
        plt.title('Energy Consumption Rate Box Plot', fontsize=12, fontweight='bold')
        plt.ylabel('Energy Consumption (kWh/km)')
        plt.grid(True, alpha=0.3)
        
        # 3. Correlation heatmap (top features)
        plt.subplot(3, 4, 3)
        correlation_data = pd.concat([self.X, self.y], axis=1)
        corr_matrix = correlation_data.corr()
        top_features = corr_matrix[self.target].abs().sort_values(ascending=False).head(10).index
        sns.heatmap(corr_matrix.loc[top_features, top_features], annot=True, cmap='coolwarm', 
                   center=0, fmt='.3f', cbar_kws={'shrink': 0.8})
        plt.title('Top 10 Features Correlation', fontsize=12, fontweight='bold')
        
        # 4. Feature importance preview (using variance)
        plt.subplot(3, 4, 4)
        feature_variance = self.X.var().sort_values(ascending=True)
        feature_variance.tail(10).plot(kind='barh', color='orange')
        plt.title('Top 10 Features by Variance', fontsize=12, fontweight='bold')
        plt.xlabel('Variance')
        
        # 5-8. Key feature distributions
        key_features = ['Battery_Capacity_kWh', 'State_of_Charge_%', 'Distance_to_Destination_km', 'Temperature_C']
        for i, feature in enumerate(key_features):
            if feature in self.X.columns:
                plt.subplot(3, 4, 5 + i)
                plt.hist(self.X[feature], bins=30, alpha=0.7, color=plt.cm.Set3(i))
                plt.title(f'{feature} Distribution', fontsize=10, fontweight='bold')
                plt.xlabel(feature)
                plt.ylabel('Frequency')
                plt.grid(True, alpha=0.3)
        
        # 9-12. Scatter plots of key features vs target
        for i, feature in enumerate(key_features):
            if feature in self.X.columns:
                plt.subplot(3, 4, 9 + i)
                plt.scatter(self.X[feature], self.y, alpha=0.5, s=1, color=plt.cm.Set3(i))
                plt.title(f'{feature} vs Energy Consumption', fontsize=10, fontweight='bold')
                plt.xlabel(feature)
                plt.ylabel('Energy Consumption (kWh/km)')
                plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('energy_consumption_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
        print("[SUCCESS] Data visualizations saved as 'energy_consumption_analysis.png'")
    
    def train_model(self, test_size=0.2, random_state=42):
        """Train the Decision Tree model with progress tracking"""
        print(f"\n[INFO] Starting model training...")
        print("=" * 60)
        
        # Split the data
        print("[INFO] Splitting dataset...")
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            self.X, self.y, test_size=test_size, random_state=random_state
        )
        
        print(f"   Training set: {self.X_train.shape[0]:,} samples")
        print(f"   Test set: {self.X_test.shape[0]:,} samples")
        
        # Scale the features
        print("[INFO] Scaling features...")
        self.X_train_scaled = self.scaler.fit_transform(self.X_train)
        self.X_test_scaled = self.scaler.transform(self.X_test)
        
        # Hyperparameter tuning with progress tracking
        print("\n[INFO] Hyperparameter tuning...")
        param_grid = {
            'max_depth': [3, 5, 7, 10, 15, 20, None],
            'min_samples_split': [2, 5, 10, 20],
            'min_samples_leaf': [1, 2, 4, 8],
            'max_features': ['sqrt', 'log2', None]
        }
        
        print("   Testing different parameter combinations...")
        dt = DecisionTreeRegressor(random_state=random_state)
        
        # Use GridSearchCV with progress tracking
        grid_search = GridSearchCV(
            dt, param_grid, cv=5, scoring='neg_mean_squared_error',
            n_jobs=-1, verbose=1
        )
        
        start_time = time.time()
        grid_search.fit(self.X_train_scaled, self.y_train)
        training_time = time.time() - start_time
        
        print(f"\n[SUCCESS] Training completed in {training_time:.2f} seconds")
        print(f"[BEST] Best parameters: {grid_search.best_params_}")
        print(f"[BEST] Best CV score: {-grid_search.best_score_:.4f}")
        
        # Store the best model
        self.model = grid_search.best_estimator_
        
        # Make predictions
        print("\n[INFO] Making predictions...")
        self.y_train_pred = self.model.predict(self.X_train_scaled)
        self.y_test_pred = self.model.predict(self.X_test_scaled)
        
        return self.model
    
    def calculate_metrics(self):
        """Calculate comprehensive performance metrics"""
        print("\n[INFO] Calculating performance metrics...")
        
        # Training metrics
        train_mse = mean_squared_error(self.y_train, self.y_train_pred)
        train_rmse = np.sqrt(train_mse)
        train_mae = mean_absolute_error(self.y_train, self.y_train_pred)
        train_r2 = r2_score(self.y_train, self.y_train_pred)
        
        # Test metrics
        test_mse = mean_squared_error(self.y_test, self.y_test_pred)
        test_rmse = np.sqrt(test_mse)
        test_mae = mean_absolute_error(self.y_test, self.y_test_pred)
        test_r2 = r2_score(self.y_test, self.y_test_pred)
        
        # Cross-validation scores
        cv_scores = cross_val_score(self.model, self.X_train_scaled, self.y_train, cv=5, scoring='r2')
        
        metrics = {
            'Training': {
                'RMSE': train_rmse,
                'MAE': train_mae,
                'R²': train_r2,
                'MSE': train_mse
            },
            'Test': {
                'RMSE': test_rmse,
                'MAE': test_mae,
                'R²': test_r2,
                'MSE': test_mse
            },
            'Cross_Validation': {
                'R²_Mean': cv_scores.mean(),
                'R²_Std': cv_scores.std(),
                'R²_Scores': cv_scores
            }
        }
        
        return metrics
    
    def visualize_performance(self, metrics):
        """Create comprehensive performance visualizations"""
        print("\n[INFO] Creating performance visualizations...")
        
        fig = plt.figure(figsize=(20, 12))
        
        # 1. Actual vs Predicted (Training)
        plt.subplot(2, 4, 1)
        plt.scatter(self.y_train, self.y_train_pred, alpha=0.5, s=1, color='blue')
        plt.plot([self.y_train.min(), self.y_train.max()], 
                [self.y_train.min(), self.y_train.max()], 'r--', lw=2)
        plt.xlabel('Actual Energy Consumption')
        plt.ylabel('Predicted Energy Consumption')
        plt.title(f'Training Set\nR² = {metrics["Training"]["R²"]:.4f}')
        plt.grid(True, alpha=0.3)
        
        # 2. Actual vs Predicted (Test)
        plt.subplot(2, 4, 2)
        plt.scatter(self.y_test, self.y_test_pred, alpha=0.5, s=1, color='red')
        plt.plot([self.y_test.min(), self.y_test.max()], 
                [self.y_test.min(), self.y_test.max()], 'r--', lw=2)
        plt.xlabel('Actual Energy Consumption')
        plt.ylabel('Predicted Energy Consumption')
        plt.title(f'Test Set\nR² = {metrics["Test"]["R²"]:.4f}')
        plt.grid(True, alpha=0.3)
        
        # 3. Residuals plot (Training)
        plt.subplot(2, 4, 3)
        residuals_train = self.y_train - self.y_train_pred
        plt.scatter(self.y_train_pred, residuals_train, alpha=0.5, s=1, color='blue')
        plt.axhline(y=0, color='r', linestyle='--')
        plt.xlabel('Predicted Values')
        plt.ylabel('Residuals')
        plt.title('Training Residuals')
        plt.grid(True, alpha=0.3)
        
        # 4. Residuals plot (Test)
        plt.subplot(2, 4, 4)
        residuals_test = self.y_test - self.y_test_pred
        plt.scatter(self.y_test_pred, residuals_test, alpha=0.5, s=1, color='red')
        plt.axhline(y=0, color='r', linestyle='--')
        plt.xlabel('Predicted Values')
        plt.ylabel('Residuals')
        plt.title('Test Residuals')
        plt.grid(True, alpha=0.3)
        
        # 5. Feature Importance
        plt.subplot(2, 4, 5)
        feature_importance = self.model.feature_importances_
        indices = np.argsort(feature_importance)[::-1][:10]  # Top 10 features
        plt.barh(range(len(indices)), feature_importance[indices], color='skyblue')
        plt.yticks(range(len(indices)), [self.feature_names[i] for i in indices])
        plt.xlabel('Feature Importance')
        plt.title('Top 10 Feature Importance')
        plt.grid(True, alpha=0.3)
        
        # 6. Metrics comparison
        plt.subplot(2, 4, 6)
        metrics_names = ['RMSE', 'MAE', 'R²']
        train_values = [metrics['Training']['RMSE'], metrics['Training']['MAE'], metrics['Training']['R²']]
        test_values = [metrics['Test']['RMSE'], metrics['Test']['MAE'], metrics['Test']['R²']]
        
        x = np.arange(len(metrics_names))
        width = 0.35
        
        plt.bar(x - width/2, train_values, width, label='Training', color='blue', alpha=0.7)
        plt.bar(x + width/2, test_values, width, label='Test', color='red', alpha=0.7)
        plt.xlabel('Metrics')
        plt.ylabel('Values')
        plt.title('Performance Metrics Comparison')
        plt.xticks(x, metrics_names)
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # 7. Cross-validation scores
        plt.subplot(2, 4, 7)
        cv_scores = metrics['Cross_Validation']['R²_Scores']
        plt.bar(range(1, len(cv_scores) + 1), cv_scores, color='green', alpha=0.7)
        plt.axhline(y=cv_scores.mean(), color='red', linestyle='--', label=f'Mean: {cv_scores.mean():.4f}')
        plt.xlabel('CV Fold')
        plt.ylabel('R² Score')
        plt.title('Cross-Validation Scores')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # 8. Error distribution
        plt.subplot(2, 4, 8)
        errors = self.y_test - self.y_test_pred
        plt.hist(errors, bins=50, alpha=0.7, color='purple', edgecolor='black')
        plt.xlabel('Prediction Error')
        plt.ylabel('Frequency')
        plt.title('Error Distribution')
        plt.axvline(x=0, color='red', linestyle='--')
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('model_performance_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
        print("[SUCCESS] Performance visualizations saved as 'model_performance_analysis.png'")
    
    def print_metrics(self, metrics):
        """Print detailed performance metrics"""
        print("\n" + "="*60)
        print("PERFORMANCE METRICS SUMMARY")
        print("="*60)
        
        print(f"\nTRAINING SET PERFORMANCE:")
        print(f"   RMSE: {metrics['Training']['RMSE']:.4f} kWh/km")
        print(f"   MAE:  {metrics['Training']['MAE']:.4f} kWh/km")
        print(f"   R²:   {metrics['Training']['R²']:.4f}")
        print(f"   MSE:  {metrics['Training']['MSE']:.6f}")
        
        print(f"\nTEST SET PERFORMANCE:")
        print(f"   RMSE: {metrics['Test']['RMSE']:.4f} kWh/km")
        print(f"   MAE:  {metrics['Test']['MAE']:.4f} kWh/km")
        print(f"   R²:   {metrics['Test']['R²']:.4f}")
        print(f"   MSE:  {metrics['Test']['MSE']:.6f}")
        
        print(f"\nCROSS-VALIDATION PERFORMANCE:")
        print(f"   R² Mean: {metrics['Cross_Validation']['R²_Mean']:.4f} ± {metrics['Cross_Validation']['R²_Std']:.4f}")
        print(f"   CV Scores: {[f'{score:.4f}' for score in metrics['Cross_Validation']['R²_Scores']]}")
        
        # Model interpretation
        print(f"\nMODEL INTERPRETATION:")
        print(f"   Model Type: Decision Tree Regressor")
        print(f"   Max Depth: {self.model.max_depth}")
        print(f"   Min Samples Split: {self.model.min_samples_split}")
        print(f"   Min Samples Leaf: {self.model.min_samples_leaf}")
        print(f"   Max Features: {self.model.max_features}")
        
        # Feature importance
        print(f"\nTOP 5 MOST IMPORTANT FEATURES:")
        feature_importance = self.model.feature_importances_
        indices = np.argsort(feature_importance)[::-1]
        for i in range(5):
            print(f"   {i+1}. {self.feature_names[indices[i]]}: {feature_importance[indices[i]]:.4f}")
    
    def save_model(self, filename='energy_consumption_model.pkl'):
        """Save the trained model"""
        joblib.dump({
            'model': self.model,
            'scaler': self.scaler,
            'feature_names': self.feature_names
        }, filename)
        print(f"[SUCCESS] Model saved as '{filename}'")
    
    def run_complete_analysis(self, data_file='dataset/energy_consumption_optimized.csv'):
        """Run the complete analysis pipeline"""
        print("EV ENERGY CONSUMPTION PREDICTION ANALYSIS")
        print("=" * 60)
        
        # Load data
        self.load_data(data_file)
        
        # Visualize data
        self.visualize_data_distribution()
        
        # Train model
        self.train_model()
        
        # Calculate metrics
        metrics = self.calculate_metrics()
        
        # Print metrics
        self.print_metrics(metrics)
        
        # Visualize performance
        self.visualize_performance(metrics)
        
        # Save model
        self.save_model()
        
        print("\nANALYSIS COMPLETE!")
        print("=" * 60)
        print("Generated files:")
        print("   - energy_consumption_analysis.png")
        print("   - model_performance_analysis.png")
        print("   - energy_consumption_model.pkl")
        
        return metrics

# Main execution
if __name__ == "__main__":
    # Create predictor instance
    predictor = EnergyConsumptionPredictor()
    
    # Run complete analysis
    metrics = predictor.run_complete_analysis()