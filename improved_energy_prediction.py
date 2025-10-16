"""
IMPROVED EV Energy Consumption Prediction
========================================
Enhanced version with better feature engineering and multiple algorithms
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
import warnings
import time
import joblib

warnings.filterwarnings('ignore')

class ImprovedEnergyPredictor:
    def __init__(self):
        self.models = {}
        self.scaler = StandardScaler()
        self.feature_names = None
        self.results = {}
        
    def load_and_engineer_features(self, filepath):
        """Load data and create advanced feature engineering"""
        print("[INFO] Loading dataset and engineering features...")
        self.df = pd.read_csv(filepath)
        
        # Create new features
        print("[INFO] Creating engineered features...")
        
        # 1. Distance-based features
        self.df['Distance_Category'] = pd.cut(self.df['Distance_to_Destination_km'], 
                                            bins=[0, 10, 50, 100, float('inf')], 
                                            labels=['Short', 'Medium', 'Long', 'Very_Long'])
        
        # 2. Battery efficiency features
        self.df['Battery_Efficiency'] = self.df['State_of_Charge_%'] / self.df['Battery_Capacity_kWh']
        self.df['Energy_Density'] = self.df['Battery_Capacity_kWh'] / self.df['Distance_to_Destination_km']
        
        # 3. Weather impact features
        self.df['Weather_Impact'] = self.df['Temperature_C'] * self.df['Wind_Speed_m/s'] / (self.df['Precipitation_mm'] + 1)
        self.df['Temperature_Effect'] = np.where(self.df['Temperature_C'] < 0, 'Cold', 
                                                np.where(self.df['Temperature_C'] > 30, 'Hot', 'Normal'))
        
        # 4. Time-based features
        self.df['Hour_Sin'] = np.sin(2 * np.pi * self.df['Hour'] / 24)
        self.df['Hour_Cos'] = np.cos(2 * np.pi * self.df['Hour'] / 24)
        self.df['Month_Sin'] = np.sin(2 * np.pi * self.df['Month'] / 12)
        self.df['Month_Cos'] = np.cos(2 * np.pi * self.df['Month'] / 12)
        
        # 5. Geographic features
        self.df['Latitude_Diff'] = abs(self.df['Current_Latitude'] - self.df['Destination_Latitude'])
        self.df['Longitude_Diff'] = abs(self.df['Current_Longitude'] - self.df['Destination_Longitude'])
        self.df['Geographic_Distance'] = np.sqrt(self.df['Latitude_Diff']**2 + self.df['Longitude_Diff']**2)
        
        # 6. Traffic and road interaction
        self.df['Traffic_Road_Interaction'] = self.df['Traffic_Data'] * self.df['Road_Conditions']
        
        # 7. Charging station features
        self.df['Station_Utilization'] = self.df['Charging_Rate_kW'] / (self.df['Station_Capacity_EV'] + 1)
        
        # Encode categorical variables
        categorical_cols = ['Distance_Category', 'Temperature_Effect', 'Road_Conditions', 
                           'Weather_Conditions']
        
        for col in categorical_cols:
            if col in self.df.columns:
                self.df[col] = pd.Categorical(self.df[col]).codes
        
        # Select features for modeling
        self.target = 'Energy_Consumption_Rate_kWh/km'
        exclude_cols = ['Date_Time', 'Vehicle_ID', 'Charging_Station_ID', 'Session_Start_Hour', 
                       'Fleet_Schedule', 'Current_Latitude', 'Current_Longitude', 
                       'Destination_Latitude', 'Destination_Longitude']
        
        self.feature_names = [col for col in self.df.columns 
                            if col not in exclude_cols + [self.target]]
        
        self.X = self.df[self.feature_names]
        self.y = self.df[self.target]
        
        print(f"[SUCCESS] Enhanced dataset: {self.X.shape[0]:,} records, {self.X.shape[1]} features")
        print(f"[INFO] Target range: {self.y.min():.3f} - {self.y.max():.3f} kWh/km")
        print(f"[INFO] Target std: {self.y.std():.3f} kWh/km")
        
        return self.X, self.y
    
    def train_multiple_models(self, test_size=0.2, random_state=42):
        """Train multiple algorithms and compare performance"""
        print(f"\n[INFO] Training multiple models...")
        print("=" * 60)
        
        # Split data
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            self.X, self.y, test_size=test_size, random_state=random_state
        )
        
        # Scale features
        self.X_train_scaled = self.scaler.fit_transform(self.X_train)
        self.X_test_scaled = self.scaler.transform(self.X_test)
        
        # Define models
        models = {
            'Linear Regression': LinearRegression(),
            'Ridge Regression': Ridge(alpha=1.0),
            'Lasso Regression': Lasso(alpha=0.1),
            'Decision Tree': DecisionTreeRegressor(max_depth=10, random_state=random_state),
            'Random Forest': RandomForestRegressor(n_estimators=100, random_state=random_state),
            'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, random_state=random_state)
        }
        
        # Train and evaluate each model
        for name, model in models.items():
            print(f"\n[INFO] Training {name}...")
            start_time = time.time()
            
            # Train model
            model.fit(self.X_train_scaled, self.y_train)
            
            # Make predictions
            y_train_pred = model.predict(self.X_train_scaled)
            y_test_pred = model.predict(self.X_test_scaled)
            
            # Calculate metrics
            train_rmse = np.sqrt(mean_squared_error(self.y_train, y_train_pred))
            test_rmse = np.sqrt(mean_squared_error(self.y_test, y_test_pred))
            train_r2 = r2_score(self.y_train, y_train_pred)
            test_r2 = r2_score(self.y_test, y_test_pred)
            train_mae = mean_absolute_error(self.y_train, y_train_pred)
            test_mae = mean_absolute_error(self.y_test, y_test_pred)
            
            # Cross-validation
            cv_scores = cross_val_score(model, self.X_train_scaled, self.y_train, cv=5, scoring='r2')
            
            training_time = time.time() - start_time
            
            # Store results
            self.results[name] = {
                'model': model,
                'train_rmse': train_rmse,
                'test_rmse': test_rmse,
                'train_r2': train_r2,
                'test_r2': test_r2,
                'train_mae': train_mae,
                'test_mae': test_mae,
                'cv_r2_mean': cv_scores.mean(),
                'cv_r2_std': cv_scores.std(),
                'training_time': training_time,
                'y_test_pred': y_test_pred
            }
            
            print(f"   Training RMSE: {train_rmse:.4f}")
            print(f"   Test RMSE: {test_rmse:.4f}")
            print(f"   Test R²: {test_r2:.4f}")
            print(f"   CV R²: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
            print(f"   Training time: {training_time:.2f}s")
        
        # Find best model
        best_model_name = max(self.results.keys(), 
                            key=lambda x: self.results[x]['test_r2'])
        self.best_model = self.results[best_model_name]['model']
        self.best_model_name = best_model_name
        
        print(f"\n[SUCCESS] Best model: {best_model_name}")
        print(f"   Test R²: {self.results[best_model_name]['test_r2']:.4f}")
        
        return self.results
    
    def visualize_model_comparison(self):
        """Create comprehensive model comparison visualizations"""
        print("\n[INFO] Creating model comparison visualizations...")
        
        fig = plt.figure(figsize=(20, 15))
        
        # 1. Model Performance Comparison
        plt.subplot(3, 3, 1)
        model_names = list(self.results.keys())
        test_r2_scores = [self.results[name]['test_r2'] for name in model_names]
        colors = plt.cm.Set3(np.linspace(0, 1, len(model_names)))
        
        bars = plt.bar(range(len(model_names)), test_r2_scores, color=colors)
        plt.xlabel('Models')
        plt.ylabel('Test R² Score')
        plt.title('Model Performance Comparison (R²)', fontweight='bold')
        plt.xticks(range(len(model_names)), model_names, rotation=45, ha='right')
        plt.grid(True, alpha=0.3)
        
        # Add value labels on bars
        for bar, score in zip(bars, test_r2_scores):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.001, 
                    f'{score:.3f}', ha='center', va='bottom', fontsize=8)
        
        # 2. RMSE Comparison
        plt.subplot(3, 3, 2)
        test_rmse_scores = [self.results[name]['test_rmse'] for name in model_names]
        bars = plt.bar(range(len(model_names)), test_rmse_scores, color=colors)
        plt.xlabel('Models')
        plt.ylabel('Test RMSE (kWh/km)')
        plt.title('Model RMSE Comparison', fontweight='bold')
        plt.xticks(range(len(model_names)), model_names, rotation=45, ha='right')
        plt.grid(True, alpha=0.3)
        
        for bar, score in zip(bars, test_rmse_scores):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.001, 
                    f'{score:.3f}', ha='center', va='bottom', fontsize=8)
        
        # 3. Training Time Comparison
        plt.subplot(3, 3, 3)
        training_times = [self.results[name]['training_time'] for name in model_names]
        bars = plt.bar(range(len(model_names)), training_times, color=colors)
        plt.xlabel('Models')
        plt.ylabel('Training Time (seconds)')
        plt.title('Training Time Comparison', fontweight='bold')
        plt.xticks(range(len(model_names)), model_names, rotation=45, ha='right')
        plt.grid(True, alpha=0.3)
        
        for bar, time_val in zip(bars, training_times):
            plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1, 
                    f'{time_val:.1f}s', ha='center', va='bottom', fontsize=8)
        
        # 4. Cross-Validation Scores
        plt.subplot(3, 3, 4)
        cv_means = [self.results[name]['cv_r2_mean'] for name in model_names]
        cv_stds = [self.results[name]['cv_r2_std'] for name in model_names]
        
        bars = plt.bar(range(len(model_names)), cv_means, yerr=cv_stds, 
                      color=colors, alpha=0.7, capsize=5)
        plt.xlabel('Models')
        plt.ylabel('CV R² Score')
        plt.title('Cross-Validation Performance', fontweight='bold')
        plt.xticks(range(len(model_names)), model_names, rotation=45, ha='right')
        plt.grid(True, alpha=0.3)
        
        # 5. Best Model Predictions vs Actual
        plt.subplot(3, 3, 5)
        best_predictions = self.results[self.best_model_name]['y_test_pred']
        plt.scatter(self.y_test, best_predictions, alpha=0.5, s=1, color='blue')
        plt.plot([self.y_test.min(), self.y_test.max()], 
                [self.y_test.min(), self.y_test.max()], 'r--', lw=2)
        plt.xlabel('Actual Energy Consumption')
        plt.ylabel('Predicted Energy Consumption')
        plt.title(f'Best Model: {self.best_model_name}\nR² = {self.results[self.best_model_name]["test_r2"]:.4f}')
        plt.grid(True, alpha=0.3)
        
        # 6. Feature Importance (if available)
        plt.subplot(3, 3, 6)
        if hasattr(self.best_model, 'feature_importances_'):
            feature_importance = self.best_model.feature_importances_
            indices = np.argsort(feature_importance)[::-1][:10]
            plt.barh(range(len(indices)), feature_importance[indices], color='skyblue')
            plt.yticks(range(len(indices)), [self.feature_names[i] for i in indices])
            plt.xlabel('Feature Importance')
            plt.title('Top 10 Feature Importance')
        else:
            plt.text(0.5, 0.5, 'Feature Importance\nNot Available', 
                    ha='center', va='center', transform=plt.gca().transAxes)
            plt.title('Feature Importance')
        plt.grid(True, alpha=0.3)
        
        # 7. Residuals Analysis
        plt.subplot(3, 3, 7)
        residuals = self.y_test - best_predictions
        plt.scatter(best_predictions, residuals, alpha=0.5, s=1, color='red')
        plt.axhline(y=0, color='black', linestyle='--')
        plt.xlabel('Predicted Values')
        plt.ylabel('Residuals')
        plt.title('Residuals Analysis')
        plt.grid(True, alpha=0.3)
        
        # 8. Error Distribution
        plt.subplot(3, 3, 8)
        plt.hist(residuals, bins=50, alpha=0.7, color='purple', edgecolor='black')
        plt.xlabel('Prediction Error')
        plt.ylabel('Frequency')
        plt.title('Error Distribution')
        plt.axvline(x=0, color='red', linestyle='--')
        plt.grid(True, alpha=0.3)
        
        # 9. Performance Summary Table
        plt.subplot(3, 3, 9)
        plt.axis('off')
        
        # Create summary table
        summary_data = []
        for name in model_names:
            summary_data.append([
                name,
                f"{self.results[name]['test_r2']:.4f}",
                f"{self.results[name]['test_rmse']:.4f}",
                f"{self.results[name]['test_mae']:.4f}",
                f"{self.results[name]['training_time']:.1f}s"
            ])
        
        table = plt.table(cellText=summary_data,
                         colLabels=['Model', 'R²', 'RMSE', 'MAE', 'Time'],
                         cellLoc='center',
                         loc='center',
                         bbox=[0, 0, 1, 1])
        table.auto_set_font_size(False)
        table.set_fontsize(8)
        table.scale(1, 2)
        plt.title('Performance Summary', fontweight='bold', pad=20)
        
        plt.tight_layout()
        plt.savefig('improved_model_comparison.png', dpi=300, bbox_inches='tight')
        plt.show()
        print("[SUCCESS] Model comparison saved as 'improved_model_comparison.png'")
    
    def print_detailed_results(self):
        """Print comprehensive results"""
        print("\n" + "="*80)
        print("IMPROVED MODEL PERFORMANCE ANALYSIS")
        print("="*80)
        
        print(f"\nBEST MODEL: {self.best_model_name}")
        print(f"Test R²: {self.results[self.best_model_name]['test_r2']:.4f}")
        print(f"Test RMSE: {self.results[self.best_model_name]['test_rmse']:.4f} kWh/km")
        print(f"Test MAE: {self.results[self.best_model_name]['test_mae']:.4f} kWh/km")
        
        print(f"\nALL MODELS COMPARISON:")
        print("-" * 80)
        print(f"{'Model':<20} {'R²':<8} {'RMSE':<8} {'MAE':<8} {'CV R²':<8} {'Time':<8}")
        print("-" * 80)
        
        for name, result in self.results.items():
            print(f"{name:<20} {result['test_r2']:<8.4f} {result['test_rmse']:<8.4f} "
                  f"{result['test_mae']:<8.4f} {result['cv_r2_mean']:<8.4f} {result['training_time']:<8.1f}s")
        
        # Model interpretation
        print(f"\nMODEL INTERPRETATION:")
        print(f"   Best Algorithm: {self.best_model_name}")
        print(f"   Target Variable: Energy Consumption Rate (kWh/km)")
        print(f"   Problem Type: Regression (continuous prediction)")
        print(f"   Total Features: {len(self.feature_names)}")
        
        if hasattr(self.best_model, 'feature_importances_'):
            print(f"\nTOP 5 MOST IMPORTANT FEATURES:")
            feature_importance = self.best_model.feature_importances_
            indices = np.argsort(feature_importance)[::-1]
            for i in range(5):
                print(f"   {i+1}. {self.feature_names[indices[i]]}: {feature_importance[indices[i]]:.4f}")
    
    def save_best_model(self, filename='improved_energy_model.pkl'):
        """Save the best performing model"""
        joblib.dump({
            'model': self.best_model,
            'scaler': self.scaler,
            'feature_names': self.feature_names,
            'model_name': self.best_model_name,
            'results': self.results
        }, filename)
        print(f"[SUCCESS] Best model saved as '{filename}'")
    
    def run_improved_analysis(self, data_file='dataset/energy_consumption_optimized.csv'):
        """Run the complete improved analysis"""
        print("IMPROVED EV ENERGY CONSUMPTION PREDICTION")
        print("=" * 60)
        
        # Load and engineer features
        self.load_and_engineer_features(data_file)
        
        # Train multiple models
        self.train_multiple_models()
        
        # Visualize results
        self.visualize_model_comparison()
        
        # Print detailed results
        self.print_detailed_results()
        
        # Save best model
        self.save_best_model()
        
        print("\nIMPROVED ANALYSIS COMPLETE!")
        print("=" * 60)
        print("Generated files:")
        print("   - improved_model_comparison.png")
        print("   - improved_energy_model.pkl")
        
        return self.results

# Main execution
if __name__ == "__main__":
    predictor = ImprovedEnergyPredictor()
    results = predictor.run_improved_analysis()
