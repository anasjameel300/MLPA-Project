"""
Correlation Analysis Script for EV Charging Dataset
This script analyzes correlations between features and the target variable (Charging_Load_kW)
and creates visualizations to help decide which columns to keep/exclude.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# Set style for better-looking plots
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)

print("="*70)
print("EV CHARGING DATASET - CORRELATION ANALYSIS")
print("="*70)

# Load the preprocessed dataset
try:
    data = pd.read_csv('dataset/ev_charging_dataset_preprocessed.csv')
    print("\n✓ Loaded preprocessed dataset")
except FileNotFoundError:
    print("\n⚠ Preprocessed dataset not found. Loading original dataset...")
    data = pd.read_csv('dataset/ev_charging_dataset.csv')
    print("⚠ Please run the preprocessing notebook first for best results!")

print(f"\nDataset shape: {data.shape}")
print(f"Total columns: {len(data.columns)}")

# Convert Date_Time to datetime if not already done
if 'Date_Time' in data.columns:
    data['Date_Time'] = pd.to_datetime(data['Date_Time'])

# Select only numeric columns for correlation analysis
numeric_cols = data.select_dtypes(include=[np.number]).columns.tolist()

# Remove Date_Time if it's numeric (shouldn't be, but just in case)
if 'Date_Time' in numeric_cols:
    numeric_cols.remove('Date_Time')

print(f"\nNumeric columns for correlation analysis: {len(numeric_cols)}")

# Check if target variable exists
target_col = 'Charging_Load_kW'
if target_col not in numeric_cols:
    print(f"\n❌ ERROR: Target variable '{target_col}' not found in numeric columns!")
    print("Available columns:", data.columns.tolist())
    exit(1)

print(f"\nTarget variable: {target_col}")

# ============================================================================
# 1. CORRELATION WITH TARGET VARIABLE
# ============================================================================
print("\n" + "="*70)
print("1. CORRELATION WITH TARGET VARIABLE (Charging_Load_kW)")
print("="*70)

# Calculate correlation with target
correlation_with_target = data[numeric_cols].corr()[target_col].sort_values(ascending=False, key=abs)

# Remove self-correlation (target with itself)
correlation_with_target = correlation_with_target[correlation_with_target.index != target_col]

print("\nTop 20 features with highest absolute correlation:")
print(correlation_with_target.head(20).to_string())

print("\nBottom 10 features with lowest absolute correlation:")
print(correlation_with_target.tail(10).to_string())

# ============================================================================
# 2. VISUALIZATION 1: Bar Plot of Correlations
# ============================================================================
print("\n" + "="*70)
print("2. Creating Visualizations...")
print("="*70)

# Create figure with subplots
fig, axes = plt.subplots(2, 2, figsize=(20, 16))

# Plot 1: Top 20 correlations (absolute value)
top_20 = correlation_with_target.head(20)
ax1 = axes[0, 0]
colors = ['red' if x < 0 else 'green' for x in top_20.values]
ax1.barh(range(len(top_20)), top_20.values, color=colors, alpha=0.7)
ax1.set_yticks(range(len(top_20)))
ax1.set_yticklabels(top_20.index, fontsize=9)
ax1.set_xlabel('Correlation Coefficient', fontsize=12, fontweight='bold')
ax1.set_title('Top 20 Features - Correlation with Charging_Load_kW', fontsize=14, fontweight='bold')
ax1.axvline(x=0, color='black', linestyle='--', linewidth=0.8)
ax1.grid(axis='x', alpha=0.3)
ax1.invert_yaxis()

# Plot 2: Bottom 20 correlations (absolute value)
bottom_20 = correlation_with_target.tail(20)
ax2 = axes[0, 1]
colors = ['red' if x < 0 else 'green' for x in bottom_20.values]
ax2.barh(range(len(bottom_20)), bottom_20.values, color=colors, alpha=0.7)
ax2.set_yticks(range(len(bottom_20)))
ax2.set_yticklabels(bottom_20.index, fontsize=9)
ax2.set_xlabel('Correlation Coefficient', fontsize=12, fontweight='bold')
ax2.set_title('Bottom 20 Features - Correlation with Charging_Load_kW', fontsize=14, fontweight='bold')
ax2.axvline(x=0, color='black', linestyle='--', linewidth=0.8)
ax2.grid(axis='x', alpha=0.3)
ax2.invert_yaxis()

# Plot 3: All correlations sorted
ax3 = axes[1, 0]
sorted_corr = correlation_with_target.sort_values(ascending=True)
colors = ['red' if x < 0 else 'green' for x in sorted_corr.values]
ax3.barh(range(len(sorted_corr)), sorted_corr.values, color=colors, alpha=0.6)
ax3.set_yticks(range(0, len(sorted_corr), max(1, len(sorted_corr)//20)))
ax3.set_yticklabels([sorted_corr.index[i] for i in range(0, len(sorted_corr), max(1, len(sorted_corr)//20))], 
                     fontsize=8)
ax3.set_xlabel('Correlation Coefficient', fontsize=12, fontweight='bold')
ax3.set_title('All Features - Correlation with Charging_Load_kW (Sorted)', fontsize=14, fontweight='bold')
ax3.axvline(x=0, color='black', linestyle='--', linewidth=0.8)
ax3.grid(axis='x', alpha=0.3)

# Plot 4: Correlation distribution histogram
ax4 = axes[1, 1]
ax4.hist(correlation_with_target.values, bins=30, color='skyblue', edgecolor='black', alpha=0.7)
ax4.axvline(x=0, color='red', linestyle='--', linewidth=2, label='Zero Correlation')
ax4.set_xlabel('Correlation Coefficient', fontsize=12, fontweight='bold')
ax4.set_ylabel('Frequency', fontsize=12, fontweight='bold')
ax4.set_title('Distribution of Correlation Coefficients', fontsize=14, fontweight='bold')
ax4.legend()
ax4.grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig('correlation_analysis_charts.png', dpi=300, bbox_inches='tight')
print("\n✓ Saved correlation charts to: correlation_analysis_charts.png")
plt.show()

# ============================================================================
# 3. CORRELATION MATRIX HEATMAP (Top Features)
# ============================================================================
print("\n" + "="*70)
print("3. Creating Correlation Matrix Heatmap...")
print("="*70)

# Select top 15 features (excluding target) for heatmap
top_features = correlation_with_target.head(15).index.tolist()
top_features.append(target_col)  # Add target at the end

# Create correlation matrix for top features
corr_matrix = data[top_features].corr()

# Create heatmap
plt.figure(figsize=(14, 12))
mask = np.triu(np.ones_like(corr_matrix, dtype=bool))  # Mask upper triangle
sns.heatmap(corr_matrix, mask=mask, annot=True, fmt='.3f', cmap='coolwarm', 
            center=0, square=True, linewidths=1, cbar_kws={"shrink": 0.8},
            vmin=-1, vmax=1, annot_kws={'fontsize': 8})
plt.title('Correlation Matrix - Top 15 Features + Target Variable', 
          fontsize=16, fontweight='bold', pad=20)
plt.tight_layout()
plt.savefig('correlation_matrix_heatmap.png', dpi=300, bbox_inches='tight')
print("✓ Saved correlation matrix heatmap to: correlation_matrix_heatmap.png")
plt.show()

# ============================================================================
# 4. STATISTICAL SUMMARY
# ============================================================================
print("\n" + "="*70)
print("4. STATISTICAL SUMMARY")
print("="*70)

print(f"\nTotal features analyzed: {len(correlation_with_target)}")
print(f"Features with correlation > 0.01: {len(correlation_with_target[abs(correlation_with_target) > 0.01])}")
print(f"Features with correlation > 0.05: {len(correlation_with_target[abs(correlation_with_target) > 0.05])}")
print(f"Features with correlation > 0.1: {len(correlation_with_target[abs(correlation_with_target) > 0.1])}")

print(f"\nStrongest positive correlation: {correlation_with_target.max():.6f}")
print(f"  Feature: {correlation_with_target.idxmax()}")

print(f"\nStrongest negative correlation: {correlation_with_target.min():.6f}")
print(f"  Feature: {correlation_with_target.idxmin()}")

print(f"\nMean absolute correlation: {abs(correlation_with_target).mean():.6f}")
print(f"Median absolute correlation: {abs(correlation_with_target).median():.6f}")
print(f"Standard deviation: {correlation_with_target.std():.6f}")

# ============================================================================
# 5. RECOMMENDATIONS
# ============================================================================
print("\n" + "="*70)
print("5. RECOMMENDATIONS FOR FEATURE SELECTION")
print("="*70)

# Features with correlation > 0.01 (arbitrary threshold)
significant_features = correlation_with_target[abs(correlation_with_target) > 0.01].sort_values(ascending=False, key=abs)

print(f"\nFeatures with |correlation| > 0.01 (consider keeping):")
print(significant_features.to_string())

# Features with very low correlation
low_corr_features = correlation_with_target[abs(correlation_with_target) <= 0.01].sort_values(ascending=False, key=abs)

print(f"\nFeatures with |correlation| <= 0.01 (consider excluding):")
print(low_corr_features.to_string())

# Save correlation results to CSV
correlation_df = pd.DataFrame({
    'Feature': correlation_with_target.index,
    'Correlation': correlation_with_target.values,
    'Absolute_Correlation': abs(correlation_with_target.values)
}).sort_values('Absolute_Correlation', ascending=False)

correlation_df.to_csv('correlation_results.csv', index=False)
print(f"\n✓ Saved correlation results to: correlation_results.csv")

print("\n" + "="*70)
print("ANALYSIS COMPLETE!")
print("="*70)
print("\nNext steps:")
print("1. Review the correlation charts and CSV file")
print("2. Decide which features to keep based on correlation values")
print("3. Consider that low correlation doesn't always mean unimportant")
print("4. For time series, temporal patterns may be more important than individual correlations")
print("="*70)

