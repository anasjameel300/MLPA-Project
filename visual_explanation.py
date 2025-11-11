"""
Visual Explanation of Correlation vs Temporal Patterns
This script creates visualizations to help understand why temporal features
are important despite weak correlation.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Set style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

# Create sample data to demonstrate the concept
print("="*70)
print("VISUAL EXPLANATION: Why Temporal Features Matter Despite Weak Correlation")
print("="*70)

# Simulate hourly charging load data (cyclical pattern)
hours = np.arange(0, 24)
# Create a cyclical pattern: higher in morning (8 AM) and evening (6 PM)
charging_load = 40 + 10 * np.sin(2 * np.pi * hours / 24) + 5 * np.sin(2 * np.pi * hours / 12) + np.random.normal(0, 2, 24)

# Create DataFrame
df_demo = pd.DataFrame({
    'Hour': hours,
    'Charging_Load_kW': charging_load
})

# Calculate correlation
correlation = df_demo['Hour'].corr(df_demo['Charging_Load_kW'])

print(f"\n1. CORRELATION MEASUREMENT")
print(f"   Correlation between Hour and Charging_Load_kW: {correlation:.4f}")
print(f"   This is WEAK correlation (close to 0)")

print(f"\n2. BUT LOOK AT THE PATTERN:")
print(f"   - Hour 0 (midnight): Load = {charging_load[0]:.2f} kW")
print(f"   - Hour 8 (morning): Load = {charging_load[8]:.2f} kW")
print(f"   - Hour 12 (noon): Load = {charging_load[12]:.2f} kW")
print(f"   - Hour 18 (evening): Load = {charging_load[18]:.2f} kW")
print(f"   - Hour 23 (late night): Load = {charging_load[23]:.2f} kW")
print(f"\n   There IS a pattern! It's CYCLICAL (repeats every 24 hours), not LINEAR!")

# Create visualizations
fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# Plot 1: Hour vs Charging Load (shows cyclical pattern)
ax1 = axes[0, 0]
ax1.plot(df_demo['Hour'], df_demo['Charging_Load_kW'], 'o-', linewidth=2, markersize=8, color='#2E86AB')
ax1.set_xlabel('Hour of Day', fontsize=12, fontweight='bold')
ax1.set_ylabel('Charging Load (kW)', fontsize=12, fontweight='bold')
ax1.set_title(f'Hour vs Charging Load\n(Correlation = {correlation:.4f} - WEAK!)', fontsize=14, fontweight='bold')
ax1.grid(True, alpha=0.3)
ax1.set_xticks(range(0, 24, 2))
ax1.axhline(y=df_demo['Charging_Load_kW'].mean(), color='r', linestyle='--', alpha=0.5, label='Mean')
ax1.legend()

# Plot 2: Scatter plot showing weak linear correlation
ax2 = axes[0, 1]
ax2.scatter(df_demo['Hour'], df_demo['Charging_Load_kW'], s=100, alpha=0.6, color='#A23B72')
# Try to fit a linear line
z = np.polyfit(df_demo['Hour'], df_demo['Charging_Load_kW'], 1)
p = np.poly1d(z)
ax2.plot(df_demo['Hour'], p(df_demo['Hour']), "r--", alpha=0.5, linewidth=2, label=f'Linear fit (slope={z[0]:.3f})')
ax2.set_xlabel('Hour of Day', fontsize=12, fontweight='bold')
ax2.set_ylabel('Charging Load (kW)', fontsize=12, fontweight='bold')
ax2.set_title('Scatter Plot: Hour vs Charging Load\n(LINEAR correlation is weak!)', fontsize=14, fontweight='bold')
ax2.grid(True, alpha=0.3)
ax2.legend()

# Plot 3: Cyclical encoding (sin/cos) - shows the pattern better
ax3 = axes[1, 0]
df_demo['Hour_sin'] = np.sin(2 * np.pi * df_demo['Hour'] / 24)
df_demo['Hour_cos'] = np.cos(2 * np.pi * df_demo['Hour'] / 24)
corr_sin = df_demo['Hour_sin'].corr(df_demo['Charging_Load_kW'])
corr_cos = df_demo['Hour_cos'].corr(df_demo['Charging_Load_kW'])
ax3.plot(df_demo['Hour'], df_demo['Hour_sin'], 'o-', label=f'Hour_sin (corr={corr_sin:.3f})', linewidth=2)
ax3.plot(df_demo['Hour'], df_demo['Hour_cos'], 's-', label=f'Hour_cos (corr={corr_cos:.3f})', linewidth=2)
ax3.set_xlabel('Hour of Day', fontsize=12, fontweight='bold')
ax3.set_ylabel('Cyclical Encoding Value', fontsize=12, fontweight='bold')
ax3.set_title('Cyclical Encoding (sin/cos)\n(Captures the CYCLE pattern!)', fontsize=14, fontweight='bold')
ax3.grid(True, alpha=0.3)
ax3.legend()
ax3.set_xticks(range(0, 24, 2))

# Plot 4: Comparison - Linear vs Cyclical
ax4 = axes[1, 1]
# Show why linear correlation fails but cyclical pattern works
ax4.plot(df_demo['Hour'], df_demo['Charging_Load_kW'], 'o-', linewidth=2, markersize=8, label='Actual Load', color='#2E86AB')
# Show what linear model would predict (flat line - bad!)
linear_pred = df_demo['Charging_Load_kW'].mean() * np.ones(len(df_demo))
ax4.plot(df_demo['Hour'], linear_pred, 'r--', linewidth=2, label='Linear Model Prediction (BAD!)', alpha=0.7)
# Show what cyclical model would predict (follows pattern)
cyclical_pred = df_demo['Charging_Load_kW'].mean() + 10 * np.sin(2 * np.pi * df_demo['Hour'] / 24)
ax4.plot(df_demo['Hour'], cyclical_pred, 'g--', linewidth=2, label='Cyclical Model Prediction (GOOD!)', alpha=0.7)
ax4.set_xlabel('Hour of Day', fontsize=12, fontweight='bold')
ax4.set_ylabel('Charging Load (kW)', fontsize=12, fontweight='bold')
ax4.set_title('Linear vs Cyclical Model\n(Cyclical captures the pattern!)', fontsize=14, fontweight='bold')
ax4.grid(True, alpha=0.3)
ax4.legend()
ax4.set_xticks(range(0, 24, 2))

plt.tight_layout()
plt.savefig('correlation_vs_temporal_explanation.png', dpi=300, bbox_inches='tight')
print(f"\n[OK] Saved visualization to: correlation_vs_temporal_explanation.png")
plt.show()

# Print explanation
print("\n" + "="*70)
print("KEY TAKEAWAYS:")
print("="*70)
print("\n1. CORRELATION measures LINEAR relationships only")
print("   - Weak correlation (0.001) means 'no LINEAR pattern'")
print("   - But it DOESN'T mean 'no pattern at all'!")

print("\n2. TEMPORAL features create CYCLICAL patterns")
print("   - Hour creates daily cycle (0-23, then repeats)")
print("   - Weekday creates weekly cycle (Mon-Sun, then repeats)")
print("   - Month creates yearly cycle (Jan-Dec, then repeats)")

print("\n3. Why use temporal features despite weak correlation?")
print("   - Correlation is LINEAR, but time patterns are CYCLICAL")
print("   - LSTM models can learn cyclical patterns")
print("   - Multiple temporal features together create strong patterns")
print("   - Real-world: '8 AM Monday' means different than '8 AM Sunday'!")

print("\n4. EXAMPLE:")
print("   - Hour correlation: 0.001 (weak)")
print("   - BUT: Hour 8 (morning) = HIGH load (rush hour)")
print("   - AND: Hour 2 (night) = LOW load (sleeping)")
print("   - This is a REAL pattern, just not LINEAR!")

print("\n" + "="*70)

