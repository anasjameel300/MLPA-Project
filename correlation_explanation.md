# Understanding Correlation and Temporal Features

## 1. What is CORRELATION?

**Correlation** measures the LINEAR relationship between two variables.

- **Range**: -1 to +1
- **+1**: Perfect positive correlation (as one increases, the other increases proportionally)
- **-1**: Perfect negative correlation (as one increases, the other decreases proportionally)
- **0**: No linear relationship (but non-linear relationship might exist!)

### Example:
```
If Hour = 0 (midnight) and Charging_Load = 40 kW
If Hour = 12 (noon) and Charging_Load = 45 kW
If Hour = 24 (midnight) and Charging_Load = 40 kW
```

The correlation might be weak because the relationship is NOT linear - it's cyclical (round and round).

## 2. What is NEGATIVE CORRELATION?

**Negative Correlation** means when one variable INCREASES, the other DECREASES.

### Examples:
- **Precipitation_mm** has correlation = -0.0074 with Charging_Load_kW
  - This means: When precipitation increases, charging load slightly decreases
  - BUT the correlation is very weak (close to 0)

- **State_of_Charge_%** has correlation = -0.0047
  - This means: When battery charge is higher, charging load slightly decreases
  - Makes sense: If battery is full, you don't need to charge!

## 3. What is TEMPORAL?

**Temporal** means "related to TIME".

### Temporal Features:
- **Hour**: What hour of the day (0-23)
- **Day**: What day of the month (1-31)
- **Month**: What month (1-12)
- **Year**: What year (2017-2024)
- **Weekday**: What day of week (Monday=0, Sunday=6)
- **IsWeekend**: Is it weekend? (Yes/No)

### Why Temporal Features Matter:
Even if correlation is weak, TIME creates PATTERNS:
- Morning rush hour (8 AM): Higher charging load
- Night (2 AM): Lower charging load
- Weekends: Different pattern than weekdays
- Summer: Different pattern than winter

## 4. Why Use Temporal Features Despite Weak Correlation?

### Problem with Correlation:
**Correlation only measures LINEAR relationships!**

### Example Problem:
```
Hour 0 (midnight): Load = 40 kW
Hour 6 (morning): Load = 50 kW
Hour 12 (noon): Load = 45 kW
Hour 18 (evening): Load = 55 kW
Hour 24 (midnight): Load = 40 kW (back to start!)
```

**Linear correlation sees this as:**
- "Sometimes hour increases and load increases"
- "Sometimes hour increases and load decreases"
- "No clear pattern" → Weak correlation!

**BUT the actual pattern is CYCLICAL:**
- Pattern repeats every 24 hours
- There's a clear daily cycle
- LSTM models can learn this cycle!

### Why Temporal Features Are Important:

1. **Time Series Models Need Time Features**
   - LSTM (Long Short-Term Memory) learns SEQUENCES
   - It needs to know "what time is it?" to learn patterns
   - Without temporal features, LSTM can't understand daily/weekly cycles

2. **Weak Linear Correlation ≠ No Pattern**
   - Hour might have weak correlation (0.001)
   - BUT Hour_sin and Hour_cos (cyclical encoding) capture the cycle
   - The cycle is real, just not linear!

3. **Multiple Features Create Patterns**
   - Hour alone: weak correlation
   - Hour + Weekday + Month: Strong pattern when combined!
   - Models learn interactions between features

4. **Real-World Example:**
   ```
   You want to predict charging load at 8 AM on Monday
   - Without temporal features: Model sees random numbers
   - With temporal features: Model knows "8 AM" = morning rush, "Monday" = weekday
   - Model can predict: "Morning rush on weekday = higher load"
   ```

## 5. Visual Example:

### Without Temporal Features:
```
Data point: [Battery=70, SOC=50, Charging_Rate=40]
→ Model: "What does this mean? Random numbers?"
```

### With Temporal Features:
```
Data point: [Battery=70, SOC=50, Charging_Rate=40, Hour=8, Weekday=0, Month=6]
→ Model: "8 AM Monday in June = morning rush hour in summer = HIGH load!"
```

## 6. Summary:

| Question | Answer |
|----------|--------|
| **What is Correlation?** | Measures linear relationship (-1 to +1) |
| **What is Negative Correlation?** | When one increases, other decreases |
| **What is Temporal?** | Related to TIME (hour, day, month, etc.) |
| **Why use weak correlation features?** | Because correlation only measures LINEAR relationships, but temporal features create CYCLICAL patterns that models can learn! |

## 7. Bottom Line:

**Correlation is LINEAR, but TIME creates CYCLES!**

- Weak correlation (0.001) for Hour doesn't mean "no pattern"
- It means "no LINEAR pattern"
- But there IS a CYCLICAL pattern (daily cycle)
- Models like LSTM can learn cyclical patterns even if correlation is weak!

