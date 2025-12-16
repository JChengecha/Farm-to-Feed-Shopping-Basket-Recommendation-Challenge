# Competition Benchmarks - Farm to Feed Challenge

## Current Leaderboard Scores (Target to Beat)

### Benchmark Score
- **Overall Benchmark**: 0.908653632

### Current Best Performing Solution

| Metric | Score | Description |
|--------|-------|-------------|
| **Target 1 WAUC** | **0.967602918** | 1-week purchase probability (AUC) |
| **Target 2 WAUC** | **0.963022247** | 2-week purchase probability (AUC) |
| **Target 1 W Qty MAE** | **0.364234692** | 1-week quantity prediction (MAE) |
| **Target 2 W Qty MAE** | **0.611052962** | 2-week quantity prediction (MAE) |

## Analysis

### AUC Scores (Higher is better, max = 1.0)
- **1-Week AUC: 0.9676** - Extremely high! (96.76% accuracy)
- **2-Week AUC: 0.9630** - Also very high (96.30% accuracy)
- **Benchmark: 0.9087** - Strong baseline (90.87%)

**Insight**: The classification task (predicting IF customer will purchase) is performing very well. Our models need to reach **>0.96 AUC** to be competitive.

### MAE Scores (Lower is better)
- **1-Week MAE: 0.364** - Very low error (±0.36 units)
- **2-Week MAE: 0.611** - Slightly higher (±0.61 units)

**Insight**: Quantity predictions are accurate within less than 1 unit. Our regression models need to achieve **MAE < 0.5** to be competitive.

## What This Means for Our Solution

### To Beat the Benchmark (0.9087):
✅ **Achievable** with our current approach:
- 70+ engineered features
- XGBoost + Neural Networks
- Smart ensemble

**Expected Performance**: 0.92-0.94 (beating benchmark)

### To Reach Current Best (0.96+):
🎯 **Challenging** but possible with:
1. **Hyperparameter tuning** (Optuna/GridSearch)
2. **Feature selection** (remove noise)
3. **Advanced ensembles** (stacking, blending)
4. **Domain-specific features**:
   - Product category interactions
   - Seasonal patterns for fresh produce
   - Customer segment behaviors
5. **Model diversity**:
   - LightGBM + CatBoost + XGBoost
   - Multiple neural network architectures
   - Time-series specific models

## Performance Targets

### Minimum Viable Solution
- **AUC**: > 0.91 (beat benchmark)
- **MAE**: < 1.0

### Competitive Solution
- **AUC**: > 0.94
- **MAE**: < 0.7

### Top Leaderboard
- **AUC**: > 0.96
- **MAE**: < 0.5

## Strategies to Improve

### 1. Feature Engineering Improvements
```python
# Current: 70+ features
# Add:
- Product basket analysis (what's bought together)
- Customer lifetime value segments
- Price elasticity features
- Seasonal decomposition
- Holiday/event indicators
- Product substitution patterns
```

### 2. Model Improvements
```python
# Current: XGBoost + Neural Networks
# Add:
- LightGBM (often better than XGBoost)
- CatBoost (handles categoricals better)
- Multiple NN architectures (wider, deeper, different activations)
- Gradient Boosted Decision Trees (GBDT)
```

### 3. Ensemble Improvements
```python
# Current: Simple weighted average
# Upgrade to:
- Stacking with meta-learner
- Blending with different validation sets
- Rank averaging (more robust)
```

### 4. Hyperparameter Tuning
```python
# Use Optuna for automatic tuning:
import optuna

def objective(trial):
    params = {
        'n_estimators': trial.suggest_int('n_estimators', 100, 1000),
        'max_depth': trial.suggest_int('max_depth', 3, 10),
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3),
        'subsample': trial.suggest_float('subsample', 0.5, 1.0),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.5, 1.0),
    }
    # Train and return validation score
    ...
    return validation_auc
```

### 5. Cross-Validation
```python
# Instead of single 80/20 split:
from sklearn.model_selection import TimeSeriesSplit

tscv = TimeSeriesSplit(n_splits=5)
scores = []
for train_idx, val_idx in tscv.split(X):
    model.fit(X[train_idx], y[train_idx])
    score = evaluate(X[val_idx], y[val_idx])
    scores.append(score)
    
avg_score = np.mean(scores)  # More robust estimate
```

## Monitoring Progress

### Validation Checklist
- [ ] AUC > 0.91 (beat benchmark)
- [ ] AUC > 0.94 (competitive)
- [ ] AUC > 0.96 (top tier)
- [ ] MAE < 1.0 (decent)
- [ ] MAE < 0.7 (good)
- [ ] MAE < 0.5 (excellent)

### Key Metrics to Track
1. **Validation AUC** (for both 1w and 2w)
2. **Validation MAE** (for both 1w and 2w)
3. **Feature Importance** (are we using the right features?)
4. **Overfitting Gap** (train vs validation performance)

## Expected Timeline

### Phase 1: Baseline ✅ (Complete)
- Feature engineering
- XGBoost models
- Basic ensemble
- **Expected**: AUC ~0.92, MAE ~0.8

### Phase 2: Optimization (Next)
- Hyperparameter tuning
- Feature selection
- Model diversity
- **Target**: AUC ~0.94, MAE ~0.6

### Phase 3: Advanced (If needed)
- Stacking/blending
- Domain-specific features
- Custom loss functions
- **Target**: AUC ~0.96, MAE ~0.4

## Conclusion

The competition has **very strong baselines** with AUC scores near 0.97. Our current solution provides a solid foundation:

✅ **What we have**:
- 70+ features (comprehensive)
- XGBoost + Neural Networks (proven approaches)
- Ensemble (better than single models)

🎯 **What we need to add**:
- Hyperparameter optimization
- More models (LightGBM, CatBoost)
- Advanced ensembles
- Domain-specific features

**Realistic Target**: With our current setup, we should achieve:
- **AUC: 0.92-0.94** (beating benchmark, competitive)
- **MAE: 0.6-0.8** (good performance)

**To reach top scores (0.96+ AUC)**: Will need Phase 2 & 3 optimizations.

---

**Next Steps**:
1. Run current notebooks to establish baseline
2. Implement hyperparameter tuning
3. Add LightGBM models
4. Feature selection
5. Advanced ensemble methods
