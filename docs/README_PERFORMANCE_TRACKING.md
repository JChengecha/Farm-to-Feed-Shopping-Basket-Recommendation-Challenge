# Performance Tracking & Reproducibility Guide

## 🎯 Overview

This system ensures **reproducible results** and **tracks performance** across all model runs for easy comparison.

---

## 🔧 Reproducibility: Random Seeds

All random operations use **seed = 42** across the entire project.

### Configuration

**File**: [`scripts/config.py`](scripts/config.py:1)

```python
RANDOM_SEED = 42  # Project-wide random seed
```

### Setting Seeds

The [`set_random_seeds()`](scripts/config.py:12) function sets seeds for:
- Python `random`
- NumPy
- XGBoost (via model parameters)
- TensorFlow (if installed)
- PyTorch (if installed)

### Usage

```python
from scripts.config import set_random_seeds, RANDOM_SEED

# At the start of any script
set_random_seeds(RANDOM_SEED)
```

**Already integrated in:**
- [`scripts/train_enhanced_model.py`](scripts/train_enhanced_model.py:33)
- All model training scripts should use this

---

## 📊 Performance Tracking System

Track and compare all model runs automatically.

### Features

1. **Automatic Logging**: Tracks metrics, features, hyperparameters
2. **Run Comparison**: Compare MAE across different experiments
3. **Improvement Tracking**: Calculate improvement vs baseline
4. **Performance History**: CSV log of all runs
5. **Visualization**: Plot metrics over time

### Performance Tracker

**File**: [`scripts/performance_tracker.py`](scripts/performance_tracker.py:1)

### Usage Example

```python
from scripts.performance_tracker import PerformanceTracker

# Initialize tracker
tracker = PerformanceTracker()

# Start a new run
tracker.start_run(
    model_name="XGBoost Baseline",
    notes="No feature engineering"
)

# Log data info
tracker.log_data_info(
    train_samples=100000,
    val_samples=20000,
    feature_count=30
)

# Log metrics
tracker.log_metrics('1w', 'mae', train_value=0.95, val_value=1.31)
tracker.log_metrics('2w', 'mae', train_value=1.50, val_value=2.08)

# Log hyperparameters
tracker.log_hyperparameters({'max_depth': 6, 'learning_rate': 0.05})

# Log features used
tracker.log_features(['feature1', 'feature2', 'feature3'])

# End run (saves to CSV)
tracker.end_run()

# Compare runs
comparison = tracker.compare_runs(metric='mae_1w_val', top_n=5)
print(comparison)

# Show improvement
improvements = tracker.get_improvement()
for metric, stats in improvements.items():
    print(f"{metric}: {stats['improvement_pct']:.1f}% improvement")
```

---

## 📈 Performance Log Format

**File**: `performance_tracking.csv`

### Columns

| Column | Description |
|--------|-------------|
| `timestamp` | When the run started |
| `run_id` | Unique identifier (YYYYMMDD_HHMMSS) |
| `model_name` | Descriptive model name |
| `feature_count` | Number of features used |
| `train_samples` | Training set size |
| `val_samples` | Validation set size |
| `mae_1w_train` | Training MAE (1-week) |
| `mae_1w_val` | **Validation MAE (1-week)** ⭐ |
| `mae_2w_train` | Training MAE (2-week) |
| `mae_2w_val` | **Validation MAE (2-week)** ⭐ |
| `logloss_purchase_train` | Purchase model training loss |
| `logloss_purchase_val` | Purchase model validation loss |
| `mae_quantity_train` | Quantity model training MAE |
| `mae_quantity_val` | Quantity model validation MAE |
| `features_used` | JSON array of top 50 features |
| `hyperparameters` | JSON object with all params |
| `notes` | Description of the run |

---

## 🚀 Running Experiments

### Baseline Run

First, establish a baseline (if not already done):

```python
# Run without enhanced features
tracker.start_run(
    model_name="Baseline - No Enhancement",
    notes="Original features only, no reorder intelligence"
)
# ... training code ...
tracker.end_run()
```

### Enhanced Features Run

```bash
python scripts/train_enhanced_model.py
```

This will:
1. Auto-log run as "Two-Stage Enhanced (Reorder Intelligence + Log + Regularization)"
2. Track all 117 new features
3. Log all metrics (MAE, LogLoss, etc.)
4. Save hyperparameters
5. Compare with previous runs
6. Show improvement percentage

### Output Example

```
================================================================================
Run 20251216_140000 saved to performance_tracking.csv
================================================================================

PERFORMANCE SUMMARY:
  Model: Two-Stage Enhanced (Reorder Intelligence + Log + Regularization)
  Features: 108
  Training samples: 1,500,000
  Validation samples: 300,000

  Metrics:
    MAE 1-week (val): 0.6234
    MAE 2-week (val): 1.0456
    LogLoss purchase (val): 0.0823
    MAE quantity (val): 12.3456

================================================================================

9. Performance Comparison:
           timestamp                                          model_name  feature_count  mae_1w_val  mae_2w_val
0  2025-12-16 14:00:00  Two-Stage Enhanced (Reorder Intelligence + ...            108      0.6234      1.0456
1  2025-12-15 10:30:00  Baseline - No Enhancement                                   30      1.3100      2.0800

10. Improvement vs Baseline:

   mae_1w_val:
      Baseline: 1.3100
      Current:  0.6234
      Change:   -0.6866 (-52.4%)
      Status:   ✅ IMPROVED by 52.4%

   mae_2w_val:
      Baseline: 2.0800
      Current:  1.0456
      Change:   -1.0344 (-49.7%)
      Status:   ✅ IMPROVED by 49.7%

================================================================================
TRAINING COMPLETE - Ready for test predictions!
Performance logged to: performance_tracking.csv
================================================================================
```

---

## 📊 Visualizing Performance

### Plot Progress

```python
from scripts.performance_tracker import PerformanceTracker

tracker = PerformanceTracker()

# Plot MAE over time
tracker.plot_progress(metric='mae_1w_val')
# Saves to: performance_mae_1w_val.png
```

### Compare All Runs

```python
from scripts.performance_tracker import print_comparison_table

tracker = PerformanceTracker()
print_comparison_table(tracker)
```

Output:
```
========================================================================================================================
PERFORMANCE COMPARISON - ALL RUNS
========================================================================================================================
        run_id                                model_name  feature_count  mae_1w_val  mae_2w_val
20251215_103000          Baseline - No Enhancement                 30      1.3100      2.0800
20251216_140000  ⭐ Two-Stage Enhanced (Reorder I...           108      0.6234      1.0456
========================================================================================================================
⭐ = Best MAE 1-week performance
========================================================================================================================
```

---

## 🎯 Key Metrics to Track

### Primary Metrics

1. **mae_1w_val** - Validation MAE for 1-week predictions (PRIMARY)
2. **mae_2w_val** - Validation MAE for 2-week predictions

### Secondary Metrics

3. **logloss_purchase_val** - Purchase probability model quality
4. **mae_quantity_val** - Quantity regression model quality (on purchases only)

### Quality Checks

5. **Train vs Val Gap** - Check for overfitting
   - `mae_1w_train` vs `mae_1w_val` should be close
   - Large gap = overfitting → increase regularization

---

## 🔄 Experiment Workflow

### 1. Baseline

```bash
# First run (if not done)
# Establishes baseline: MAE_1w ≈ 1.31
```

### 2. Enhanced Features

```bash
python scripts/train_enhanced_model.py
# Target: MAE_1w ≈ 0.50-0.70 (50-60% improvement)
```

### 3. Additional Experiments

Try variations:
- Different clip thresholds (160 → 200)
- Different regularization (gamma: 1 → 2)
- Separate models for small/large orders
- Different validation weeks (2 → 3)

```python
# Modify scripts/config.py
CLIP_THRESHOLD = 200  # Instead of 160
PARAMS_QUANTITY['gamma'] = 2  # Instead of 1

# Run again
python scripts/train_enhanced_model.py
```

### 4. Compare Results

```python
tracker = PerformanceTracker()
comparison = tracker.compare_runs(metric='mae_1w_val', top_n=10)
print(comparison)
```

---

## 🏆 Target Performance

### Goals

| Metric | Baseline | Target | Best (Leader) |
|--------|----------|--------|---------------|
| MAE_1w | 1.31 | 0.50-0.70 | 0.36 |
| MAE_2w | 2.08 | 0.85-1.20 | 0.61 |

### Success Criteria

- [ ] **Minimum**: 30% improvement (MAE_1w < 0.92)
- [ ] **Good**: 50% improvement (MAE_1w < 0.65)
- [ ] **Excellent**: 60% improvement (MAE_1w < 0.52)

---

## 📝 Best Practices

### 1. Always Use Random Seed

```python
from scripts.config import set_random_seeds, RANDOM_SEED
set_random_seeds(RANDOM_SEED)
```

###2. Log Every Experiment

Even failed experiments are valuable:

```python
tracker.start_run(
    model_name="Experiment: XYZ",
    notes="Testing new feature: ABC. FAILED - high MAE"
)
# ... code ...
tracker.end_run()  # Log even if performance is bad
```

### 3. Descriptive Names

Good:
- "Two-Stage + Log + Clip160 + Gamma1"
- "Enhanced Reorder Features + Regularization"

Bad:
- "Test 1"
- "Model v2"

### 4. Detailed Notes

```python
notes = """
Added 117 new features:
- Reorder cycle intelligence
- Depletion logic
- Quantity consistency
- Price elasticity

Hyperparameters:
- Clip threshold: 160
- Log transform: Yes
- Regularization: gamma=1, min_child_weight=20
"""
```

### 5. Version Control Performance Log

```bash
git add performance_tracking.csv
git commit -m "Run: Enhanced features - MAE 0.62 (-52%)"
```

---

## 🔍 Troubleshooting

### Performance Tracker Issues

**Issue**: CSV not found
```python
# Initialize creates it automatically
tracker = PerformanceTracker()
# performance_tracking.csv is created
```

**Issue**: Metrics not logging
```python
# Check metric names
tracker.log_metrics('1w', 'mae', ...)  # Correct
tracker.log_metrics('1week', 'mae', ...)  # Wrong
```

### Reproducibility Issues

**Issue**: Results differ between runs
```python
# Ensure seed is set BEFORE any random operations
set_random_seeds(42)  # Do this first!
# ... then create models, split data, etc.
```

**Issue**: XGBoost still not reproducible
```python
# Ensure random_state in params
params = {
    'random_state': 42,
    'n_jobs': 1,  # Use single thread for full reproducibility
    ...
}
```

---

## 📚 Files Reference

| File | Purpose |
|------|---------|
| [`scripts/config.py`](scripts/config.py:1) | Random seeds & hyperparameters |
| [`scripts/performance_tracker.py`](scripts/performance_tracker.py:1) | Performance tracking class |
| [`scripts/train_enhanced_model.py`](scripts/train_enhanced_model.py:1) | Training pipeline with tracking |
| `performance_tracking.csv` | Performance log (auto-created) |
| `performance_*.png` | Performance plots (auto-created) |

---

## 🎉 Summary

This system ensures:

✅ **Reproducibility**: Same seed = same results  
✅ **Tracking**: All runs logged automatically  
✅ **Comparison**: Easy comparison across experiments  
✅ **Improvement**: Track progress toward target  
✅ **History**: Full record of all attempts  

**Ready to track your journey from MAE 1.31 → 0.50!** 🚀
