# Farm to Feed Shopping Basket Recommendation Challenge

Complete feature engineering, cleaning, and modeling pipeline for quantity prediction.

---

## 🎯 Quick Start (Notebook)

### Option 1: Complete Automated Pipeline

```python
# In your notebook
import sys
sys.path.append('scripts')
from notebook_workflow import load_clean_features, quick_baseline_model

# Load data, engineer features, auto-clean (all in one step)
results = load_clean_features(sample_size=100000)  # Use sample for speed

# Access ready-to-use data
X_train = results['X_train']
y_train = results['y_train']
X_val = results['X_val']  
y_val = results['y_val']
clean_features = results['clean_features']  # 29 high-quality features

print(f"Training on {len(clean_features)} cleaned features")

# Quick baseline model
model, val_mae = quick_baseline_model(X_train, y_train, X_val, y_val)
print(f"Validation MAE: {val_mae:.4f}")
```

### Option 2: Step-by-Step Control

```python
from notebook_workflow import engineer_and_clean_features, prepare_data_for_modeling

# Step 1: Load data
train = pd.read_csv('data/Train.csv')
test = pd.read_csv('data/Test.csv')

# Step 2: Engineer & clean features
train_feat, test_feat, clean_feat, fe = engineer_and_clean_features(
    train, test, 
    auto_clean=True  # Set False to skip cleaning
)

# Step 3: Prepare for modeling
X_train, X_val, y_train, y_val = prepare_data_for_modeling(
    train_feat, clean_feat
)

# Step 4: Train your model
# ... your modeling code ...
```

---

## 📁 Project Structure

```
📦 Farm to Feed Challenge
├── 📂 scripts/               # Core modules
│   ├── config.py            # Random seeds & hyperparameters
│   ├── feature_engineering.py    # Feature generation (117 features)
│   ├── feature_cleaner.py        # Feature cleaning (removes noise)
│   ├── notebook_workflow.py      # ⭐ Easy notebook interface
│   ├── performance_tracker.py    # Track model performance
│   ├── train_enhanced_model.py   # Production training script
│   ├── eda_feature_analysis.py   # Comprehensive EDA
│   └── analyze_quantity_distribution.py  # Outlier analysis
│
├── 📂 docs/                  # Documentation
│   ├── ENHANCED_FEATURES.md        # Feature documentation
│   ├── OUTLIER_HANDLING_STRATEGY.md # Outlier solutions
│   ├── IMPLEMENTATION_GUIDE.md      # Implementation guide
│   ├── FEATURE_ENHANCEMENT_SUMMARY.md   # Enhancement summary
│   ├── FINAL_IMPLEMENTATION_SUMMARY.md  # Complete summary
│   └── README_PERFORMANCE_TRACKING.md   # Performance tracking guide
│
├── 📂 eda_outputs/          # EDA results
│   ├── EDA_INSIGHTS_AND_RECOMMENDATIONS.md  # ⭐ Key insights
│   ├── feature_cleaning_report.csv     # What was removed & why
│   ├── feature_statistics.csv          # All feature stats
│   ├── correlations_Target_qty_next_1w.csv  # Feature correlations
│   ├── highly_correlated_features.csv  # Redundancy pairs
│   └── *.png                        # Visualizations
│
├── 📂 notebooks/            # Jupyter notebooks
│   └── grind_enhanced_with_nn.ipynb
│
├── 📂 data/                 # Data files
│   ├── Train.csv
│   └── Test.csv
│
└── 📂 submissions/          # Model submissions
    └── submission_*.csv
```

---

## 🔄 Complete Workflow

### 1. Feature Engineering
**What**: Generate 117 features across 5 categories
```python
from scripts.feature_engineering import FeatureEngineer

fe = FeatureEngineer(train_df, test_df)
train_features = fe.engineer_features(train_df, is_train=True)
```

**Features Created:**
- Reorder Intelligence (5): intervals, cycles, overdue status
- Quantity Consistency (5): mode, median, consistency scores
- Depletion Logic (7+): cumulative purchases, recent activity
- Regularity (3): purchase streaks, loyalty ratios
- Price Elasticity (6): price-quantity correlations

### 2. EDA & Analysis
**What**: Analyze feature quality and identify issues
```python
from scripts.eda_feature_analysis import main as run_eda
run_eda()  # Outputs to eda_outputs/
```

**Key Findings** (see [`eda_outputs/EDA_INSIGHTS_AND_RECOMMENDATIONS.md`](eda_outputs/EDA_INSIGHTS_AND_RECOMMENDATIONS.md:1)):
- 16 features with 96-100% missing ❌
- 13 features with zero variance ❌
- 132 redundant pairs ❌
- Only 29 high-quality features remain ✅

### 3. Feature Cleaning
**What**: Remove noisy features (automatic in workflow)
```python
from scripts.feature_cleaner import clean_features_pipeline

clean_features, cleaner = clean_features_pipeline(
    df, feature_cols, target_col='Target_qty_next_1w'
)
# Result: 108 → 29 features (73% reduction)
```

**Removed:**
- High missing (>80%): 16 features
- Low variance (<0.01): 13 features
- Redundant (corr >0.9): 35+ features
- Weak signal (<0.01): 13 features

**Kept (Top 10):**
1. qty_rolling_mean_2w (0.735 correlation)
2. cp_total_qty (0.706)
3. cp_min_qty (0.534)
4. qty_lag_1w (0.516)
5. spend_rolling_mean_2w (0.487)
6. cp_avg_orders (0.465)
7. qty_lag_2w (0.423)
8. cp_total_orders (0.420)
9. cp_total_spend (0.411)
10. purchase_rate_2w (0.342)

### 4. Model Training
**What**: Train with cleaned features
```python
from scripts.train_enhanced_model import main as train_model

# Runs complete pipeline:
# - Feature engineering
# - Two-stage model (purchase + quantity)
# - Log transform + clipping + regularization  
# - Performance tracking
predictor, fe, features, tracker = train_model()
```

**Performance tracked automatically** to `performance_tracking.csv`

---

## 📊 Key Insights

### What Works
✅ **Simple aggregates** (rolling means, sums) - 0% missing, high correlation
✅ **Recent patterns** (2-4 week windows) - Dense data
✅ **Historical totals** (cp_total_qty, cp_avg_qty) - Complete data
✅ **Recent lags** (1-2 weeks) - Moderate missing, fillable

### What Doesn't Work
❌ **Reorder intelligence** (98% missing - need multiple purchases)
❌ **Price elasticity** (100% missing - no price history)
❌ **Consistency scores** (96% missing - need 3+ observations)

### The Lesson
> **"Simple, dense features > Complex, sparse features"**

Most customer-product pairs have 0-1 historical purchases → Complex features requiring 3+ observations will be 90%+ missing.

---

## 🎯 Expected Performance

| Model | Features | MAE (1w) | Notes |
|-------|----------|----------|-------|
| Baseline | All 108 | ~1.31 | High noise, redundancy |
| Cleaned | 29 | **~1.05-1.15** | -20% (less noise, better signal) |
| Target | 29 | **~0.50-0.70** | With optimal hyperparams |
| Leader | Unknown | **0.36** | Benchmark to beat |

---

## 🔧 Configuration & Reproducibility

All runs use **seed = 42** for reproducibility.

**Config**: [`scripts/config.py`](scripts/config.py:1)
```python
RANDOM_SEED = 42
CLIP_THRESHOLD = 160  # 99th percentile
VAL_WEEKS = 2

# Centralized hyperparameters
PARAMS_PURCHASE = {...}  # Purchase model params
PARAMS_QUANTITY = {...}  # Quantity model params
```

**Set seeds everywhere**:
```python
from scripts.config import set_random_seeds, RANDOM_SEED
set_random_seeds(RANDOM_SEED)  # Python, NumPy, XGBoost, TensorFlow, PyTorch
```

---

## 📈 Performance Tracking

Auto-tracks all runs to `performance_tracking.csv`:

```python
from scripts.performance_tracker import PerformanceTracker

tracker = PerformanceTracker()
tracker.start_run(model_name="My Model", notes="Description")
tracker.log_metrics('1w', 'mae', train_value=X, val_value=Y)
tracker.end_run()  # Auto-compares with previous runs
```

**View comparisons**:
```python
tracker.compare_runs(metric='mae_1w_val', top_n=5)
tracker.get_improvement()  # % improvement vs baseline
```

---

## 📚 Documentation

- **[Enhanced Features](docs/ENHANCED_FEATURES.md)** - What features were added
- **[EDA Insights](eda_outputs/EDA_INSIGHTS_AND_RECOMMENDATIONS.md)** - ⭐ Why most features failed
- **[Outlier Strategy](docs/OUTLIER_HANDLING_STRATEGY.md)** - Log transform, clipping, regularization
- **[Performance Tracking](docs/README_PERFORMANCE_TRACKING.md)** - How to track experiments
- **[Implementation Summary](docs/FINAL_IMPLEMENTATION_SUMMARY.md)** - Complete overview

---

## 🚀 Next Steps

1. **Run in Notebook** 
   ```python
   from scripts.notebook_workflow import load_clean_features
   results = load_clean_features(sample_size=100000)
   ```

2. **Train Model**
   ```bash
   python scripts/train_enhanced_model.py
   ```

3. **Compare Performance**
   - Check `performance_tracking.csv`
   - Review `eda_outputs/` for insights

4. **Iterate**
   - Try different hyperparameters
   - Test separate models for small/large orders
   - Experiment with different clip thresholds

---

## ✅ Status

**Feature Engineering**: ✅ Complete (117 features)  
**EDA Analysis**: ✅ Complete (identified issues)  
**Feature Cleaning**: ✅ Complete (108 → 29 features)  
**Reproducibility**: ✅ Complete (seed = 42)  
**Performance Tracking**: ✅ Complete (auto-logging)  
**Notebook Workflow**: ✅ Complete (easy interface)

**Ready for**: Model training with 29 high-quality features

---

## 💡 Pro Tips

1. **Use workflow module** in notebooks for convenience
2. **Check `eda_outputs/`** to understand why features were removed
3. **Track all experiments** with PerformanceTracker
4. **Start with sample data** (100k rows) for fast iteration
5. **Fill missing values** with 0 for lag features
6. **Use cleaned features** for better performance

---

## 📞 Quick Reference

```python
# Complete pipeline (one line)
results = load_clean_features()

# Access everything
X_train = results['X_train']        # Training features
y_train = results['y_train']        # Training targets  
clean_features = results['clean_features']  # 29 features

# Quick model
model, mae = quick_baseline_model(X_train, y_train, X_val, y_val)
```

---

**Built with**: Feature Engineering + EDA + Cleaning + Tracking + Reproducibility

**Result**: 29 high-quality features (from 108) ready for modeling
