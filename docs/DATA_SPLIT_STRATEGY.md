# Data Split Strategy - Farm to Feed Challenge

## Understanding the Dataset Structure

### Competition Data Files:

1. **Train.csv** (2,114,436 rows)
   - Contains historical data with TARGET labels
   - Columns include: `Target_qty_next_1w`, `Target_purchase_next_1w`, `Target_qty_next_2w`, `Target_purchase_next_2w`
   - Date range: 2024-10-28 to 2025-09-08

2. **Test.csv** (NO TARGET labels)
   - Contains future data for prediction
   - **Does NOT have target columns**
   - Used to generate submission file
   - We submit predictions, competition evaluates them

## Our Data Split Strategy

### ✅ Correct Approach (What We're Doing):

```
Train.csv (with targets)
    ↓
    Split by time (80/20)
    ↓
    ├─→ Training Set (80%) ─→ Train models
    │
    └─→ Validation Set (20%) ─→ Evaluate performance
                                  Select best model
                                  Tune hyperparameters

Test.csv (no targets)
    ↓
    Use trained model
    ↓
    Generate predictions
    ↓
    Submit to competition
    ↓
    Get final score from leaderboard
```

### Why Time-Based Split?

```python
# Split at 80th percentile of dates
split_date = train['week_start'].quantile(0.8)

train_mask = train['week_start'] <= split_date  # Earlier data for training
val_mask = train['week_start'] > split_date      # Later data for validation
```

**Reasons:**
1. **Prevents Data Leakage**: Don't use future data to predict past
2. **Realistic Evaluation**: Mimics real-world scenario (predict future from past)
3. **Time-Series Nature**: Customer behavior evolves over time

## Detailed Breakdown

### Training Set (80% of Train.csv)
- **Purpose**: Learn patterns, train models
- **Date Range**: 2024-10-28 to ~2025-07-20 
- **Rows**: ~1,691,549
- **Usage**: Fit XGBoost, Neural Networks

### Validation Set (20% of Train.csv)
- **Purpose**: Evaluate model before submission
- **Date Range**: ~2025-07-20 to 2025-09-08
- **Rows**: ~422,887
- **Usage**: 
  - Calculate MAE (Mean Absolute Error)
  - Calculate AUC (Area Under Curve)
  - Compare models
  - Prevent overfitting
  - **This is our LOCAL evaluation**

### Test Set (Test.csv)
- **Purpose**: Generate final predictions for competition
- **Has Targets**: ❌ NO
- **Usage**: Create submission.csv
- **Evaluation**: Done by competition after submission

## Evaluation Workflow

### During Development (Using Validation Set):

```
1. Train on Training Set (80% of Train.csv)
2. Predict on Validation Set (20% of Train.csv)
3. Calculate metrics:
   - MAE for quantity predictions
   - AUC for purchase probability
4. Compare models, tune parameters
5. Select best model/ensemble
```

### For Competition Submission (Using Test.csv):

```
1. Train on FULL Train.csv (100%) - Optional but common
2. Predict on Test.csv
3. Create submission.csv with predictions
4. Submit to competition
5. Receive score from leaderboard
```

## Common Strategies

### Strategy 1: Use Validation Set (Current Approach)
**What we do:**
- Split Train.csv → 80% train, 20% validation
- Train on 80%, validate on 20%
- **Advantage**: Can evaluate locally before submission
- **Disadvantage**: Less training data (80% vs 100%)

### Strategy 2: Train on Full Data (For Final Submission)
**Alternative approach:**
- After validating and selecting best model
- Retrain on 100% of Train.csv
- Predict on Test.csv
- **Advantage**: More training data (usually better performance)
- **Disadvantage**: No validation, rely on earlier validation results

### Strategy 3: Cross-Validation
**Advanced approach:**
- Multiple time-based folds
- Example: 5-fold time-series CV
- **Advantage**: More robust estimates
- **Disadvantage**: 5x training time

## Implementation Example

### Current Implementation (Correct):

```python
# Step 1: Split Train.csv by time
split_date = train['week_start'].quantile(0.8)
train_mask = train['week_start'] <= split_date
val_mask = train['week_start'] > split_date

X_train = X[train_mask]  # Training features
y_train = y[train_mask]  # Training targets

X_val = X[val_mask]      # Validation features  
y_val = y[val_mask]      # Validation targets (FOR EVALUATION)

# Step 2: Train model
model.fit(X_train, y_train)

# Step 3: Validate (calculate metrics locally)
val_predictions = model.predict(X_val)
mae = mean_absolute_error(y_val, val_predictions)
print(f"Validation MAE: {mae}")

# Step 4: Predict on Test.csv (no targets available)
X_test = test[feature_cols]
test_predictions = model.predict(X_test)

# Step 5: Create submission
submission = pd.DataFrame({
    'ID': test['ID'],
    'Target_purchase_next_1w': predictions_purchase_1w,
    'Target_qty_next_1w': predictions_qty_1w,
    'Target_purchase_next_2w': predictions_purchase_2w,
    'Target_qty_next_2w': predictions_qty_2w
})
submission.to_csv('submission.csv')
```

## Why Test.csv Has No Targets

**This is standard in ML competitions:**

1. **Prevent Cheating**: Can't "peek" at answers
2. **Fair Evaluation**: Everyone evaluated on same hidden test set
3. **Simulates Real World**: In production, you don't have future labels

## Verification

```python
import pandas as pd

# Load datasets
train = pd.read_csv('data/Train.csv')
test = pd.read_csv('data/Test.csv')

# Check columns
print("Train columns:", train.columns.tolist())
print("Test columns:", test.columns.tolist())

# Verify targets
print("\nTrain has targets:", 'Target_qty_next_1w' in train.columns)  # True
print("Test has targets:", 'Target_qty_next_1w' in test.columns)    # False
```

**Output:**
```
Train has targets: True
Test has targets: False
```

## Summary

### ✅ What We're Doing (Correct):

| Dataset | Source | Has Targets? | Purpose |
|---------|--------|--------------|---------|
| **Training** | 80% of Train.csv | ✅ Yes | Train models |
| **Validation** | 20% of Train.csv | ✅ Yes | Evaluate locally |
| **Test** | Test.csv | ❌ No | Generate submission |

### ❌ What NOT to Do:

- ❌ Don't try to use Test.csv for validation (it has no targets!)
- ❌ Don't use future data to predict past (data leakage)
- ❌ Don't randomly shuffle time-series data (breaks temporal structure)

### 🎯 Best Practice:

1. **Development Phase:**
   - Split Train.csv by time (80/20)
   - Train on 80%, validate on 20%
   - Compare models, select best

2. **Final Submission:**
   - Option A: Keep 80/20 split (safer, validated)
   - Option B: Retrain on 100% of Train.csv (might perform better)
   - Predict on Test.csv
   - Submit to competition

## References

- **Time Series Cross-Validation**: https://scikit-learn.org/stable/modules/cross_validation.html#time-series-split
- **Avoiding Data Leakage**: https://machinelearningmastery.com/data-leakage-machine-learning/
- **Competition Best Practices**: Kaggle Learn courses

Our current implementation follows all best practices for time-series prediction in competitions!
