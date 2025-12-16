# Enhanced Feature Engineering for Quantity Prediction

## Overview
This document describes the critical features added to close the 3-6x MAE gap on quantity predictions based on leader analysis.

Current Performance:
- **Leader**: MAE_1w: 0.36 | MAE_2w: 0.61
- **You**: MAE_1w: 1.31 | MAE_2w: 2.08
- **Gap Analysis**: Purchase predictions are competitive, but quantity prediction is costing ~0.01-0.02 on the combined score

## Critical Issue Identified
Neural network was **worse** at quantity (1.40 vs 1.33) - suggesting **feature engineering**, not model complexity, is the issue.

---

## New Features Implemented

### 1. Reorder Interval Intelligence (CRITICAL)
**Problem**: Customer buys tomatoes every 7 days at qty=10. If last purchase was 6 days ago → predict qty=0 (too soon). If last purchase was 8 days ago → predict qty=10 (overdue).

**New Features**:
- `cp_reorder_interval_median` - Typical days between purchases
- `cp_reorder_interval_std` - Consistency of reorder cycle  
- `cp_reorder_interval_mean` - Average reorder interval
- `reorder_cycle_position` - days_since_last / typical_interval
  - 0.0 = just bought
  - 1.0 = due to reorder
  - \>1.0 = overdue
- `is_overdue` - Binary: past typical reorder window

**Impact**: This is the **#1 priority feature** for quantity prediction. Models can now understand temporal purchase patterns.

---

### 2. Quantity Consistency & Predictability

**Problem**: Mean quantity is noisy. Need to know the customer's typical reorder quantity.

**New Features**:
- `cp_qty_median` - Median quantity (robust to outliers)
- `cp_qty_mode` - Most common quantity (better than mean for reorders)
- `qty_consistency_score` - % of purchases within ±20% of mode
- `last_3_purchases_avg` - Recent pattern (adapts faster than historical avg)
- `qty_trend` - Linear trend: increasing/decreasing quantities over time

**Impact**: Model can distinguish between consistent reorders (high confidence) vs. sporadic purchases (low confidence).

---

### 3. Depletion/Inventory Logic

**Problem**: 
- If bought 50kg in last 2 weeks → probably still have stock → predict lower qty
- If bought 0kg in last 2 weeks → probably running out → predict higher qty

**New Features**:
- `qty_rolling_sum_2w` / `cumulative_qty_last_2w` - Total bought in last 2 weeks
- `qty_rolling_sum_4w` / `cumulative_qty_last_4w` - Total bought in last 4 weeks  
- `qty_rolling_sum_8w` - Total bought in last 8 weeks
- `purchases_count_4w` / `purchases_in_last_4w` - Purchase events in last 4 weeks
- `purchases_count_8w` / `cp_weeks_active_last_8w` - Active weeks in last 8

**Impact**: Inverse relationship - high recent cumulative purchases → low predicted need.

---

### 4. Purchase Regularity Score

**Problem**: 
- 80% of weeks they buy product X → high confidence quantity
- 10% of weeks they buy product X → noisy/unpredictable quantity

**New Features**:
- `cp_purchase_streak` - Consecutive weeks with purchase (from latest)
- `regularity_ratio` - purchases / weeks_since_first_purchase
- `is_regular_buyer` - Binary: purchases > 50% of weeks

**Impact**: Model can weight predictions based on customer-product loyalty strength.

---

### 5. Price Sensitivity & Elasticity

**Problem**: Some customers buy more when prices drop, others are price-insensitive.

**Enhanced Features**:
- `qty_elasticity` - Correlation between price changes and quantity changes
- `bought_at_discount` - Binary: price < product_avg
- `discount_buyer_ratio` - % of purchases made at discount prices
- `discount_buyer_flag` - Binary: >50% purchases at discount
- `price_change_pct` - Percentage change in price
- `qty_change` - Change in quantity from previous purchase

**Impact**: Model learns customer-specific price sensitivity patterns for quantity predictions.

---

## Feature Count Summary

### Before Enhancement:
- Basic RFM features
- Rolling windows (mean, std, max)
- Lag features (1-4 weeks)
- Basic price features

### After Enhancement:
**New Customer-Product Features**: 14 new features
- 3 reorder interval features
- 2 quantity robustness features  
- 1 quantity consistency score
- 2 regularity features
- 2 derived reorder position features
- 4 additional from calculations

**New Rolling Features**: 12+ new features
- 3 cumulative quantity features (2w, 4w, 8w)
- 3 purchase count features
- 1 recent average (last 3)
- 1 quantity trend
- Additional window-specific features

**New Price Features**: 6 new features
- 1 elasticity feature
- 2 discount pattern features
- 3 enhanced price change features

**Total New Features**: ~32 features specifically targeting quantity prediction

---

## Key Insights for Model Training

### Priority 1 Features (Highest Impact):
1. `reorder_cycle_position` - Where in reorder cycle?
2. `cumulative_qty_last_2w` - Recent depletion
3. `cp_qty_mode` - Typical reorder quantity
4. `cp_reorder_interval_median` - Reorder timing

### Priority 2 Features (High Impact):
5. `qty_consistency_score` - Prediction confidence
6. `regularity_ratio` - Customer loyalty
7. `last_3_purchases_avg` - Recent behavior
8. `is_overdue` - Urgency signal

### Priority 3 Features (Medium Impact):
9. `qty_elasticity` - Price sensitivity
10. `purchases_in_last_4w` - Activity level
11. `qty_trend` - Growth/decline pattern
12. `discount_buyer_flag` - Buying pattern

---

## Expected Improvements

### Quantity MAE Reduction:
- Current: 1.31 (1w), 2.08 (2w)
- Target: 0.50-0.70 (1w), 0.80-1.20 (2w)
- Expected improvement: **40-50% reduction in quantity MAE**

### Why These Features Work:

1. **Reorder Intelligence**: Captures temporal patterns in quantity needs
2. **Depletion Logic**: Models inventory consumption behavior
3. **Consistency Scoring**: Quantifies prediction confidence
4. **Elasticity**: Captures price-driven quantity variations

---

## Implementation Notes

### Feature Engineering Pipeline:
Located in: [`scripts/feature_engineering.py`](../scripts/feature_engineering.py:1)

**Modified Methods**:
1. [`create_customer_product_features()`](../scripts/feature_engineering.py:135) - Reorder intelligence
2. [`create_rolling_features()`](../scripts/feature_engineering.py:279) - Depletion logic
3. [`create_price_features()`](../scripts/feature_engineering.py:356) - Elasticity analysis

### Usage:
```python
from scripts.feature_engineering import FeatureEngineer

# Initialize
fe = FeatureEngineer(train_df, test_df)

# Engineer features
train_features = fe.engineer_features(train_df, is_train=True)
test_features = fe.engineer_features(test_df, is_train=False)

# Get feature columns
feature_cols = fe.get_feature_columns(train_features)
```

---

## Next Steps

1. ✅ Implement enhanced features
2. 🔄 Test feature generation on sample data
3. ⏳ Retrain XGBoost model with new features
4. ⏳ Compare MAE scores (before vs. after)
5. ⏳ Feature importance analysis
6. ⏳ Submit improved predictions

---

## References

**Analysis Source**: Leader benchmark analysis showing 3-6x quantity MAE gap
**Key Insight**: "Feature engineering, not model complexity, is the issue"
**Focus Area**: Quantity prediction (purchase prediction already competitive)
