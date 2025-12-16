# Feature Engineering Documentation

## Overview

This document describes the comprehensive feature engineering strategy for the Farm to Feed Shopping Basket Recommendation Challenge.

## Problem Context

**Goal**: Predict future shopping baskets to recommend better fresh produce purchases.

**Task**: 
- Predict likelihood of purchase in 7 and 14 days (Classification - AUC)
- Predict quantity of each product to purchase (Regression - MAE)

**Evaluation**: 50% AUC + 50% MAE

## Feature Categories

### 1. Time-Based Features

Understanding temporal patterns is crucial for predicting shopping behavior.

**Features Created:**
- `week_of_year`: Week number (1-52) for seasonal patterns
- `month`: Month number (1-12)
- `quarter`: Quarter of the year (1-4)
- `day_of_week`: Day of the week (0-6)
- `days_since_registration`: Days since customer registered
- `weeks_since_registration`: Weeks since customer registered
- `customer_age_bucket`: Categorical buckets for customer tenure
- `week_sin`, `week_cos`: Cyclical encoding for week (handles seasonality)
- `month_sin`, `month_cos`: Cyclical encoding for month

**Rationale**: 
- Cyclical encoding preserves the continuity of time (week 52 is close to week 1)
- Customer tenure helps identify new vs. established customers
- Seasonality is critical for fresh produce

### 2. Customer-Level Features

Aggregate customer behavior across all products and time.

**Features Created:**
- `customer_total_spend`: Total lifetime spend
- `customer_avg_spend`: Average spend per week
- `customer_std_spend`: Standard deviation of spend (variability)
- `customer_total_qty`: Total quantity purchased
- `customer_avg_qty`: Average quantity per purchase
- `customer_std_qty`: Standard deviation of quantity
- `customer_total_orders`: Total number of orders
- `customer_avg_orders`: Average orders per week
- `customer_unique_products`: Number of unique products purchased
- `customer_total_records`: Total customer-product-week records
- `customer_purchase_frequency`: Average weeks between purchases

**Rationale**:
- Identifies high-value vs. low-value customers
- Purchase consistency helps predict future behavior
- Product diversity indicates customer engagement

### 3. Product-Level Features

Understanding product popularity and characteristics.

**Features Created:**
- `product_total_purchases`: Total times product was purchased
- `product_purchase_rate`: Percentage of times product was purchased when available
- `product_total_qty`: Total quantity sold
- `product_avg_qty`: Average quantity per purchase
- `product_std_qty`: Standard deviation of quantity
- `product_avg_price`: Average product price
- `product_std_price`: Price variability
- `product_unique_customers`: Number of unique customers
- `product_popularity`: Purchases per unique customer

**Rationale**:
- Popular products are more likely to be repurchased
- Price stability indicates product maturity
- Customer base size indicates market acceptance

### 4. Customer-Product Interaction Features (RFM)

The most important features - how each customer interacts with each product.

**Features Created:**
- `cp_total_purchases`: Total purchases of this product by this customer
- `cp_purchase_rate`: Purchase rate for this customer-product pair
- `cp_total_qty`: Total quantity purchased
- `cp_avg_qty`: Average quantity per purchase
- `cp_std_qty`: Standard deviation of quantity
- `cp_min_qty`, `cp_max_qty`: Min and max quantity purchased
- `cp_total_spend`: Total spend on this product
- `cp_avg_spend`: Average spend per purchase
- `cp_total_orders`: Total orders containing this product
- `cp_avg_orders`: Average orders per week
- `cp_num_records`: Number of weeks with this product
- `cp_first_purchase`: Date of first purchase
- `cp_last_purchase`: Date of last purchase
- `cp_days_since_last_purchase`: **Recency** - days since last purchase
- `cp_days_since_first_purchase`: Customer-product relationship duration
- `cp_qty_cv`: Coefficient of variation (consistency metric)

**Rationale**:
- **RFM Analysis**: Recency, Frequency, Monetary value are proven predictors
- Recent purchases strongly predict future purchases
- Purchase consistency indicates habit formation
- Quantity patterns show customer needs

### 5. Lag Features

Historical values from previous weeks.

**Features Created (for lags 1, 2, 3, 4 weeks):**
- `qty_lag_{n}w`: Quantity purchased n weeks ago
- `purchased_lag_{n}w`: Whether purchased n weeks ago
- `spend_lag_{n}w`: Spend n weeks ago
- `qty_momentum_1w`: Difference between lag 1 and lag 2 (trend)
- `qty_momentum_2w`: Difference between lag 2 and lag 3 (trend)

**Rationale**:
- Recent purchase history is the strongest predictor
- Momentum captures increasing/decreasing trends
- Different lags capture different purchase frequencies (weekly, bi-weekly, monthly)

### 6. Rolling Window Features

Smoothed statistics over time windows.

**Features Created (for windows 2, 4, 8 weeks):**
- `qty_rolling_mean_{n}w`: Average quantity over n weeks
- `qty_rolling_std_{n}w`: Standard deviation over n weeks
- `qty_rolling_max_{n}w`: Maximum quantity over n weeks
- `purchase_rate_{n}w`: Purchase rate over n weeks
- `spend_rolling_mean_{n}w`: Average spend over n weeks

**Rationale**:
- Smooths out noise in weekly data
- Captures short-term (2w), medium-term (4w), and long-term (8w) trends
- Rolling purchase rate shows habit strength
- Multiple windows capture different customer behaviors

### 7. Price Features

Price-related features and price sensitivity.

**Features Created:**
- `unit_price`: Actual price per unit paid
- `price_vs_product_avg`: Current price relative to product average
- `price_rank`: Percentile rank of price within product-grade
- `price_change`: Change in price from previous purchase

**Rationale**:
- Price changes affect purchase decisions
- Relative pricing shows if customer is getting a deal
- Price rank identifies premium vs. budget products
- Fresh produce prices vary with supply/demand

### 8. Categorical Aggregation Features

Aggregate statistics by category segments.

**Features Created:**
- `cat_avg_qty`: Average quantity for customer category
- `cat_std_qty`: Standard deviation for customer category
- `cat_avg_spend`: Average spend for customer category
- `cat_purchase_rate`: Purchase rate for customer category
- `grade_avg_qty`: Average quantity for this product grade
- `grade_avg_price`: Average price for this product grade

**Rationale**:
- Different customer categories have different buying patterns
- Retailers buy different quantities than restaurants
- Product grades have different price points and quantities
- Category norms help impute missing values

## Feature Importance Expectations

**Expected Most Important Features:**
1. **RFM Features**: `cp_days_since_last_purchase`, `cp_purchase_rate`, `cp_avg_qty`
2. **Lag Features**: `qty_lag_1w`, `purchased_lag_1w`, `qty_lag_2w`
3. **Rolling Features**: `qty_rolling_mean_4w`, `purchase_rate_4w`
4. **Customer Features**: `customer_avg_qty`, `customer_purchase_frequency`
5. **Product Features**: `product_popularity`, `product_purchase_rate`

## Implementation Notes

### Handling Missing Values

- Lag features will have NaN for early records (by design)
- Use `-999` or separate "missing" category for categorical features
- Consider using `fillna(0)` for rolling features in early periods

### Categorical Encoding

The script outputs numerical features. For the actual model, consider:
- **One-hot encoding** for: `customer_category`, `customer_status`, `grade_name`, `unit_name`
- **Label encoding** for: `customer_age_bucket`
- **Target encoding** for high-cardinality: `product_id`, `customer_id`

### Feature Scaling

- Tree-based models (XGBoost, LightGBM): No scaling needed
- Neural networks: StandardScaler or MinMaxScaler recommended
- Linear models: StandardScaler recommended

### Time-Series Considerations

**Critical**: When creating train/validation splits:
- Use time-based split (e.g., last 2-4 weeks for validation)
- Never use future data to create features for past data
- Ensure lag and rolling features only use past information

### Performance Optimization

For large datasets:
1. Process in chunks by customer_id or week_start
2. Use `category` dtype for categorical columns
3. Use `float32` instead of `float64` where precision is not critical
4. Consider Dask or Polars for datasets > 10GB

## Usage Example

```python
from feature_engineering import FeatureEngineer

# Load data
train = pd.read_csv('data/Train.csv')
test = pd.read_csv('data/Test.csv')

# Initialize feature engineer
fe = FeatureEngineer(train, test)

# Engineer features
train_features = fe.engineer_features(train, is_train=True)
test_features = fe.engineer_features(test, is_train=False)

# Get feature columns
feature_cols = fe.get_feature_columns(train_features)

# Train model
X_train = train_features[feature_cols]
y_train_qty = train_features['Target_qty_next_1w']
y_train_purchase = train_features['Target_purchase_next_1w']
```

## Next Steps

1. **Feature Selection**: Use feature importance from tree models to reduce dimensionality
2. **Interaction Features**: Create interaction terms for top features
3. **Embeddings**: Consider learning embeddings for customer_id and product_id
4. **Domain Features**: 
   - Basket composition (what products are bought together)
   - Substitution patterns (grade switching)
   - Seasonal produce indicators
5. **Advanced Time Features**:
   - Fourier transforms for complex seasonality
   - Holiday indicators
   - Weather data (if available)

## References

- RFM Analysis: https://en.wikipedia.org/wiki/RFM_(market_research)
- Time Series Features: https://www.kaggle.com/competitions/m5-forecasting-accuracy
- Cyclical Features: https://ianlondon.github.io/blog/encoding-cyclical-features-24hour-time/
