"""
Comprehensive Feature Engineering for Farm to Feed Shopping Basket Recommendation
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta


class FeatureEngineer:
    """
    Feature engineering pipeline for shopping basket recommendation.
    
    Features are organized into categories:
    1. Time-based features
    2. Customer behavior features
    3. Product features
    4. Customer-Product interaction features
    5. Rolling window features
    6. Lag features
    7. Price features
    8. Categorical features
    """
    
    def __init__(self, train_df, test_df=None):
        """
        Initialize feature engineer with training and optional test data.
        
        Args:
            train_df: Training dataframe
            test_df: Test dataframe (optional)
        """
        self.train = train_df.copy()
        self.test = test_df.copy() if test_df is not None else None
        
        # Convert dates
        self.train['week_start'] = pd.to_datetime(self.train['week_start'])
        self.train['customer_created_at'] = pd.to_datetime(self.train['customer_created_at'])
        
        if self.test is not None:
            self.test['week_start'] = pd.to_datetime(self.test['week_start'])
            self.test['customer_created_at'] = pd.to_datetime(self.test['customer_created_at'])
    
    def create_time_features(self, df):
        """
        Create time-based features.
        
        Features:
        - Week of year, month, quarter
        - Days since customer registration
        - Is weekend, is month end
        """
        df = df.copy()
        
        # Ensure dates are datetime (in case df is a fresh sample)
        df['week_start'] = pd.to_datetime(df['week_start'])
        df['customer_created_at'] = pd.to_datetime(df['customer_created_at'])
        
        # Extract time components
        df['week_of_year'] = df['week_start'].dt.isocalendar().week
        df['month'] = df['week_start'].dt.month
        df['quarter'] = df['week_start'].dt.quarter
        df['day_of_week'] = df['week_start'].dt.dayofweek
        
        # Days since customer registration
        df['days_since_registration'] = (df['week_start'] - df['customer_created_at']).dt.days
        df['weeks_since_registration'] = df['days_since_registration'] / 7
        
        # Customer age buckets
        df['customer_age_bucket'] = pd.cut(
            df['weeks_since_registration'], 
            bins=[0, 4, 8, 12, 26, 52, np.inf],
            labels=['0-4w', '4-8w', '8-12w', '12-26w', '26-52w', '52w+']
        )
        
        # Cyclical encoding for week and month (helps with seasonality)
        df['week_sin'] = np.sin(2 * np.pi * df['week_of_year'] / 52)
        df['week_cos'] = np.cos(2 * np.pi * df['week_of_year'] / 52)
        df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
        df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)
        
        return df
    
    def create_customer_features(self, df):
        """
        Create customer-level aggregated features.
        Computed from training data and merged into target dataframe.
        """
        # Compute aggregations from training data (which has transaction columns)
        customer_agg = self.train.groupby('customer_id').agg({
            'spend_this_week': ['sum', 'mean', 'std'],
            'qty_this_week': ['sum', 'mean', 'std'],
            'num_orders_week': ['sum', 'mean'],
            'product_unit_variant_id': 'nunique',
            'week_start': 'count'
        }).reset_index()
        
        customer_agg.columns = ['customer_id',
                                'customer_total_spend', 'customer_avg_spend', 'customer_std_spend',
                                'customer_total_qty', 'customer_avg_qty', 'customer_std_qty',
                                'customer_total_orders', 'customer_avg_orders',
                                'customer_unique_products', 'customer_total_records']
        
        # Customer purchase frequency
        customer_agg['customer_purchase_frequency'] = customer_agg['customer_total_records'] / (customer_agg['customer_unique_products'] + 1)
        
        # Merge into target dataframe
        df = df.merge(customer_agg, on='customer_id', how='left')
        
        return df
    
    def create_product_features(self, df):
        """
        Create product-level aggregated features.
        Computed from training data and merged into target dataframe.
        """
        # Compute aggregations from training data
        product_agg = self.train.groupby('product_unit_variant_id').agg({
            'purchased_this_week': ['sum', 'mean'],
            'qty_this_week': ['sum', 'mean', 'std'],
            'selling_price': ['mean', 'std'],
            'customer_id': 'nunique'
        }).reset_index()
        
        product_agg.columns = ['product_unit_variant_id',
                               'product_total_purchases', 'product_purchase_rate',
                               'product_total_qty', 'product_avg_qty', 'product_std_qty',
                               'product_avg_price', 'product_std_price',
                               'product_unique_customers']
        
        # Product popularity score
        product_agg['product_popularity'] = product_agg['product_total_purchases'] / (product_agg['product_unique_customers'] + 1)
        
        # Merge into target dataframe
        df = df.merge(product_agg, on='product_unit_variant_id', how='left')
        
        return df
    
    def create_customer_product_features(self, df):
        """
        Create customer-product interaction features (RFM + Reorder Intelligence).
        Computed from training data and merged into target dataframe.
        """
        # Compute aggregations from training data
        cp_agg = self.train.groupby(['customer_id', 'product_unit_variant_id']).agg({
            'purchased_this_week': ['sum', 'mean'],
            'qty_this_week': ['sum', 'mean', 'std', 'min', 'max'],
            'spend_this_week': ['sum', 'mean'],
            'num_orders_week': ['sum', 'mean'],
            'week_start': ['count', 'min', 'max']
        }).reset_index()
        
        cp_agg.columns = ['customer_id', 'product_unit_variant_id',
                          'cp_total_purchases', 'cp_purchase_rate',
                          'cp_total_qty', 'cp_avg_qty', 'cp_std_qty', 'cp_min_qty', 'cp_max_qty',
                          'cp_total_spend', 'cp_avg_spend',
                          'cp_total_orders', 'cp_avg_orders',
                          'cp_num_records', 'cp_first_purchase', 'cp_last_purchase']
        
        # Convert to datetime
        cp_agg['cp_first_purchase'] = pd.to_datetime(cp_agg['cp_first_purchase'])
        cp_agg['cp_last_purchase'] = pd.to_datetime(cp_agg['cp_last_purchase'])
        
        # === CRITICAL: Reorder Interval Intelligence ===
        # Calculate median/mode quantity (more stable than mean for reorders)
        qty_stats = self.train[self.train['purchased_this_week'] == 1].groupby(
            ['customer_id', 'product_unit_variant_id']
        )['qty_this_week'].agg([
            ('cp_qty_median', 'median'),
            ('cp_qty_mode', lambda x: x.mode()[0] if len(x.mode()) > 0 else x.median())
        ]).reset_index()
        cp_agg = cp_agg.merge(qty_stats, on=['customer_id', 'product_unit_variant_id'], how='left')
        
        # Calculate reorder intervals (days between purchases)
        purchase_data = self.train[self.train['purchased_this_week'] == 1].copy()
        purchase_data = purchase_data.sort_values(['customer_id', 'product_unit_variant_id', 'week_start'])
        
        # Get time differences between consecutive purchases
        purchase_data['days_to_next_purchase'] = purchase_data.groupby(
            ['customer_id', 'product_unit_variant_id']
        )['week_start'].diff().dt.days
        
        reorder_intervals = purchase_data.groupby(['customer_id', 'product_unit_variant_id']).agg({
            'days_to_next_purchase': ['median', 'std', 'mean']
        }).reset_index()
        reorder_intervals.columns = ['customer_id', 'product_unit_variant_id',
                                     'cp_reorder_interval_median', 'cp_reorder_interval_std',
                                     'cp_reorder_interval_mean']
        
        cp_agg = cp_agg.merge(reorder_intervals, on=['customer_id', 'product_unit_variant_id'], how='left')
        
        # === Quantity Consistency Score ===
        # Percentage of purchases within ±20% of mode quantity
        def calc_consistency(group):
            if len(group) == 0:
                return 0.0
            mode_qty = group.mode()[0] if len(group.mode()) > 0 else group.median()
            within_range = ((group >= mode_qty * 0.8) & (group <= mode_qty * 1.2)).sum()
            return within_range / len(group)
        
        qty_consistency = purchase_data.groupby(['customer_id', 'product_unit_variant_id'])['qty_this_week'].apply(
            calc_consistency
        ).reset_index()
        qty_consistency.columns = ['customer_id', 'product_unit_variant_id', 'qty_consistency_score']
        
        cp_agg = cp_agg.merge(qty_consistency, on=['customer_id', 'product_unit_variant_id'], how='left')
        
        # === Purchase Regularity ===
        # Calculate weeks active in last 8 weeks
        def calc_regularity(group):
            result = {}
            # Purchase streak (consecutive weeks with purchase from latest)
            streak = 0
            for val in reversed(group['purchased_this_week'].values):
                if val == 1:
                    streak += 1
                else:
                    break
            result['cp_purchase_streak'] = streak
            
            # Regularity ratio: purchases / weeks since first purchase
            weeks_span = (group['week_start'].max() - group['week_start'].min()).days / 7 + 1
            result['regularity_ratio'] = group['purchased_this_week'].sum() / max(weeks_span, 1)
            
            return pd.Series(result)
        
        regularity_stats = self.train.groupby(['customer_id', 'product_unit_variant_id']).apply(
            calc_regularity
        ).reset_index()
        
        cp_agg = cp_agg.merge(regularity_stats, on=['customer_id', 'product_unit_variant_id'], how='left')
        
        # Merge into target dataframe
        df = df.merge(cp_agg, on=['customer_id', 'product_unit_variant_id'], how='left')
        
        # === Recency features ===
        df['cp_days_since_last_purchase'] = (df['week_start'] - df['cp_last_purchase']).dt.days
        df['cp_days_since_first_purchase'] = (df['week_start'] - df['cp_first_purchase']).dt.days
        df['cp_weeks_since_last_purchase'] = df['cp_days_since_last_purchase'] / 7
        
        # === Reorder Cycle Position (CRITICAL) ===
        # Position in reorder cycle: 0.0 = just bought, 1.0 = due to reorder, >1.0 = overdue
        df['reorder_cycle_position'] = df['cp_days_since_last_purchase'] / (df['cp_reorder_interval_median'] + 1e-5)
        df['is_overdue'] = (df['reorder_cycle_position'] > 1.0).astype(int)
        
        # === Purchase regularity indicators ===
        df['cp_qty_cv'] = df['cp_std_qty'] / (df['cp_avg_qty'] + 1e-5)
        df['is_regular_buyer'] = (df['regularity_ratio'] > 0.5).astype(int)
        
        return df
    
    def create_lag_features(self, df, lags=[1, 2, 3, 4]):
        """
        Create lag features from training data only.
        For test data, these will be NaN (expected - no historical transaction data).
        """
        # Only compute lags if we have transaction columns (i.e., this is train data)
        if 'qty_this_week' not in df.columns:
            # For test data, create empty lag columns
            for lag in lags:
                df[f'qty_lag_{lag}w'] = np.nan
                df[f'purchased_lag_{lag}w'] = np.nan
                df[f'spend_lag_{lag}w'] = np.nan
            df['qty_momentum_1w'] = np.nan
            df['qty_momentum_2w'] = np.nan
            return df
        
        df = df.copy()
        df = df.sort_values(['customer_id', 'product_unit_variant_id', 'week_start'])
        
        for lag in lags:
            df[f'qty_lag_{lag}w'] = df.groupby(['customer_id', 'product_unit_variant_id'])['qty_this_week'].shift(lag)
            df[f'purchased_lag_{lag}w'] = df.groupby(['customer_id', 'product_unit_variant_id'])['purchased_this_week'].shift(lag)
            df[f'spend_lag_{lag}w'] = df.groupby(['customer_id', 'product_unit_variant_id'])['spend_this_week'].shift(lag)
        
        # Calculate momentum
        if len(lags) >= 2:
            df['qty_momentum_1w'] = df[f'qty_lag_{lags[0]}w'] - df[f'qty_lag_{lags[1]}w']
            df['qty_momentum_2w'] = df[f'qty_lag_{lags[1]}w'] - df[f'qty_lag_{lags[2]}w'] if len(lags) >= 3 else 0
        
        return df
    
    def create_rolling_features(self, df, windows=[2, 4, 8]):
        """
        Create rolling window features from training data only.
        For test data, these will be NaN.
        
        ENHANCED: Added cumulative quantities for depletion logic.
        """
        # Only compute rolling features if we have transaction columns
        if 'qty_this_week' not in df.columns:
            # For test data, create empty rolling columns
            for window in windows:
                df[f'qty_rolling_mean_{window}w'] = np.nan
                df[f'qty_rolling_std_{window}w'] = np.nan
                df[f'qty_rolling_max_{window}w'] = np.nan
                df[f'qty_rolling_sum_{window}w'] = np.nan  # NEW: Cumulative quantity
                df[f'purchase_rate_{window}w'] = np.nan
                df[f'purchases_count_{window}w'] = np.nan  # NEW: Purchase event count
                df[f'spend_rolling_mean_{window}w'] = np.nan
            # Additional depletion features
            df['cumulative_qty_last_2w'] = np.nan
            df['cumulative_qty_last_4w'] = np.nan
            df['purchases_in_last_4w'] = np.nan
            df['cp_weeks_active_last_8w'] = np.nan
            df['last_3_purchases_avg'] = np.nan
            df['qty_trend'] = np.nan
            return df
        
        df = df.copy()
        df = df.sort_values(['customer_id', 'product_unit_variant_id', 'week_start'])
        
        for window in windows:
            df[f'qty_rolling_mean_{window}w'] = df.groupby(['customer_id', 'product_unit_variant_id'])['qty_this_week'].transform(
                lambda x: x.rolling(window=window, min_periods=1).mean()
            )
            df[f'qty_rolling_std_{window}w'] = df.groupby(['customer_id', 'product_unit_variant_id'])['qty_this_week'].transform(
                lambda x: x.rolling(window=window, min_periods=1).std()
            )
            df[f'qty_rolling_max_{window}w'] = df.groupby(['customer_id', 'product_unit_variant_id'])['qty_this_week'].transform(
                lambda x: x.rolling(window=window, min_periods=1).max()
            )
            # === CRITICAL: Cumulative quantity for depletion logic ===
            df[f'qty_rolling_sum_{window}w'] = df.groupby(['customer_id', 'product_unit_variant_id'])['qty_this_week'].transform(
                lambda x: x.rolling(window=window, min_periods=1).sum()
            )
            df[f'purchase_rate_{window}w'] = df.groupby(['customer_id', 'product_unit_variant_id'])['purchased_this_week'].transform(
                lambda x: x.rolling(window=window, min_periods=1).mean()
            )
            # === NEW: Purchase event count (frequency) ===
            df[f'purchases_count_{window}w'] = df.groupby(['customer_id', 'product_unit_variant_id'])['purchased_this_week'].transform(
                lambda x: x.rolling(window=window, min_periods=1).sum()
            )
            df[f'spend_rolling_mean_{window}w'] = df.groupby(['customer_id', 'product_unit_variant_id'])['spend_this_week'].transform(
                lambda x: x.rolling(window=window, min_periods=1).mean()
            )
        
        # === CRITICAL: Depletion/Inventory Logic ===
        # If bought a lot recently, probably still have stock → predict lower qty
        # If bought nothing recently, probably running out → predict higher qty
        df['cumulative_qty_last_2w'] = df['qty_rolling_sum_2w']
        df['cumulative_qty_last_4w'] = df['qty_rolling_sum_4w']
        df['purchases_in_last_4w'] = df['purchases_count_4w']
        df['cp_weeks_active_last_8w'] = df['purchases_count_8w']
        
        # === Recent quantity pattern (adapts faster than historical avg) ===
        df['last_3_purchases_avg'] = df.groupby(['customer_id', 'product_unit_variant_id'])['qty_this_week'].transform(
            lambda x: x.rolling(window=3, min_periods=1).mean()
        )
        
        # === Quantity Trend ===
        # Linear trend: is the customer ordering more or less over time?
        def calc_trend(x):
            if len(x) < 2:
                return 0.0
            try:
                # Simple linear regression slope
                idx = np.arange(len(x))
                slope = np.polyfit(idx, x, 1)[0] if len(x) > 1 else 0.0
                return slope
            except:
                return 0.0
        
        df['qty_trend'] = df.groupby(['customer_id', 'product_unit_variant_id'])['qty_this_week'].transform(
            lambda x: x.rolling(window=8, min_periods=2).apply(calc_trend, raw=True)
        )
        
        return df
    
    def create_price_features(self, df):
        """
        Create price-related features with elasticity analysis.
        
        ENHANCED: Added price-quantity elasticity and discount buying patterns.
        """
        df = df.copy()
        
        # Price per unit (only if we have transaction data)
        if 'spend_this_week' in df.columns and 'qty_this_week' in df.columns:
            df['unit_price'] = df['spend_this_week'] / (df['qty_this_week'] + 1e-5)
        else:
            df['unit_price'] = np.nan
        
        # Price relative to product average (requires product_avg_price from create_product_features)
        if 'product_avg_price' in df.columns and 'selling_price' in df.columns:
            df['price_vs_product_avg'] = df['selling_price'] / (df['product_avg_price'] + 1e-5)
            # Binary: is this a discount purchase?
            df['bought_at_discount'] = (df['selling_price'] < df['product_avg_price']).astype(int)
        else:
            df['price_vs_product_avg'] = np.nan
            df['bought_at_discount'] = np.nan
        
        # Price rank within product grade (if selling_price exists)
        if 'selling_price' in df.columns:
            df['price_rank'] = df.groupby(['product_id', 'grade_name'])['selling_price'].rank(pct=True)
        else:
            df['price_rank'] = np.nan
        
        # Price change (only for training data with historical prices)
        if 'selling_price' in df.columns:
            df = df.sort_values(['customer_id', 'product_unit_variant_id', 'week_start'])
            df['price_change'] = df.groupby(['customer_id', 'product_unit_variant_id'])['selling_price'].diff()
            df['price_change_pct'] = df['price_change'] / (df['selling_price'] + 1e-5)
        else:
            df['price_change'] = np.nan
            df['price_change_pct'] = np.nan
        
        # === CRITICAL: Price-Quantity Elasticity ===
        # Calculate correlation between price changes and quantity changes per customer-product
        if 'qty_this_week' in df.columns and 'selling_price' in df.columns:
            df = df.sort_values(['customer_id', 'product_unit_variant_id', 'week_start'])
            
            # Quantity change
            df['qty_change'] = df.groupby(['customer_id', 'product_unit_variant_id'])['qty_this_week'].diff()
            
            # Calculate elasticity (correlation) for each customer-product pair
            def calc_elasticity(group):
                if len(group) < 3:
                    return 0.0
                try:
                    price_change = group['price_change'].fillna(0)
                    qty_change = group['qty_change'].fillna(0)
                    
                    # Only calculate if there's variation
                    if price_change.std() > 0 and qty_change.std() > 0:
                        corr = np.corrcoef(price_change, qty_change)[0, 1]
                        return corr if not np.isnan(corr) else 0.0
                    return 0.0
                except:
                    return 0.0
            
            elasticity = self.train.groupby(['customer_id', 'product_unit_variant_id']).apply(
                calc_elasticity
            ).reset_index()
            elasticity.columns = ['customer_id', 'product_unit_variant_id', 'qty_elasticity']
            
            # Merge elasticity back to dataframe
            df = df.merge(elasticity, on=['customer_id', 'product_unit_variant_id'], how='left')
            
            # === Discount Buyer Analysis ===
            # Does the customer primarily buy when on discount?
            discount_purchases = self.train[self.train['purchased_this_week'] == 1].copy()
            if 'product_avg_price' in discount_purchases.columns:
                discount_purchases['is_discount'] = (discount_purchases['selling_price'] < discount_purchases['product_avg_price']).astype(int)
                
                discount_pattern = discount_purchases.groupby(['customer_id', 'product_unit_variant_id']).agg({
                    'is_discount': 'mean'
                }).reset_index()
                discount_pattern.columns = ['customer_id', 'product_unit_variant_id', 'discount_buyer_ratio']
                
                df = df.merge(discount_pattern, on=['customer_id', 'product_unit_variant_id'], how='left')
                
                # Binary flag: discount buyer (>50% purchases at discount)
                df['discount_buyer_flag'] = (df['discount_buyer_ratio'] > 0.5).astype(int)
            else:
                df['discount_buyer_ratio'] = np.nan
                df['discount_buyer_flag'] = np.nan
        else:
            df['qty_change'] = np.nan
            df['qty_elasticity'] = np.nan
            df['discount_buyer_ratio'] = np.nan
            df['discount_buyer_flag'] = np.nan
        
        return df
    
    def create_category_features(self, df):
        """
        Create categorical aggregation features.
        Computed from training data and merged into target dataframe.
        """
        # Customer category aggregations from training data
        cat_agg = self.train.groupby('customer_category').agg({
            'qty_this_week': ['mean', 'std'],
            'spend_this_week': 'mean',
            'purchased_this_week': 'mean'
        }).reset_index()
        
        cat_agg.columns = ['customer_category',
                          'cat_avg_qty', 'cat_std_qty',
                          'cat_avg_spend', 'cat_purchase_rate']
        
        df = df.merge(cat_agg, on='customer_category', how='left')
        
        # Grade aggregations from training data
        grade_agg = self.train.groupby('grade_name').agg({
            'qty_this_week': 'mean',
            'selling_price': 'mean'
        }).reset_index()
        
        grade_agg.columns = ['grade_name', 'grade_avg_qty', 'grade_avg_price']
        
        df = df.merge(grade_agg, on='grade_name', how='left')
        
        return df
    
    def engineer_features(self, df, is_train=True):
        """
        Apply all feature engineering steps.
        
        Args:
            df: Input dataframe
            is_train: Whether this is training data (affects lag features)
        
        Returns:
            DataFrame with all engineered features
        """
        print("Creating time features...")
        df = self.create_time_features(df)
        
        print("Creating customer features...")
        df = self.create_customer_features(df)
        
        print("Creating product features...")
        df = self.create_product_features(df)
        
        print("Creating customer-product interaction features...")
        df = self.create_customer_product_features(df)
        
        print("Creating lag features...")
        df = self.create_lag_features(df)
        
        print("Creating rolling window features...")
        df = self.create_rolling_features(df)
        
        print("Creating price features...")
        df = self.create_price_features(df)
        
        print("Creating category features...")
        df = self.create_category_features(df)
        
        return df
    
    def get_feature_columns(self, df):
        """
        Get list of numeric feature columns only (excluding targets and identifiers).
        Also excludes transaction columns that won't be available in test data.
        """
        exclude_cols = ['ID', 'customer_id', 'product_unit_variant_id', 'week_start',
                       'customer_created_at', 'product_id', 'product_grade_variant_id',
                       'Target_qty_next_1w', 'Target_purchase_next_1w',
                       'Target_qty_next_2w', 'Target_purchase_next_2w',
                       'cp_first_purchase', 'cp_last_purchase',
                       'customer_age_bucket', 'grade_name', 'unit_name',
                       'customer_category', 'customer_status',
                       # Transaction columns not available in test data
                       'qty_this_week', 'num_orders_week', 'spend_this_week',
                       'purchased_this_week', 'selling_price']
        
        # Get only numeric columns for modeling
        feature_cols = [col for col in df.columns
                       if col not in exclude_cols and df[col].dtype in ['int64', 'float64']]
        
        return feature_cols


if __name__ == "__main__":
    # Example usage
    print("Loading data...")
    train = pd.read_csv('../data/Train.csv')
    test = pd.read_csv('../data/Test.csv')
    
    print(f"Train shape: {train.shape}")
    print(f"Test shape: {test.shape}")
    
    # Initialize feature engineer
    fe = FeatureEngineer(train, test)
    
    # Engineer features on a sample for testing
    print("\nEngineering features on sample data...")
    train_sample = train.head(10000)
    train_engineered = fe.engineer_features(train_sample, is_train=True)
    
    print(f"\nOriginal features: {train.shape[1]}")
    print(f"Engineered features: {train_engineered.shape[1]}")
    print(f"\nNew feature columns: {len(fe.get_feature_columns(train_engineered))}")
    
    print("\nFeature engineering complete!")
