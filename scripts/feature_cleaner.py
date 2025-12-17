"""
Feature Cleaner - Remove noisy/redundant features based on EDA insights.
"""

import pandas as pd
import numpy as np
from pathlib import Path


class FeatureCleaner:
    """Clean feature set by removing problematic features identified in EDA."""
    
    def __init__(self, missing_threshold=80, variance_threshold=0.01, correlation_threshold=0.9):
        """
        Initialize feature cleaner.
        
        Args:
            missing_threshold: Remove features with more than this % missing
            variance_threshold: Remove features with variance below this
            correlation_threshold: Remove one from pairs with correlation above this
        """
        self.missing_threshold = missing_threshold
        self.variance_threshold = variance_threshold
        self.correlation_threshold = correlation_threshold
        
        # Features to remove (from EDA analysis)
        self.features_to_remove = set()
        self.removal_reasons = {}
    
    def identify_high_missing_features(self, df, feature_cols):
        """Identify features with high missing rates."""
        missing_pct = (df[feature_cols].isnull().sum() / len(df) * 100)
        high_missing = missing_pct[missing_pct > self.missing_threshold].index.tolist()
        
        for feature in high_missing:
            self.features_to_remove.add(feature)
            self.removal_reasons[feature] = f"High missing rate: {missing_pct[feature]:.1f}%"
        
        return high_missing
    
    def identify_low_variance_features(self, df, feature_cols):
        """Identify features with very low variance."""
        variances = df[feature_cols].var()
        low_var = variances[variances < self.variance_threshold].index.tolist()
        
        for feature in low_var:
            self.features_to_remove.add(feature)
            self.removal_reasons[feature] = f"Low variance: {variances[feature]:.6f}"
        
        return low_var
    
    def identify_redundant_features(self, df, feature_cols, target_col=None):
        """
        Identify redundant features from highly correlated pairs.
        Keep the feature with higher target correlation if target is provided.
        """
        # Calculate correlation matrix
        corr_matrix = df[feature_cols].corr().abs()
        
        # Find highly correlated pairs
        redundant_features = []
        processed_pairs = set()
        
        for i in range(len(corr_matrix.columns)):
            for j in range(i+1, len(corr_matrix.columns)):
                feat_i = corr_matrix.columns[i]
                feat_j = corr_matrix.columns[j]
                
                # Skip if already processed
                if (feat_i, feat_j) in processed_pairs or (feat_j, feat_i) in processed_pairs:
                    continue
                
                if corr_matrix.iloc[i, j] > self.correlation_threshold:
                    processed_pairs.add((feat_i, feat_j))
                    
                    # Decide which to remove
                    if target_col and target_col in df.columns:
                        # Keep feature with higher target correlation
                        valid_data_i = df[[feat_i, target_col]].dropna()
                        valid_data_j = df[[feat_j, target_col]].dropna()
                        
                        if len(valid_data_i) > 100 and len(valid_data_j) > 100:
                            corr_i = abs(valid_data_i[feat_i].corr(valid_data_i[target_col]))
                            corr_j = abs(valid_data_j[feat_j].corr(valid_data_j[target_col]))
                            
                            if corr_i > corr_j:
                                to_remove = feat_j
                                to_keep = feat_i
                            else:
                                to_remove = feat_i
                                to_keep = feat_j
                        else:
                            # Default: remove second feature
                            to_remove = feat_j
                            to_keep = feat_i
                    else:
                        # Default: remove second feature
                        to_remove = feat_j
                        to_keep = feat_i
                    
                    redundant_features.append(to_remove)
                    self.features_to_remove.add(to_remove)
                    self.removal_reasons[to_remove] = f"Redundant with {to_keep} (corr: {corr_matrix.iloc[i, j]:.3f})"
        
        return redundant_features
    
    def identify_weak_features(self, df, feature_cols, target_col, weak_threshold=0.01):
        """Identify features with very weak correlation to target."""
        weak_features = []
        
        for feature in feature_cols:
            try:
                valid_data = df[[feature, target_col]].dropna()
                if len(valid_data) > 100:
                    corr = abs(valid_data[feature].corr(valid_data[target_col]))
                    if corr < weak_threshold:
                        weak_features.append(feature)
                        self.features_to_remove.add(feature)
                        self.removal_reasons[feature] = f"Weak target correlation: {corr:.4f}"
            except:
                pass
        
        return weak_features
    
    def get_clean_features(self, all_features):
        """Get list of clean features after removing problematic ones."""
        clean_features = [f for f in all_features if f not in self.features_to_remove]
        return clean_features
    
    def print_summary(self):
        """Print summary of feature cleaning."""
        print("\n" + "="*80)
        print("FEATURE CLEANING SUMMARY")
        print("="*80)
        
        # Group by reason
        reasons = {}
        for feature, reason in self.removal_reasons.items():
            reason_key = reason.split(':')[0]
            if reason_key not in reasons:
                reasons[reason_key] = []
            reasons[reason_key].append(feature)
        
        print(f"\nTotal features to remove: {len(self.features_to_remove)}")
        print("\nBreakdown by reason:")
        for reason, features in reasons.items():
            print(f"\n  {reason}: {len(features)} features")
            for feature in features[:5]:  # Show first 5
                print(f"    - {feature}")
            if len(features) > 5:
                print(f"    ... and {len(features) - 5} more")
    
    def save_report(self, output_path='eda_outputs/feature_cleaning_report.csv'):
        """Save cleaning report to CSV."""
        report = pd.DataFrame([
            {'feature': feature, 'reason': reason}
            for feature, reason in self.removal_reasons.items()
        ])
        report.to_csv(output_path, index=False)
        print(f"\n✓ Cleaning report saved to: {output_path}")


def clean_features_pipeline(df, feature_cols, target_col='Target_qty_next_1w'):
    """
    Complete feature cleaning pipeline.
    
    Args:
        df: DataFrame with features
        feature_cols: List of feature column names
        target_col: Target variable name
        
    Returns:
        clean_features: List of cleaned feature names
        cleaner: FeatureCleaner object with details
    """
    print("\n" + "="*80)
    print("FEATURE CLEANING PIPELINE")
    print("="*80)
    print(f"\nStarting with {len(feature_cols)} features")
    
    # Initialize cleaner
    cleaner = FeatureCleaner(
        missing_threshold=80,
        variance_threshold=0.01,
        correlation_threshold=0.9
    )
    
    # Step 1: Remove high missing features
    print("\n1. Identifying high missing features (>80%)...")
    high_missing = cleaner.identify_high_missing_features(df, feature_cols)
    print(f"   Found {len(high_missing)} features with high missing rates")
    
    # Step 2: Remove low variance features
    print("\n2. Identifying low variance features (<0.01)...")
    low_var = cleaner.identify_low_variance_features(df, feature_cols)
    print(f"   Found {len(low_var)} features with low variance")
    
    # Step 3: Remove redundant features
    print("\n3. Identifying redundant features (correlation >0.9)...")
    redundant = cleaner.identify_redundant_features(df, feature_cols, target_col)
    print(f"   Found {len(redundant)} redundant features")
    
    # Step 4: Remove weak features
    print("\n4. Identifying weak features (target correlation <0.01)...")
    weak = cleaner.identify_weak_features(df, feature_cols, target_col)
    print(f"   Found {len(weak)} features with weak target correlation")
    
    # Get clean feature set
    clean_features = cleaner.get_clean_features(feature_cols)
    
    # Print summary
    cleaner.print_summary()
    
    print(f"\n{'='*80}")
    print(f"RESULT: {len(feature_cols)} → {len(clean_features)} features")
    print(f"Removed: {len(feature_cols) - len(clean_features)} features ({(1 - len(clean_features)/len(feature_cols))*100:.1f}%)")
    print(f"{'='*80}")
    
    # Save report
    cleaner.save_report()
    
    return clean_features, cleaner


def get_predefined_clean_features():
    """
    Get predefined list of clean features based on EDA analysis.
    Use this for consistency across runs.
    """
    clean_features = [
        # Top Quantity Features (high correlation 0.7+)
        'qty_rolling_mean_2w',
        'qty_rolling_sum_2w',
        'last_3_purchases_avg',
        'cp_avg_qty',
        'qty_rolling_mean_4w',
        'qty_rolling_mean_8w',
        'qty_rolling_max_2w',
        'qty_rolling_sum_4w',
        'cp_total_qty',
        'qty_rolling_max_4w',
        'qty_rolling_max_8w',
        'qty_rolling_sum_8w',
        'cp_max_qty',
        
        # Quantity Statistics (high correlation 0.5+)
        'cp_std_qty',
        'cp_min_qty',
        'qty_rolling_std_4w',
        'qty_rolling_std_8w',
        'qty_rolling_std_2w',
        
        # Lag Features (moderate correlation, use with fill)
        'qty_lag_1w',
        'qty_lag_2w',
        'qty_momentum_1w',
        
        # Spend Features
        'spend_rolling_mean_2w',
        'spend_rolling_mean_4w',
        'cp_avg_spend',
        'cp_total_spend',
        
        # Purchase Patterns
        'purchase_rate_2w',
        'purchase_rate_4w',
        'purchase_rate_8w',
        'cp_purchase_rate',
        'cp_total_purchases',
        'purchases_count_2w',
        'purchases_count_4w',
        'purchases_count_8w',
        
        # Customer Aggregates
        'customer_total_qty',
        'customer_total_spend',
        'customer_unique_products',
        'customer_total_records',
        
        # Product Aggregates
        'product_avg_qty',
        'product_total_qty',
        'product_avg_price',
        'product_unique_customers',
        
        # Time Features (selective)
        'week_of_year',
        'month',
        'quarter',
        'day_of_week',
        'days_since_registration',
        'week_sin',
        'week_cos',
        
        # Grade/Category Features
        'grade_avg_qty',
        'cat_avg_qty',
        
        # Misc useful features
        'price_rank',
        'unit_price',
    ]
    
    return clean_features


if __name__ == "__main__":
    import sys
    from feature_engineering import FeatureEngineer
    from config import set_random_seeds, RANDOM_SEED
    
    set_random_seeds(RANDOM_SEED)
    
    # Load and engineer features
    print("Loading data...")
    train = pd.read_csv('data/Train.csv')
    train_sample = train.sample(n=min(100000, len(train)), random_state=RANDOM_SEED)
    
    print("Engineering features...")
    fe = FeatureEngineer(train_sample, None)
    train_features = fe.engineer_features(train_sample, is_train=True)
    feature_cols = fe.get_feature_columns(train_features)
    
    # Clean features
    clean_features, cleaner = clean_features_pipeline(
        train_features, 
        feature_cols, 
        target_col='Target_qty_next_1w'
    )
    
    print("\nTop 20 clean features by importance:")
    # Get correlations for clean features
    correlations = []
    for feature in clean_features:
        try:
            valid_data = train_features[[feature, 'Target_qty_next_1w']].dropna()
            if len(valid_data) > 100:
                corr = abs(valid_data[feature].corr(valid_data['Target_qty_next_1w']))
                correlations.append({
                    'feature': feature,
                    'correlation': corr
                })
        except:
            pass
    
    corr_df = pd.DataFrame(correlations).sort_values('correlation', ascending=False)
    print(corr_df.head(20).to_string(index=False))
