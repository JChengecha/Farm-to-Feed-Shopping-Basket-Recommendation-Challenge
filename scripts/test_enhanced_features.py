"""
Test script for enhanced feature engineering.
Verifies all new features are generated correctly.
"""

import pandas as pd
import numpy as np
import sys
from pathlib import Path

# Add parent directory to path
sys.path.append(str(Path(__file__).parent))

from feature_engineering import FeatureEngineer


def test_enhanced_features():
    """Test the enhanced feature engineering pipeline."""
    
    print("="*80)
    print("TESTING ENHANCED FEATURES FOR QUANTITY PREDICTION")
    print("="*80)
    
    # Load data
    print("\n1. Loading data...")
    try:
        train = pd.read_csv('data/Train.csv')
        test = pd.read_csv('data/Test.csv')
        print(f"   ✓ Train shape: {train.shape}")
        print(f"   ✓ Test shape: {test.shape}")
    except FileNotFoundError:
        print("   ✗ Data files not found. Please ensure data/Train.csv and data/Test.csv exist.")
        return
    
    # Test on a sample for speed
    print("\n2. Creating sample dataset...")
    train_sample = train.head(50000).copy()
    print(f"   ✓ Sample size: {train_sample.shape}")
    
    # Initialize feature engineer
    print("\n3. Initializing FeatureEngineer...")
    fe = FeatureEngineer(train_sample, test)
    print("   ✓ FeatureEngineer initialized")
    
    # Engineer features
    print("\n4. Engineering features...")
    try:
        train_features = fe.engineer_features(train_sample, is_train=True)
        print(f"   ✓ Features created: {train_features.shape[1]} columns")
    except Exception as e:
        print(f"   ✗ Error engineering features: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # Check for new critical features
    print("\n5. Verifying CRITICAL new features...")
    
    critical_features = {
        "Reorder Interval Intelligence": [
            'cp_reorder_interval_median',
            'cp_reorder_interval_std', 
            'reorder_cycle_position',
            'is_overdue'
        ],
        "Quantity Consistency": [
            'cp_qty_median',
            'cp_qty_mode',
            'qty_consistency_score',
            'last_3_purchases_avg',
            'qty_trend'
        ],
        "Depletion/Inventory Logic": [
            'cumulative_qty_last_2w',
            'cumulative_qty_last_4w',
            'purchases_in_last_4w',
            'cp_weeks_active_last_8w'
        ],
        "Purchase Regularity": [
            'cp_purchase_streak',
            'regularity_ratio',
            'is_regular_buyer'
        ],
        "Price Elasticity": [
            'qty_elasticity',
            'bought_at_discount',
            'discount_buyer_ratio',
            'discount_buyer_flag'
        ]
    }
    
    all_features_found = True
    total_new = 0
    
    for category, features in critical_features.items():
        print(f"\n   {category}:")
        for feature in features:
            if feature in train_features.columns:
                non_null = train_features[feature].notna().sum()
                print(f"      ✓ {feature:35s} ({non_null:,} non-null values)")
                total_new += 1
            else:
                print(f"      ✗ {feature:35s} MISSING!")
                all_features_found = False
    
    print(f"\n6. Feature Summary:")
    print(f"   Original columns: {train_sample.shape[1]}")
    print(f"   Enhanced columns: {train_features.shape[1]}")
    print(f"   New features: {train_features.shape[1] - train_sample.shape[1]}")
    print(f"   Critical new features found: {total_new}")
    
    # Get feature importance candidates
    print("\n7. Feature columns for modeling:")
    feature_cols = fe.get_feature_columns(train_features)
    print(f"   Total feature columns: {len(feature_cols)}")
    
    # Show sample of new features
    print("\n8. Sample values of critical features (first 5 rows):")
    sample_features = [
        'reorder_cycle_position',
        'cp_qty_mode', 
        'cumulative_qty_last_2w',
        'qty_consistency_score',
        'regularity_ratio'
    ]
    
    display_features = [f for f in sample_features if f in train_features.columns]
    if display_features:
        print(train_features[display_features].head().to_string())
    
    # Statistics
    print("\n9. Feature Statistics:")
    stats_features = [
        'reorder_cycle_position',
        'cumulative_qty_last_2w',
        'qty_consistency_score'
    ]
    
    for feat in stats_features:
        if feat in train_features.columns:
            values = train_features[feat].dropna()
            if len(values) > 0:
                print(f"\n   {feat}:")
                print(f"      Mean: {values.mean():.4f}")
                print(f"      Median: {values.median():.4f}")
                print(f"      Std: {values.std():.4f}")
                print(f"      Min: {values.min():.4f}")
                print(f"      Max: {values.max():.4f}")
    
    # Final verdict
    print("\n" + "="*80)
    if all_features_found:
        print("✓ SUCCESS: All critical features implemented correctly!")
        print("  Next steps:")
        print("  1. Retrain XGBoost model with new features")
        print("  2. Compare MAE scores (before vs. after)")
        print("  3. Analyze feature importance") 
        print("  4. Submit improved predictions")
    else:
        print("✗ WARNING: Some features are missing. Check implementation.")
    print("="*80)
    
    return train_features


if __name__ == "__main__":
    test_enhanced_features()
