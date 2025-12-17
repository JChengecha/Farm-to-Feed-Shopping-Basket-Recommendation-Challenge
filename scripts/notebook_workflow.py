"""
Notebook-Friendly Workflow
Complete pipeline for use in Jupyter notebooks.
"""

import pandas as pd
import numpy as np
import sys
from pathlib import Path

# Add scripts to path
sys.path.append(str(Path(__file__).parent))

from config import set_random_seeds, RANDOM_SEED, CLIP_THRESHOLD
from feature_engineering import FeatureEngineer
from feature_cleaner import clean_features_pipeline
from performance_tracker import PerformanceTracker


def engineer_and_clean_features(train_df, test_df=None, auto_clean=True, verbose=True):
    """
    Complete feature engineering and cleaning pipeline for notebooks.
    
    Args:
        train_df: Training dataframe
        test_df: Test dataframe (optional)
        auto_clean: Automatically clean features after engineering
        verbose: Print progress messages
        
    Returns:
        train_features: Engineered training features
        test_features: Engineered test features (if test_df provided)
        clean_feature_list: List of cleaned feature names
        fe: FeatureEngineer instance
    """
    # Set random seeds
    set_random_seeds(RANDOM_SEED)
    
    if verbose:
        print("="*80)
        print("FEATURE ENGINEERING & CLEANING PIPELINE")
        print("="*80)
    
    # Step 1: Feature Engineering
    if verbose:
        print("\n1. Engineering features...")
    
    fe = FeatureEngineer(train_df, test_df)
    train_features = fe.engineer_features(train_df, is_train=True)
    
    if test_df is not None:
        test_features = fe.engineer_features(test_df, is_train=False)
    else:
        test_features = None
    
    feature_cols = fe.get_feature_columns(train_features)
    
    if verbose:
        print(f"   ✓ Created {len(feature_cols)} features")
    
    # Step 2: Feature Cleaning (optional)
    if auto_clean:
        if verbose:
            print("\n2. Cleaning features...")
        
        clean_features, cleaner = clean_features_pipeline(
            train_features,
            feature_cols,
            target_col='Target_qty_next_1w'
        )
        
        if verbose:
            print(f"\n   ✓ Cleaned: {len(feature_cols)} → {len(clean_features)} features")
            print(f"   ✓ Removed {len(feature_cols) - len(clean_features)} noisy features")
    else:
        clean_features = feature_cols
        if verbose:
            print("\n2. Skipping feature cleaning (auto_clean=False)")
    
    if verbose:
        print("\n" + "="*80)
        print("PIPELINE COMPLETE")
        print("="*80)
        print(f"Final feature count: {len(clean_features)}")
    
    return train_features, test_features, clean_features, fe


def prepare_data_for_modeling(train_features, feature_cols, target_col='Target_qty_next_1w', 
                              val_weeks=2, fill_missing=True, verbose=True):
    """
    Prepare data for model training with train/val split.
    
    Args:
        train_features: DataFrame with engineered features
        feature_cols: List of feature column names to use
        target_col: Target variable name
        val_weeks: Number of weeks to use for validation
        fill_missing: Fill missing values
        verbose: Print progress
        
    Returns:
        X_train, X_val, y_train, y_val: Train and validation sets
    """
    if verbose:
        print("\n" + "="*80)
        print("PREPARING DATA FOR MODELING")
        print("="*80)
    
    # Time-based split
    if verbose:
        print(f"\n1. Creating train/validation split ({val_weeks} weeks for validation)...")
    
    train_features['week_start'] = pd.to_datetime(train_features['week_start'])
    max_week = train_features['week_start'].max()
    val_cutoff = max_week - pd.Timedelta(weeks=val_weeks)
    
    train_data = train_features[train_features['week_start'] < val_cutoff].copy()
    val_data = train_features[train_features['week_start'] >= val_cutoff].copy()
    
    if verbose:
        print(f"   Training samples: {len(train_data):,}")
        print(f"   Validation samples: {len(val_data):,}")
    
    # Extract features and targets
    if verbose:
        print(f"\n2. Extracting features and targets...")
    
    X_train = train_data[feature_cols]
    X_val = val_data[feature_cols]
    
    y_train = train_data[target_col]
    y_val = val_data[target_col]
    
    # Fill missing values
    if fill_missing:
        if verbose:
            print(f"\n3. Filling missing values with 0...")
        X_train = X_train.fillna(0)
        X_val = X_val.fillna(0)
    
    if verbose:
        print(f"\n   ✓ X_train: {X_train.shape}")
        print(f"   ✓ X_val: {X_val.shape}")
        print(f"   ✓ Using {len(feature_cols)} features")
        print("="*80)
    
    return X_train, X_val, y_train, y_val


def quick_baseline_model(X_train, y_train, X_val, y_val, verbose=True):
    """
    Train a quick baseline XGBoost model.
    
    Args:
        X_train, y_train: Training data
        X_val, y_val: Validation data
        verbose: Print progress
        
    Returns:
        model: Trained model
        val_mae: Validation MAE
    """
    import xgboost as xgb
    from sklearn.metrics import mean_absolute_error
    
    if verbose:
        print("\n" + "="*80)
        print("TRAINING BASELINE MODEL")
        print("="*80)
    
    # Simple XGBoost
    model = xgb.XGBRegressor(
        objective='reg:squarederror',
        eval_metric='mae',
        max_depth=4,
        learning_rate=0.05,
        n_estimators=200,
        random_state=RANDOM_SEED,
        n_jobs=-1
    )
    
    if verbose:
        print("\nTraining...")
    
    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        early_stopping_rounds=20,
        verbose=False
    )
    
    # Evaluate
    y_pred_train = model.predict(X_train)
    y_pred_val = model.predict(X_val)
    
    train_mae = mean_absolute_error(y_train, y_pred_train)
    val_mae = mean_absolute_error(y_val, y_pred_val)
    
    if verbose:
        print(f"\nResults:")
        print(f"  Training MAE:   {train_mae:.4f}")
        print(f"  Validation MAE: {val_mae:.4f}")
        print("="*80)
    
    return model, val_mae


def run_complete_pipeline(train_path='data/Train.csv', 
                          test_path='data/Test.csv',
                          sample_size=None,
                          auto_clean=True,
                          train_model=False):
    """
    Run complete end-to-end pipeline.
    
    Args:
        train_path: Path to training data
        test_path: Path to test data
        sample_size: Use sample for faster iteration (None = use all)
        auto_clean: Automatically clean features
        train_model: Train a quick baseline model
        
    Returns:
        Dictionary with all results
    """
    print("="*80)
    print("COMPLETE PIPELINE - FROM DATA TO MODEL")
    print("="*80)
    
    # Load data
    print("\n1. Loading data...")
    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path) if Path(test_path).exists() else None
    
    if sample_size and sample_size < len(train):
        print(f"   Using sample of {sample_size:,} records")
        train = train.sample(n=sample_size, random_state=RANDOM_SEED)
    
    print(f"   ✓ Train: {len(train):,} records")
    if test is not None:
        print(f"   ✓ Test: {len(test):,} records")
    
    # Engineer and clean features
    train_features, test_features, clean_features, fe = engineer_and_clean_features(
        train, test, auto_clean=auto_clean
    )
    
    # Prepare for modeling
    X_train, X_val, y_train, y_val = prepare_data_for_modeling(
        train_features, clean_features
    )
    
    results = {
        'train_features': train_features,
        'test_features': test_features,
        'clean_features': clean_features,
        'feature_engineer': fe,
        'X_train': X_train,
        'X_val': X_val,
        'y_train': y_train,
        'y_val': y_val
    }
    
    # Optional: Train baseline model
    if train_model:
        model, val_mae = quick_baseline_model(X_train, y_train, X_val, y_val)
        results['model'] = model
        results['val_mae'] = val_mae
    
    print("\n" + "="*80)
    print("PIPELINE COMPLETE!")
    print("="*80)
    print(f"\nResults available in returned dictionary:")
    print(f"  - train_features: Engineered training data")
    print(f"  - clean_features: List of {len(clean_features)} cleaned features")
    print(f"  - X_train, X_val, y_train, y_val: Ready for modeling")
    if train_model:
        print(f"  - model: Trained baseline model (MAE: {val_mae:.4f})")
    print("="*80)
    
    return results


# Convenience functions for notebooks
def quick_eda(train_path='data/Train.csv', sample_size=100000):
    """Quick EDA on engineered features."""
    from eda_feature_analysis import main as run_eda
    
    print("Running EDA on engineered features...")
    print(f"Using sample size: {sample_size:,}")
    
    # Will save outputs to eda_outputs/
    run_eda()
    
    print("\n✓ EDA complete. Check eda_outputs/ for results")


def load_clean_features(train_path='data/Train.csv', test_path='data/Test.csv', 
                       sample_size=None):
    """
    Shortcut: Load data, engineer features, clean, and return ready-to-use datasets.
    Perfect for notebooks!
    """
    return run_complete_pipeline(
        train_path=train_path,
        test_path=test_path,
        sample_size=sample_size,
        auto_clean=True,
        train_model=False
    )


# Example usage for notebooks
if __name__ == "__main__":
    print(__doc__)
    print("\nExample usage in notebook:")
    print("""
    # Import workflow
    from scripts.notebook_workflow import load_clean_features, quick_baseline_model
    
    # Load and prepare data (auto-cleans features)
    results = load_clean_features(sample_size=100000)
    
    # Access prepared data
    X_train = results['X_train']
    y_train = results['y_train']
    X_val = results['X_val']
    y_val = results['y_val']
    clean_features = results['clean_features']
    
    # Train a quick model
    model, val_mae = quick_baseline_model(X_train, y_train, X_val, y_val)
    print(f"Validation MAE: {val_mae:.4f}")
    """)
