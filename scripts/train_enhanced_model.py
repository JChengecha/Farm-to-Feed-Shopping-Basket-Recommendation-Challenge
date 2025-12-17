"""
Production training script with enhanced features + outlier handling + regularization.

Implements:
1. Two-stage model (purchase probability + quantity)
2. Log transform for heavily skewed quantities
3. Outlier clipping at 99th percentile
4. Regularized XGBoost to prevent overfitting
5. Enhanced reorder intelligence features
6. Performance tracking for comparison
7. Reproducible random seeds
"""

import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.metrics import mean_absolute_error, log_loss
import sys
from pathlib import Path
from datetime import datetime

# Add parent directory to path
sys.path.append(str(Path(__file__).parent))
from feature_engineering import FeatureEngineer
from performance_tracker import PerformanceTracker
from config import (
    set_random_seeds, RANDOM_SEED,
    PARAMS_PURCHASE, PARAMS_QUANTITY,
    CLIP_THRESHOLD, VAL_WEEKS
)

# Set random seeds for reproducibility
set_random_seeds(RANDOM_SEED)


class EnhancedQuantityPredictor:
    """Two-stage predictor with outlier handling and regularization."""
    
    def __init__(self, clip_threshold=CLIP_THRESHOLD, params_purchase=None, params_quantity=None):
        """
        Initialize predictor.
        
        Args:
            clip_threshold: Maximum quantity value (99th percentile = 160)
            params_purchase: Hyperparameters for purchase model (default: from config)
            params_quantity: Hyperparameters for quantity model (default: from config)
        """
        self.clip_threshold = clip_threshold
        self.model_purchase = None
        self.model_quantity = None
        self.params_purchase = params_purchase or PARAMS_PURCHASE
        self.params_quantity = params_quantity or PARAMS_QUANTITY
        
    def fit(self, X_train, y_purchase, y_quantity, X_val=None, y_val_purchase=None, y_val_quantity=None):
        """
        Train two-stage model.
        
        Args:
            X_train: Training features
            y_purchase: Binary target (0/1 - will purchase)
            y_quantity: Quantity target (continuous)
            X_val, y_val_purchase, y_val_quantity: Validation data (optional)
        """
        print("\n" + "="*80)
        print("STAGE 1: Training Purchase Probability Model")
        print("="*80)
        
        # Stage 1: Binary classification (use params from config)
        self.model_purchase = xgb.XGBClassifier(**self.params_purchase)
        
        eval_set = [(X_val, y_val_purchase)] if X_val is not None else None
        self.model_purchase.fit(
            X_train, y_purchase,
            eval_set=eval_set,
            early_stopping_rounds=50 if eval_set else None,
            verbose=100
        )
        
        # Stage 1 metrics
        train_prob = self.model_purchase.predict_proba(X_train)[:, 1]
        train_logloss = log_loss(y_purchase, train_prob)
        print(f"Training log loss: {train_logloss:.4f}")
        
        if X_val is not None:
            val_prob = self.model_purchase.predict_proba(X_val)[:, 1]
            val_logloss = log_loss(y_val_purchase, val_prob)
            print(f"Validation log loss: {val_logloss:.4f}")
        
        print("\n" + "="*80)
        print("STAGE 2: Training Quantity Model (Purchases Only)")
        print("="*80)
        
        # Stage 2: Regression on purchases only
        # Filter to purchases
        mask_train = y_quantity > 0
        X_train_qty = X_train[mask_train]
        y_train_qty = y_quantity[mask_train]
        
        print(f"Training samples (purchases only): {len(y_train_qty):,}")
        print(f"Quantity stats - Mean: {y_train_qty.mean():.2f}, Median: {y_train_qty.median():.2f}")
        
        # CRITICAL: Clip outliers
        y_train_qty_clipped = y_train_qty.clip(0, self.clip_threshold)
        clipped_count = (y_train_qty > self.clip_threshold).sum()
        print(f"Clipped {clipped_count} values above {self.clip_threshold}")
        
        # CRITICAL: Log transform
        y_train_qty_log = np.log1p(y_train_qty_clipped)
        print(f"Log-transformed - Mean: {y_train_qty_log.mean():.2f}, Std: {y_train_qty_log.std():.2f}")
        
        # Prepare validation set
        if X_val is not None and y_val_quantity is not None:
            mask_val = y_val_quantity > 0
            X_val_qty = X_val[mask_val]
            y_val_qty = y_val_quantity[mask_val]
            y_val_qty_clipped = y_val_qty.clip(0, self.clip_threshold)
            y_val_qty_log = np.log1p(y_val_qty_clipped)
            eval_set_qty = [(X_val_qty, y_val_qty_log)]
        else:
            eval_set_qty = None
        
        # CRITICAL: Regularized parameters (use params from config)
        self.model_quantity = xgb.XGBRegressor(**self.params_quantity)
        
        self.model_quantity.fit(
            X_train_qty, y_train_qty_log,
            eval_set=eval_set_qty,
            early_stopping_rounds=50 if eval_set_qty else None,
            verbose=100
        )
        
        # Stage 2 metrics (on log scale)
        train_pred_log = self.model_quantity.predict(X_train_qty)
        train_mae_log = mean_absolute_error(y_train_qty_log, train_pred_log)
        print(f"Training MAE (log scale): {train_mae_log:.4f}")
        
        # Convert to original scale for MAE
        train_pred_orig = np.expm1(train_pred_log)
        train_mae_orig = mean_absolute_error(y_train_qty_clipped, train_pred_orig)
        print(f"Training MAE (original scale): {train_mae_orig:.4f}")
        
        if eval_set_qty:
            val_pred_log = self.model_quantity.predict(X_val_qty)
            val_mae_log = mean_absolute_error(y_val_qty_log, val_pred_log)
            print(f"Validation MAE (log scale): {val_mae_log:.4f}")
            
            val_pred_orig = np.expm1(val_pred_log)
            val_mae_orig = mean_absolute_error(y_val_qty_clipped, val_pred_orig)
            print(f"Validation MAE (original scale): {val_mae_orig:.4f}")
        
        print("\n" + "="*80)
        print("Training Complete!")
        print("="*80)
        
    def predict(self, X):
        """
        Predict quantities using two-stage approach.
        
        Args:
            X: Features
            
        Returns:
            Predicted quantities (combined from both stages)
        """
        # Stage 1: Purchase probability
        prob_purchase = self.model_purchase.predict_proba(X)[:, 1]
        
        # Stage 2: Quantity if purchased (log scale)
        qty_log = self.model_quantity.predict(X)
        qty_if_purchase = np.expm1(qty_log)  # Inverse log transform
        
        # Combine stages
        final_qty = prob_purchase * qty_if_purchase
        
        # Clip to reasonable range
        final_qty = final_qty.clip(0, self.clip_threshold)
        
        return final_qty
    
    def get_feature_importance(self, feature_names, top_n=20):
        """Get feature importance from both models."""
        importance_purchase = pd.DataFrame({
            'feature': feature_names,
            'importance_purchase': self.model_purchase.feature_importances_
        }).sort_values('importance_purchase', ascending=False).head(top_n)
        
        importance_quantity = pd.DataFrame({
            'feature': feature_names,
            'importance_quantity': self.model_quantity.feature_importances_
        }).sort_values('importance_quantity', ascending=False).head(top_n)
        
        return importance_purchase, importance_quantity


def main():
    """Main training pipeline with performance tracking."""
    print("="*80)
    print("ENHANCED QUANTITY PREDICTION - TRAINING PIPELINE")
    print("="*80)
    
    # Initialize performance tracker
    tracker = PerformanceTracker()
    tracker.start_run(
        model_name="Two-Stage Enhanced (Reorder Intelligence + Log + Regularization)",
        notes="117 new features: reorder cycles, depletion logic, qty consistency, elasticity. Log transform + clipping + regularization."
    )
    
    # Load data
    print("\n1. Loading data...")
    train = pd.read_csv('data/Train.csv')
    test = pd.read_csv('data/Test.csv')
    print(f"   Train: {train.shape}")
    print(f"   Test: {test.shape}")
    
    # Feature engineering
    print("\n2. Engineering features...")
    fe = FeatureEngineer(train, test)
    train_features = fe.engineer_features(train, is_train=True)
    print(f"   Features created: {train_features.shape[1]} columns")
    
    # Get feature columns
    feature_cols = fe.get_feature_columns(train_features)
    print(f"   Feature columns for modeling: {len(feature_cols)}")
    
    # Time-based split for validation
    print("\n3. Creating train/validation split...")
    train_features['week_start'] = pd.to_datetime(train_features['week_start'])
    max_week = train_features['week_start'].max()
    val_cutoff = max_week - pd.Timedelta(weeks=VAL_WEEKS)
    
    train_data = train_features[train_features['week_start'] < val_cutoff].copy()
    val_data = train_features[train_features['week_start'] >= val_cutoff].copy()
    
    print(f"   Training samples: {len(train_data):,}")
    print(f"   Validation samples: {len(val_data):,}")
    
    # Prepare features and targets
    X_train = train_data[feature_cols].fillna(0)
    X_val = val_data[feature_cols].fillna(0)
    
    # Targets for 1-week prediction
    y_train_purchase = (train_data['Target_qty_next_1w'] > 0).astype(int)
    y_train_quantity = train_data['Target_qty_next_1w']
    
    y_val_purchase = (val_data['Target_qty_next_1w'] > 0).astype(int)
    y_val_quantity = val_data['Target_qty_next_1w']
    
    print(f"   Purchase rate (train): {y_train_purchase.mean()*100:.2f}%")
    print(f"   Purchase rate (val): {y_val_purchase.mean()*100:.2f}%")
    
    # Log data info to tracker
    tracker.log_data_info(
        train_samples=len(train_data),
        val_samples=len(val_data),
        feature_count=len(feature_cols)
    )
    
    # Train model
    print("\n4. Training enhanced model...")
    predictor = EnhancedQuantityPredictor(clip_threshold=CLIP_THRESHOLD)
    predictor.fit(
        X_train, y_train_purchase, y_train_quantity,
        X_val, y_val_purchase, y_val_quantity
    )
    
    # Log hyperparameters
    tracker.log_hyperparameters({
        'purchase_model': predictor.params_purchase,
        'quantity_model': predictor.params_quantity,
        'clip_threshold': predictor.clip_threshold
    })
    
    # Evaluate on validation set
    print("\n5. Evaluating on validation set...")
    val_predictions = predictor.predict(X_val)
    train_predictions = predictor.predict(X_train)
    
    val_mae = mean_absolute_error(y_val_quantity, val_predictions)
    train_mae = mean_absolute_error(y_train_quantity, train_predictions)
    
    print(f"   Training MAE (1-week): {train_mae:.4f}")
    print(f"   Validation MAE (1-week): {val_mae:.4f}")
    
    # Log metrics to tracker
    tracker.log_metrics('1w', 'mae', train_value=train_mae, val_value=val_mae)
    
    # Log purchase model metrics
    train_prob = predictor.model_purchase.predict_proba(X_train)[:, 1]
    val_prob = predictor.model_purchase.predict_proba(X_val)[:, 1]
    train_logloss = log_loss(y_train_purchase, train_prob)
    val_logloss = log_loss(y_val_purchase, val_prob)
    tracker.log_metrics('purchase', 'logloss', train_value=train_logloss, val_value=val_logloss)
    
    # Log quantity model metrics (on purchases only)
    mask_train = y_train_quantity > 0
    mask_val = y_val_quantity > 0
    if mask_train.sum() > 0 and mask_val.sum() > 0:
        train_qty_mae = mean_absolute_error(
            y_train_quantity[mask_train],
            train_predictions[mask_train]
        )
        val_qty_mae = mean_absolute_error(
            y_val_quantity[mask_val],
            val_predictions[mask_val]
        )
        tracker.log_metrics('quantity', 'mae', train_value=train_qty_mae, val_value=val_qty_mae)
    
    # Analyze by segments
    print("\n6. Analyzing by customer segments...")
    
    # High regularity customers
    if 'regularity_ratio' in val_data.columns:
        high_reg = val_data['regularity_ratio'] > 0.7
        if high_reg.sum() > 0:
            mae_high = mean_absolute_error(
                y_val_quantity[high_reg], 
                val_predictions[high_reg]
            )
            print(f"   MAE (high regularity): {mae_high:.4f} ({high_reg.sum():,} samples)")
    
    # Feature importance
    print("\n7. Top 20 features for each model:")
    imp_purchase, imp_quantity = predictor.get_feature_importance(feature_cols, top_n=20)
    
    print("\n   PURCHASE PROBABILITY MODEL:")
    for idx, row in imp_purchase.iterrows():
        print(f"      {row['feature']:40s} {row['importance_purchase']:.4f}")
    
    print("\n   QUANTITY MODEL:")
    for idx, row in imp_quantity.iterrows():
        print(f"      {row['feature']:40s} {row['importance_quantity']:.4f}")
    
    # Log top features to tracker
    top_features = imp_quantity['feature'].head(20).tolist()
    tracker.log_features(top_features)
    
    # Save model (optional)
    print("\n8. Saving model...")
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    # Uncomment to save models
    # import os
    # os.makedirs('models', exist_ok=True)
    # predictor.model_purchase.save_model(f'models/purchase_model_{timestamp}.json')
    # predictor.model_quantity.save_model(f'models/quantity_model_{timestamp}.json')
    print("   Model training complete!")
    
    # End performance tracking
    tracker.end_run()
    
    # Show comparison with previous runs
    print("\n9. Performance Comparison:")
    comparison = tracker.compare_runs(metric='mae_1w_val', top_n=10)
    if comparison is not None:
        print(comparison.to_string(index=False))
    
    # Show improvement
    improvements = tracker.get_improvement()
    if improvements:
        print("\n10. Improvement vs Baseline:")
        for metric, stats in improvements.items():
            print(f"\n   {metric}:")
            print(f"      Baseline: {stats['baseline']:.4f}")
            print(f"      Current:  {stats['current']:.4f}")
            print(f"      Change:   {stats['improvement_abs']:.4f} ({stats['improvement_pct']:.1f}%)")
            
            if stats['improvement_pct'] < 0:
                print(f"      Status:   ✅ IMPROVED by {abs(stats['improvement_pct']):.1f}%")
            else:
                print(f"      Status:   ⚠️ WORSE by {stats['improvement_pct']:.1f}%")
    
    print("\n" + "="*80)
    print("TRAINING COMPLETE - Ready for test predictions!")
    print(f"Performance logged to: {tracker.log_file}")
    print("="*80)
    
    return predictor, fe, feature_cols, tracker


if __name__ == "__main__":
    predictor, fe, feature_cols, tracker = main()
