"""
Project-wide configuration settings for reproducibility.
"""

import numpy as np
import random
import os

# ================================
# RANDOM SEED CONFIGURATION
# ================================
RANDOM_SEED = 42

def set_random_seeds(seed=RANDOM_SEED):
    """
    Set all random seeds for reproducibility across the project.
    
    Args:
        seed: Random seed value (default: 42)
    """
    # Python random
    random.seed(seed)
    
    # NumPy
    np.random.seed(seed)
    
    # Environment variable for other libraries
    os.environ['PYTHONHASHSEED'] = str(seed)
    
    # XGBoost (via parameter in model initialization)
    # LightGBM (via parameter in model initialization)
    # TensorFlow/PyTorch (if used later)
    try:
        import tensorflow as tf
        tf.random.set_seed(seed)
    except ImportError:
        pass
    
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
    
    print(f"✓ Random seeds set to {seed} for reproducibility")


# ================================
# MODEL HYPERPARAMETERS
# ================================

# Purchase Probability Model
PARAMS_PURCHASE = {
    'objective': 'binary:logistic',
    'eval_metric': 'logloss',
    'max_depth': 6,
    'learning_rate': 0.05,
    'n_estimators': 500,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'min_child_weight': 10,
    'gamma': 0.5,
    'random_state': RANDOM_SEED,
    'n_jobs': -1
}

# Quantity Model (Regularized)
PARAMS_QUANTITY = {
    'objective': 'reg:squarederror',
    'eval_metric': 'mae',
    'max_depth': 4,              # Lower for regularization
    'learning_rate': 0.05,
    'n_estimators': 500,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'min_child_weight': 20,      # Higher for regularization
    'gamma': 1,                  # Penalize splits
    'reg_alpha': 0.1,            # L1 regularization
    'reg_lambda': 1.0,           # L2 regularization
    'random_state': RANDOM_SEED,
    'n_jobs': -1
}

# ================================
# DATA PROCESSING
# ================================

# Outlier handling
CLIP_THRESHOLD = 160  # 99th percentile from analysis

# Validation split
VAL_WEEKS = 2  # Number of weeks for validation

# Feature engineering
ROLLING_WINDOWS = [2, 4, 8]
LAG_PERIODS = [1, 2, 3, 4]

# ================================
# PATHS
# ================================

DATA_DIR = 'data'
MODELS_DIR = 'models'
SUBMISSIONS_DIR = 'submissions'
PERFORMANCE_LOG = 'performance_tracking.csv'
