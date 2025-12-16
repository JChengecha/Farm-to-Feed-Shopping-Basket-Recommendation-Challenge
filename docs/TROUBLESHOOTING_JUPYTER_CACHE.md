# Troubleshooting: Jupyter Kernel Cache Issue

## Problem
You're getting this error even after the code was fixed:
```
KeyError: "Column(s) ['num_orders_week', 'qty_this_week', 'spend_this_week'] do not exist"
```

## Root Cause
**Python/Jupyter is using a CACHED version** of `feature_engineering.py`. The file is fixed, but Jupyter hasn't reloaded it.

## Solutions (Try in Order)

### Solution 1: Restart Kernel & Clear Output ⭐ **RECOMMENDED**

In Jupyter Notebook menu:
1. **Kernel → Restart & Clear Output**
2. Then **Cell → Run All**

OR use keyboard shortcut:
- **Ctrl + Shift + P** → Type "Restart Kernel and Clear All Outputs"

### Solution 2: Force Reload Module

Add this cell at the TOP of your notebook (before importing):

```python
import sys
import importlib

# Remove cached module
if '../scripts' in sys.path:
    sys.path.remove('../scripts')
if 'feature_engineering' in sys.modules:
    del sys.modules['feature_engineering']

# Add scripts path
sys.path.insert(0, '../scripts')

# Now import fresh
from feature_engineering import FeatureEngineer

print("✅ Module forcefully reloaded!")
```

### Solution 3: Manual Cache Clear

**Close Jupyter completely**, then:

```bash
# Windows (in project root)
cd "c:\Users\Kirika\Documents\projects\Farm to Feed Shopping Basket Recommendation Challenge"
rmdir /s /q scripts\__pycache__

# Then restart Jupyter
jupyter notebook
```

### Solution 4: Use autoreload (Best for Development)

Add these cells at the BEGINNING of your notebook:

```python
# Cell 1: Enable auto-reload
%load_ext autoreload
%autoreload 2
```

```python
# Cell 2: Import as normal
import sys
sys.path.insert(0, '../scripts')
from feature_engineering import FeatureEngineer
```

Now ANY changes to `feature_engineering.py` will auto-reload!

## Verification

After trying a solution, run this cell to verify:

```python
import inspect
from feature_engineering import FeatureEngineer

# Check if the fix is loaded
source = inspect.getsource(FeatureEngineer.create_customer_features)
if 'self.train.groupby' in source:
    print("✅ FIXED VERSION LOADED!")
else:
    print("❌ Still using old cached version")
    print("Try Solution 1: Restart Kernel & Clear Output")
```

## Why This Happens

1. Python compiles `.py` files to `.pyc` (bytecode) for faster loading
2. Jupyter/Python caches imported modules in memory
3. When you edit the `.py` file, Jupyter keeps using the cached version
4. You must explicitly reload or restart to see changes

## Quick Fix Summary

**Fastest**: Kernel → Restart & Clear Output → Run All

**Most Reliable**: Close Jupyter → Delete `__pycache__` → Restart Jupyter

**Best for Dev**: Use `%autoreload 2` at notebook start
