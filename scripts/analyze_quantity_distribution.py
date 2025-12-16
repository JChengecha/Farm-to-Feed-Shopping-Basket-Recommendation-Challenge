"""
Analyze quantity distribution to identify outliers and guide modeling strategy.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

print("="*80)
print("QUANTITY DISTRIBUTION ANALYSIS")
print("="*80)

# Load data
print("\n1. Loading data...")
train = pd.read_csv('data/Train.csv')
print(f"   Total records: {len(train):,}")

# Analyze quantity distribution
print("\n2. Quantity Statistics (all records):")
qty_all = train['qty_this_week']
print(f"   Mean: {qty_all.mean():.2f}")
print(f"   Median: {qty_all.median():.2f}")
print(f"   Std: {qty_all.std():.2f}")
print(f"   Min: {qty_all.min():.2f}")
print(f"   Max: {qty_all.max():.2f}")

# Percentiles
percentiles = [50, 75, 90, 95, 99, 99.5, 99.9, 100]
print("\n3. Quantity Percentiles:")
for p in percentiles:
    val = qty_all.quantile(p/100)
    print(f"   {p:5.1f}%: {val:8.2f}")

# Non-zero quantities only
print("\n4. Quantity Statistics (purchased_this_week = 1 only):")
qty_purchased = train[train['purchased_this_week'] == 1]['qty_this_week']
print(f"   Count: {len(qty_purchased):,}")
print(f"   Mean: {qty_purchased.mean():.2f}")
print(f"   Median: {qty_purchased.median():.2f}")
print(f"   Std: {qty_purchased.std():.2f}")
print(f"   Min: {qty_purchased.min():.2f}")
print(f"   Max: {qty_purchased.max():.2f}")

print("\n5. Quantity Percentiles (purchases only):")
for p in percentiles:
    val = qty_purchased.quantile(p/100)
    print(f"   {p:5.1f}%: {val:8.2f}")

# Outlier detection
q1 = qty_purchased.quantile(0.25)
q3 = qty_purchased.quantile(0.75)
iqr = q3 - q1
lower_bound = q1 - 1.5 * iqr
upper_bound = q3 + 1.5 * iqr

outliers = qty_purchased[(qty_purchased < lower_bound) | (qty_purchased > upper_bound)]
print(f"\n6. Outlier Analysis (IQR method):")
print(f"   Q1: {q1:.2f}")
print(f"   Q3: {q3:.2f}")
print(f"   IQR: {iqr:.2f}")
print(f"   Lower bound: {lower_bound:.2f}")
print(f"   Upper bound: {upper_bound:.2f}")
print(f"   Outliers: {len(outliers):,} ({len(outliers)/len(qty_purchased)*100:.2f}%)")

# Analyze distribution shape
print(f"\n7. Distribution Shape:")
print(f"   Skewness: {qty_purchased.skew():.2f}")
print(f"   Kurtosis: {qty_purchased.kurtosis():.2f}")

# Zero vs non-zero
zero_count = (train['qty_this_week'] == 0).sum()
nonzero_count = (train['qty_this_week'] > 0).sum()
print(f"\n8. Zero-Inflation Analysis:")
print(f"   Zero quantities: {zero_count:,} ({zero_count/len(train)*100:.2f}%)")
print(f"   Non-zero quantities: {nonzero_count:,} ({nonzero_count/len(train)*100:.2f}%)")

# Quantity bins
print(f"\n9. Quantity Distribution (bins):")
bins = [0, 1, 2, 5, 10, 20, 50, 100, 500, np.inf]
labels = ['0', '1', '2-4', '5-9', '10-19', '20-49', '50-99', '100-499', '500+']
qty_binned = pd.cut(train['qty_this_week'], bins=bins, labels=labels)
bin_counts = qty_binned.value_counts().sort_index()
for label, count in bin_counts.items():
    pct = count / len(train) * 100
    print(f"   {label:8s}: {count:8,} ({pct:5.2f}%)")

# Log transform comparison
print(f"\n10. Log Transform Analysis:")
log_qty = np.log1p(qty_purchased)  # log(1 + x)
print(f"   Original - Mean: {qty_purchased.mean():.2f}, Std: {qty_purchased.std():.2f}")
print(f"   Log(1+x) - Mean: {log_qty.mean():.2f}, Std: {log_qty.std():.2f}")
print(f"   Log skewness: {log_qty.skew():.2f} (original: {qty_purchased.skew():.2f})")

# Recommendations
print("\n" + "="*80)
print("RECOMMENDATIONS:")
print("="*80)

if qty_purchased.skew() > 2:
    print("✓ HIGH SKEWNESS DETECTED - Use log transform: log(qty + 1)")
else:
    print("○ Moderate skewness - Log transform optional")

if len(outliers) / len(qty_purchased) > 0.05:
    print(f"✓ OUTLIERS DETECTED ({len(outliers)/len(qty_purchased)*100:.1f}%) - Clip at {upper_bound:.0f} or use robust loss")
else:
    print("○ Outliers within acceptable range")

if zero_count / len(train) > 0.5:
    print(f"✓ ZERO-INFLATED ({zero_count/len(train)*100:.1f}%) - Use two-stage model:")
    print("  1. Classification: Will they purchase? (binary)")
    print("  2. Regression: If yes, how much? (continuous)")
else:
    print("○ Zero-inflation manageable with single model")

# Suggest clipping threshold
clip_threshold = qty_purchased.quantile(0.99)
print(f"\n✓ SUGGESTED CLIPPING: Cap quantities at {clip_threshold:.0f} (99th percentile)")

# Suggest binning strategy
print(f"\n✓ ALTERNATIVE: Separate models for:")
print(f"  - Small orders (qty ≤ {qty_purchased.quantile(0.75):.0f}): {(qty_purchased <= qty_purchased.quantile(0.75)).sum():,} samples")
print(f"  - Large orders (qty > {qty_purchased.quantile(0.75):.0f}): {(qty_purchased > qty_purchased.quantile(0.75)).sum():,} samples")

print("\n" + "="*80)
