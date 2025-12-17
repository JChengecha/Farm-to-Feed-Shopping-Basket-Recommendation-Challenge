"""
Comprehensive EDA for Engineered Features
Analyzes feature quality, correlations, and identifies potential noise.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import sys
import warnings
warnings.filterwarnings('ignore')

sys.path.append(str(Path(__file__).parent))
from feature_engineering import FeatureEngineer
from config import set_random_seeds, RANDOM_SEED

# Set random seed
set_random_seeds(RANDOM_SEED)

# Set plotting style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)

def create_output_dir():
    """Create directory for EDA outputs."""
    output_dir = Path('eda_outputs')
    output_dir.mkdir(exist_ok=True)
    return output_dir


def analyze_feature_distributions(df, feature_cols, output_dir, top_n=20):
    """Analyze and visualize feature distributions."""
    print("\n" + "="*80)
    print("1. FEATURE DISTRIBUTION ANALYSIS")
    print("="*80)
    
    # Calculate basic statistics
    stats = df[feature_cols].describe().T
    stats['missing_pct'] = (df[feature_cols].isnull().sum() / len(df) * 100).values
    stats['n_unique'] = df[feature_cols].nunique().values
    stats['skewness'] = df[feature_cols].skew().values
    
    # Sort by absolute skewness
    stats = stats.sort_values('skewness', key=abs, ascending=False)
    
    print(f"\nTop {top_n} most skewed features:")
    print(stats[['mean', 'std', 'skewness', 'missing_pct']].head(top_n).to_string())
    
    # Save to CSV
    stats.to_csv(output_dir / 'feature_statistics.csv')
    print(f"\n✓ Saved: {output_dir / 'feature_statistics.csv'}")
    
    # Visualize top skewed features
    fig, axes = plt.subplots(4, 3, figsize=(15, 12))
    axes = axes.ravel()
    
    top_features = stats.head(12).index
    for idx, feature in enumerate(top_features):
        if feature in df.columns:
            data = df[feature].dropna()
            if len(data) > 0:
                axes[idx].hist(data, bins=50, edgecolor='black', alpha=0.7)
                axes[idx].set_title(f'{feature}\nSkew: {stats.loc[feature, "skewness"]:.2f}', 
                                   fontsize=10)
                axes[idx].set_ylabel('Frequency')
    
    plt.tight_layout()
    plt.savefig(output_dir / 'feature_distributions.png', dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {output_dir / 'feature_distributions.png'}")
    plt.close()
    
    return stats


def analyze_missing_patterns(df, feature_cols, output_dir):
    """Analyze missing value patterns."""
    print("\n" + "="*80)
    print("2. MISSING VALUE ANALYSIS")
    print("="*80)
    
    # Calculate missing percentages
    missing = pd.DataFrame({
        'feature': feature_cols,
        'missing_count': df[feature_cols].isnull().sum().values,
        'missing_pct': (df[feature_cols].isnull().sum() / len(df) * 100).values
    })
    missing = missing[missing['missing_pct'] > 0].sort_values('missing_pct', ascending=False)
    
    print(f"\nFeatures with missing values: {len(missing)}/{len(feature_cols)}")
    print("\nTop 20 features by missing %:")
    print(missing.head(20).to_string(index=False))
    
    # Save to CSV
    missing.to_csv(output_dir / 'missing_values.csv', index=False)
    print(f"\n✓ Saved: {output_dir / 'missing_values.csv'}")
    
    # Visualize missing patterns
    if len(missing) > 0:
        plt.figure(figsize=(12, 8))
        top_missing = missing.head(30)
        plt.barh(range(len(top_missing)), top_missing['missing_pct'])
        plt.yticks(range(len(top_missing)), top_missing['feature'])
        plt.xlabel('Missing %')
        plt.title('Top 30 Features by Missing Values')
        plt.tight_layout()
        plt.savefig(output_dir / 'missing_patterns.png', dpi=300, bbox_inches='tight')
        print(f"✓ Saved: {output_dir / 'missing_patterns.png'}")
        plt.close()
    
    return missing


def analyze_correlations_with_target(df, feature_cols, target_col, output_dir, top_n=30):
    """Analyze feature correlations with target variable."""
    print("\n" + "="*80)
    print(f"3. CORRELATION WITH TARGET: {target_col}")
    print("="*80)
    
    # Calculate correlations
    correlations = []
    for feature in feature_cols:
        try:
            # Only calculate for features with enough non-null values
            valid_data = df[[feature, target_col]].dropna()
            if len(valid_data) > 100:  # Minimum 100 samples
                corr = valid_data[feature].corr(valid_data[target_col])
                correlations.append({
                    'feature': feature,
                    'correlation': corr,
                    'abs_correlation': abs(corr),
                    'n_samples': len(valid_data)
                })
        except:
            pass
    
    corr_df = pd.DataFrame(correlations)
    corr_df = corr_df.sort_values('abs_correlation', ascending=False)
    
    print(f"\nTop {top_n} features by absolute correlation with {target_col}:")
    print(corr_df.head(top_n).to_string(index=False))
    
    # Save to CSV
    corr_df.to_csv(output_dir / f'correlations_{target_col}.csv', index=False)
    print(f"\n✓ Saved: {output_dir / f'correlations_{target_col}.csv'}")
    
    # Visualize top correlations
    plt.figure(figsize=(12, 10))
    top_corr = corr_df.head(30)
    colors = ['red' if x < 0 else 'green' for x in top_corr['correlation']]
    plt.barh(range(len(top_corr)), top_corr['correlation'], color=colors, alpha=0.7)
    plt.yticks(range(len(top_corr)), top_corr['feature'])
    plt.xlabel('Correlation with Target')
    plt.title(f'Top 30 Features by Correlation with {target_col}')
    plt.axvline(x=0, color='black', linestyle='--', linewidth=0.8)
    plt.tight_layout()
    plt.savefig(output_dir / f'correlations_{target_col}.png', dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {output_dir / f'correlations_{target_col}.png'}")
    plt.close()
    
    return corr_df


def analyze_feature_correlations(df, feature_cols, output_dir, threshold=0.9):
    """Analyze inter-feature correlations to identify redundancy."""
    print("\n" + "="*80)
    print("4. INTER-FEATURE CORRELATION (Redundancy Analysis)")
    print("="*80)
    
    # Sample features for correlation matrix (too many features = too slow)
    sample_features = feature_cols[:100] if len(feature_cols) > 100 else feature_cols
    
    print(f"\nAnalyzing correlations for {len(sample_features)} features...")
    corr_matrix = df[sample_features].corr().abs()
    
    # Find highly correlated pairs
    highly_correlated = []
    for i in range(len(corr_matrix.columns)):
        for j in range(i+1, len(corr_matrix.columns)):
            if corr_matrix.iloc[i, j] > threshold:
                highly_correlated.append({
                    'feature_1': corr_matrix.columns[i],
                    'feature_2': corr_matrix.columns[j],
                    'correlation': corr_matrix.iloc[i, j]
                })
    
    if highly_correlated:
        hc_df = pd.DataFrame(highly_correlated)
        hc_df = hc_df.sort_values('correlation', ascending=False)
        
        print(f"\nFound {len(hc_df)} feature pairs with correlation > {threshold}:")
        print(hc_df.head(20).to_string(index=False))
        
        # Save to CSV
        hc_df.to_csv(output_dir / 'highly_correlated_features.csv', index=False)
        print(f"\n✓ Saved: {output_dir / 'highly_correlated_features.csv'}")
        
        print(f"\n⚠️ Recommendation: Consider removing one feature from each highly correlated pair")
    else:
        print(f"\n✓ No features with correlation > {threshold} found")
    
    # Visualize correlation heatmap for top features
    top_features = sample_features[:50]
    plt.figure(figsize=(20, 16))
    sns.heatmap(df[top_features].corr(), cmap='coolwarm', center=0, 
                square=True, linewidths=0.5, cbar_kws={"shrink": 0.8})
    plt.title('Feature Correlation Heatmap (Top 50 Features)')
    plt.tight_layout()
    plt.savefig(output_dir / 'feature_correlation_heatmap.png', dpi=300, bbox_inches='tight')
    print(f"✓ Saved: {output_dir / 'feature_correlation_heatmap.png'}")
    plt.close()
    
    return highly_correlated if highly_correlated else None


def analyze_new_features(df, output_dir):
    """Analyze the new enhanced features specifically."""
    print("\n" + "="*80)
    print("5. ENHANCED FEATURES ANALYSIS")
    print("="*80)
    
    # Define new feature categories
    new_features = {
        'Reorder Intelligence': [
            'cp_reorder_interval_median', 'cp_reorder_interval_std', 'cp_reorder_interval_mean',
            'reorder_cycle_position', 'is_overdue'
        ],
        'Quantity Consistency': [
            'cp_qty_median', 'cp_qty_mode', 'qty_consistency_score',
            'last_3_purchases_avg', 'qty_trend'
        ],
        'Depletion Logic': [
            'cumulative_qty_last_2w', 'cumulative_qty_last_4w',
            'purchases_in_last_4w', 'cp_weeks_active_last_8w'
        ],
        'Regularity': [
            'cp_purchase_streak', 'regularity_ratio', 'is_regular_buyer'
        ],
        'Price Elasticity': [
            'qty_elasticity', 'discount_buyer_ratio', 'bought_at_discount', 'discount_buyer_flag'
        ]
    }
    
    # Analyze each category
    summary = []
    for category, features in new_features.items():
        existing = [f for f in features if f in df.columns]
        if existing:
            stats = df[existing].describe().T
            stats['missing_%'] = (df[existing].isnull().sum() / len(df) * 100).values
            stats['category'] = category
            summary.append(stats)
            
            print(f"\n{category} ({len(existing)} features):")
            print(stats[['mean', 'std', 'min', 'max', 'missing_%']].to_string())
    
    if summary:
        summary_df = pd.concat(summary)
        summary_df.to_csv(output_dir / 'enhanced_features_summary.csv')
        print(f"\n✓ Saved: {output_dir / 'enhanced_features_summary.csv'}")
    
    return new_features


def identify_low_variance_features(df, feature_cols, output_dir, threshold=0.01):
    """Identify features with very low variance (potential noise)."""
    print("\n" + "="*80)
    print("6. LOW VARIANCE FEATURES (Potential Noise)")
    print("="*80)
    
    # Calculate variance
    variances = df[feature_cols].var()
    low_var = variances[variances < threshold].sort_values()
    
    if len(low_var) > 0:
        print(f"\nFound {len(low_var)} features with variance < {threshold}:")
        print(low_var.to_string())
        
        low_var_df = pd.DataFrame({
            'feature': low_var.index,
            'variance': low_var.values
        })
        low_var_df.to_csv(output_dir / 'low_variance_features.csv', index=False)
        print(f"\n✓ Saved: {output_dir / 'low_variance_features.csv'}")
        
        print(f"\n⚠️ Recommendation: Consider removing these low-variance features")
        return low_var_df
    else:
        print(f"\n✓ No features with variance < {threshold} found")
        return None


def generate_feature_recommendations(stats, corr_df, missing, highly_correlated, low_var, output_dir):
    """Generate actionable recommendations for feature selection."""
    print("\n" + "="*80)
    print("7. FEATURE SELECTION RECOMMENDATIONS")
    print("="*80)
    
    recommendations = []
    
    # High missing rate
    if missing is not None and len(missing) > 0:
        high_missing = missing[missing['missing_pct'] > 80]
        if len(high_missing) > 0:
            recommendations.append({
                'category': 'High Missing Rate (>80%)',
                'count': len(high_missing),
                'features': high_missing['feature'].tolist(),
                'action': 'REMOVE - Too many missing values to be useful'
            })
    
    # Low variance
    if low_var is not None:
        recommendations.append({
            'category': 'Low Variance',
            'count': len(low_var),
            'features': low_var['feature'].tolist(),
            'action': 'REMOVE - Minimal information content'
        })
    
    # Highly correlated pairs
    if highly_correlated:
        # For each pair, recommend removing the one with lower correlation to target
        pairs_to_check = []
        for pair in highly_correlated[:10]:  # Top 10 pairs
            pairs_to_check.append(f"{pair['feature_1']} <-> {pair['feature_2']}")
        
        recommendations.append({
            'category': 'Redundant (Highly Correlated)',
            'count': len(highly_correlated),
            'features': pairs_to_check,
            'action': 'REMOVE one from each pair - Keep feature with higher target correlation'
        })
    
    # Low correlation with target
    if corr_df is not None:
        low_corr = corr_df[corr_df['abs_correlation'] < 0.01]
        if len(low_corr) > 0:
            recommendations.append({
                'category': 'Low Target Correlation (<0.01)',
                'count': len(low_corr),
                'features': low_corr['feature'].head(20).tolist(),
                'action': 'CONSIDER REMOVING - Weak relationship with target'
            })
    
    # Print recommendations
    for i, rec in enumerate(recommendations, 1):
        print(f"\n{i}. {rec['category']} ({rec['count']} features)")
        print(f"   Action: {rec['action']}")
        if isinstance(rec['features'], list) and len(rec['features']) <= 20:
            for feature in rec['features'][:10]:
                print(f"   - {feature}")
            if len(rec['features']) > 10:
                print(f"   ... and {len(rec['features']) - 10} more")
    
    # Save recommendations
    rec_df = pd.DataFrame(recommendations)
    rec_df.to_csv(output_dir / 'feature_recommendations.csv', index=False)
    print(f"\n✓ Saved: {output_dir / 'feature_recommendations.csv'}")
    
    return recommendations


def main():
    """Main EDA pipeline."""
    print("="*80)
    print("COMPREHENSIVE FEATURE EDA")
    print("="*80)
    
    # Create output directory
    output_dir = create_output_dir()
    print(f"\nOutputs will be saved to: {output_dir}")
    
    # Load data
    print("\nLoading data...")
    train = pd.read_csv('data/Train.csv')
    print(f"Loaded {len(train):,} records")
    
    # Sample for faster analysis
    sample_size = min(100000, len(train))
    train_sample = train.sample(n=sample_size, random_state=RANDOM_SEED)
    print(f"Using sample of {sample_size:,} records for analysis")
    
    # Engineer features
    print("\nEngineering features...")
    fe = FeatureEngineer(train_sample, None)
    train_features = fe.engineer_features(train_sample, is_train=True)
    feature_cols = fe.get_feature_columns(train_features)
    print(f"Created {len(feature_cols)} features for modeling")
    
    # Run analyses
    stats = analyze_feature_distributions(train_features, feature_cols, output_dir)
    missing = analyze_missing_patterns(train_features, feature_cols, output_dir)
    corr_df = analyze_correlations_with_target(train_features, feature_cols, 'Target_qty_next_1w', output_dir)
    highly_correlated = analyze_feature_correlations(train_features, feature_cols, output_dir)
    new_features = analyze_new_features(train_features, output_dir)
    low_var = identify_low_variance_features(train_features, feature_cols, output_dir)
    recommendations = generate_feature_recommendations(stats, corr_df, missing, highly_correlated, low_var, output_dir)
    
    # Generate summary report
    print("\n" + "="*80)
    print("EDA COMPLETE")
    print("="*80)
    print(f"\nAll outputs saved to: {output_dir}/")
    print("\nGenerated files:")
    for file in sorted(output_dir.glob('*')):
        print(f"  - {file.name}")
    
    print("\n" + "="*80)


if __name__ == "__main__":
    main()
