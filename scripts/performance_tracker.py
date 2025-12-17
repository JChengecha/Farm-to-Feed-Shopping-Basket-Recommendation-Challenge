"""
Performance tracking system for comparing model runs.
"""

import pandas as pd
from datetime import datetime
import json
import os
from pathlib import Path


class PerformanceTracker:
    """Track and compare model performance across different runs."""
    
    def __init__(self, log_file='performance_tracking.csv'):
        """
        Initialize performance tracker.
        
        Args:
            log_file: Path to CSV file for storing performance logs
        """
        self.log_file = log_file
        self.current_run = {}
        
        # Create log file if it doesn't exist
        if not os.path.exists(log_file):
            self._initialize_log()
    
    def _initialize_log(self):
        """Initialize the performance log file with headers."""
        df = pd.DataFrame(columns=[
            'timestamp',
            'run_id',
            'model_name',
            'feature_count',
            'train_samples',
            'val_samples',
            'mae_1w_train',
            'mae_1w_val',
            'mae_2w_train',
            'mae_2w_val',
            'logloss_purchase_train',
            'logloss_purchase_val',
            'mae_quantity_train',
            'mae_quantity_val',
            'features_used',
            'hyperparameters',
            'notes'
        ])
        df.to_csv(self.log_file, index=False)
        print(f"✓ Performance log initialized: {self.log_file}")
    
    def start_run(self, model_name, notes=''):
        """
        Start tracking a new model run.
        
        Args:
            model_name: Name/description of the model
            notes: Additional notes about this run
        """
        self.current_run = {
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'run_id': datetime.now().strftime('%Y%m%d_%H%M%S'),
            'model_name': model_name,
            'notes': notes,
            'feature_count': 0,
            'train_samples': 0,
            'val_samples': 0,
            'mae_1w_train': None,
            'mae_1w_val': None,
            'mae_2w_train': None,
            'mae_2w_val': None,
            'logloss_purchase_train': None,
            'logloss_purchase_val': None,
            'mae_quantity_train': None,
            'mae_quantity_val': None,
            'features_used': '',
            'hyperparameters': ''
        }
        print(f"\n{'='*80}")
        print(f"Started tracking: {model_name}")
        print(f"Run ID: {self.current_run['run_id']}")
        print(f"{'='*80}\n")
    
    def log_data_info(self, train_samples, val_samples, feature_count):
        """Log dataset information."""
        self.current_run['train_samples'] = train_samples
        self.current_run['val_samples'] = val_samples
        self.current_run['feature_count'] = feature_count
    
    def log_metrics(self, stage, metric_name, train_value, val_value=None):
        """
        Log performance metrics.
        
        Args:
            stage: 'purchase' or 'quantity' or '1w' or '2w'
            metric_name: 'mae' or 'logloss'
            train_value: Training metric value
            val_value: Validation metric value (optional)
        """
        if stage == 'purchase' and metric_name == 'logloss':
            self.current_run['logloss_purchase_train'] = train_value
            if val_value is not None:
                self.current_run['logloss_purchase_val'] = val_value
        
        elif stage == 'quantity' and metric_name == 'mae':
            self.current_run['mae_quantity_train'] = train_value
            if val_value is not None:
                self.current_run['mae_quantity_val'] = val_value
        
        elif stage == '1w' and metric_name == 'mae':
            self.current_run['mae_1w_train'] = train_value
            if val_value is not None:
                self.current_run['mae_1w_val'] = val_value
        
        elif stage == '2w' and metric_name == 'mae':
            self.current_run['mae_2w_train'] = train_value
            if val_value is not None:
                self.current_run['mae_2w_val'] = val_value
    
    def log_features(self, feature_list):
        """Log features used in the model."""
        if isinstance(feature_list, list):
            self.current_run['features_used'] = json.dumps(feature_list[:50])  # Store top 50
        else:
            self.current_run['features_used'] = str(feature_list)
    
    def log_hyperparameters(self, params):
        """Log model hyperparameters."""
        if isinstance(params, dict):
            self.current_run['hyperparameters'] = json.dumps(params)
        else:
            self.current_run['hyperparameters'] = str(params)
    
    def end_run(self):
        """Finalize and save the current run."""
        # Load existing log
        if os.path.exists(self.log_file):
            df = pd.read_csv(self.log_file)
        else:
            df = pd.DataFrame()
        
        # Append current run
        df = pd.concat([df, pd.DataFrame([self.current_run])], ignore_index=True)
        
        # Save
        df.to_csv(self.log_file, index=False)
        
        print(f"\n{'='*80}")
        print(f"Run {self.current_run['run_id']} saved to {self.log_file}")
        print(f"{'='*80}\n")
        
        # Print summary
        self.print_summary()
    
    def print_summary(self):
        """Print summary of current run."""
        print("PERFORMANCE SUMMARY:")
        print(f"  Model: {self.current_run['model_name']}")
        print(f"  Features: {self.current_run['feature_count']}")
        print(f"  Training samples: {self.current_run['train_samples']:,}")
        print(f"  Validation samples: {self.current_run['val_samples']:,}")
        print(f"\n  Metrics:")
        
        if self.current_run['mae_1w_val'] is not None:
            print(f"    MAE 1-week (val): {self.current_run['mae_1w_val']:.4f}")
        if self.current_run['mae_2w_val'] is not None:
            print(f"    MAE 2-week (val): {self.current_run['mae_2w_val']:.4f}")
        if self.current_run['logloss_purchase_val'] is not None:
            print(f"    LogLoss purchase (val): {self.current_run['logloss_purchase_val']:.4f}")
        if self.current_run['mae_quantity_val'] is not None:
            print(f"    MAE quantity (val): {self.current_run['mae_quantity_val']:.4f}")
    
    def compare_runs(self, metric='mae_1w_val', top_n=10):
        """
        Compare recent runs by a specific metric.
        
        Args:
            metric: Metric to compare ('mae_1w_val', 'mae_2w_val', etc.)
            top_n: Number of top runs to show
        
        Returns:
            DataFrame with comparison
        """
        if not os.path.exists(self.log_file):
            print("No performance log found.")
            return None
        
        df = pd.read_csv(self.log_file)
        
        if metric not in df.columns:
            print(f"Metric '{metric}' not found in log.")
            return None
        
        # Sort by metric (ascending for MAE, descending for accuracy metrics)
        ascending = 'mae' in metric.lower() or 'loss' in metric.lower()
        df_sorted = df.dropna(subset=[metric]).sort_values(metric, ascending=ascending)
        
        # Select relevant columns
        display_cols = [
            'timestamp', 'model_name', 'feature_count',
            'mae_1w_val', 'mae_2w_val', 'notes'
        ]
        display_cols = [col for col in display_cols if col in df.columns]
        
        return df_sorted[display_cols].head(top_n)
    
    def get_improvement(self, baseline_run_id=None):
        """
        Calculate improvement over baseline.
        
        Args:
            baseline_run_id: Run ID to use as baseline (default: first run)
        
        Returns:
            Dictionary with improvement metrics
        """
        if not os.path.exists(self.log_file):
            return None
        
        df = pd.read_csv(self.log_file)
        
        if len(df) < 2:
            print("Need at least 2 runs to compare.")
            return None
        
        # Get baseline
        if baseline_run_id:
            baseline = df[df['run_id'] == baseline_run_id].iloc[0]
        else:
            baseline = df.iloc[0]  # First run
        
        # Get current (latest)
        current = df.iloc[-1]
        
        improvements = {}
        
        for metric in ['mae_1w_val', 'mae_2w_val']:
            if metric in df.columns and pd.notna(baseline[metric]) and pd.notna(current[metric]):
                baseline_val = baseline[metric]
                current_val = current[metric]
                pct_change = ((current_val - baseline_val) / baseline_val) * 100
                improvements[metric] = {
                    'baseline': baseline_val,
                    'current': current_val,
                    'improvement_pct': pct_change,
                    'improvement_abs': current_val - baseline_val
                }
        
        return improvements
    
    def plot_progress(self, metric='mae_1w_val'):
        """
        Plot metric progression over time.
        
        Args:
            metric: Metric to plot
        """
        if not os.path.exists(self.log_file):
            print("No performance log found.")
            return
        
        try:
            import matplotlib.pyplot as plt
            import seaborn as sns
            
            df = pd.read_csv(self.log_file)
            df['timestamp'] = pd.to_datetime(df['timestamp'])
            
            if metric not in df.columns:
                print(f"Metric '{metric}' not found.")
                return
            
            df_filtered = df.dropna(subset=[metric])
            
            plt.figure(figsize=(12, 6))
            sns.lineplot(data=df_filtered, x='timestamp', y=metric, marker='o')
            plt.title(f'{metric} Over Time')
            plt.xlabel('Timestamp')
            plt.ylabel(metric)
            plt.xticks(rotation=45)
            plt.tight_layout()
            plt.grid(True, alpha=0.3)
            
            # Save plot
            plot_file = f'performance_{metric}.png'
            plt.savefig(plot_file, dpi=300, bbox_inches='tight')
            print(f"✓ Plot saved to {plot_file}")
            plt.show()
            
        except ImportError:
            print("matplotlib and seaborn required for plotting.")
            print("Install with: pip install matplotlib seaborn")


def print_comparison_table(tracker):
    """Print a formatted comparison table of all runs."""
    if not os.path.exists(tracker.log_file):
        print("No performance log found.")
        return
    
    df = pd.read_csv(tracker.log_file)
    
    print("\n" + "="*120)
    print("PERFORMANCE COMPARISON - ALL RUNS")
    print("="*120)
    
    # Format for display
    df_display = df[[
        'run_id', 'model_name', 'feature_count',
        'mae_1w_val', 'mae_2w_val', 'notes'
    ]].copy()
    
    # Round numeric columns
    for col in ['mae_1w_val', 'mae_2w_val']:
        if col in df_display.columns:
            df_display[col] = df_display[col].round(4)
    
    # Highlight best
    if 'mae_1w_val' in df_display.columns:
        best_idx = df_display['mae_1w_val'].idxmin()
        df_display.loc[best_idx, 'model_name'] = '⭐ ' + df_display.loc[best_idx, 'model_name']
    
    print(df_display.to_string(index=False))
    print("="*120)
    print(f"⭐ = Best MAE 1-week performance")
    print("="*120 + "\n")


if __name__ == "__main__":
    # Example usage
    tracker = PerformanceTracker()
    
    # Simulate a run
    tracker.start_run("Baseline XGBoost", notes="Without enhanced features")
    tracker.log_data_info(train_samples=100000, val_samples=20000, feature_count=30)
    tracker.log_metrics('1w', 'mae', train_value=0.95, val_value=1.31)
    tracker.log_metrics('2w', 'mae', train_value=1.50, val_value=2.08)
    tracker.end_run()
    
    # Show comparison
    print("\nTop 5 runs by MAE 1-week:")
    print(tracker.compare_runs(metric='mae_1w_val', top_n=5))
