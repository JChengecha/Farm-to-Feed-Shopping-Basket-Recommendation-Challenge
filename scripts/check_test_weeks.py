import pandas as pd

try:
    test = pd.read_csv('../data/Test.csv')
    test['week_start'] = pd.to_datetime(test['week_start'])
    
    # Group by customer and product, count unique weeks
    counts = test.groupby(['customer_id', 'product_unit_variant_id'])['week_start'].nunique()
    print(f"Max weeks per customer-product in Test: {counts.max()}")
    print(f"Min weeks per customer-product in Test: {counts.min()}")
    print(f"Average weeks per customer-product in Test: {counts.mean()}")
    
    # Check a specific example
    example = test[test['customer_id'] == test['customer_id'].iloc[0]]
    print("\nExample Customer Weeks:")
    print(example[['week_start', 'product_unit_variant_id']].sort_values('week_start').head(10))

except Exception as e:
    print(f"Error: {e}")
