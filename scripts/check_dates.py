import pandas as pd

try:
    train = pd.read_csv('../data/Train.csv')
    test = pd.read_csv('../data/Test.csv')

    train['week_start'] = pd.to_datetime(train['week_start'])
    test['week_start'] = pd.to_datetime(test['week_start'])

    print(f"Train Date Range: {train['week_start'].min()} to {train['week_start'].max()}")
    print(f"Test Date Range: {test['week_start'].min()} to {test['week_start'].max()}")

    # Check if Test customers/products exist in Train
    train_customers = set(train['customer_id'].unique())
    test_customers = set(test['customer_id'].unique())
    print(f"Test customers not in Train: {len(test_customers - train_customers)}")

    train_products = set(train['product_unit_variant_id'].unique())
    test_products = set(test['product_unit_variant_id'].unique())
    print(f"Test products not in Train: {len(test_products - train_products)}")

except Exception as e:
    print(f"Error: {e}")
