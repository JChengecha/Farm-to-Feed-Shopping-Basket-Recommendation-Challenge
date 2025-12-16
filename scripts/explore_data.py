import pandas as pd

# Load all data
print("=== Loading Data ===")
train = pd.read_csv('../data/Train.csv')
test = pd.read_csv('../data/Test.csv')
customer_data = pd.read_csv('../data/customer_data.csv')
sku_data = pd.read_csv('../data/sku_data.csv')

print("\n=== TRAIN DATA ===")
print(f"Shape: {train.shape}")
print(f"Columns: {train.columns.tolist()}")
print("\nSample:")
print(train.head())
print("\nData types:")
print(train.dtypes)

print("\n\n=== TEST DATA ===")
print(f"Shape: {test.shape}")
print(f"Columns: {test.columns.tolist()}")

print("\n\n=== CUSTOMER DATA ===")
print(f"Shape: {customer_data.shape}")
print(f"Columns: {customer_data.columns.tolist()}")
print("\nSample:")
print(customer_data.head())

print("\n\n=== SKU DATA ===")
print(f"Shape: {sku_data.shape}")
print(f"Columns: {sku_data.columns.tolist()}")
print("\nSample:")
print(sku_data.head())

# Check unique values for categorical columns
print("\n\n=== CATEGORICAL ANALYSIS ===")
print(f"\nCustomer categories: {train['customer_category'].unique()}")
print(f"Customer status: {train['customer_status'].unique()}")
print(f"Grade names: {train['grade_name'].unique()[:10]}...")  # First 10
print(f"Unit names: {train['unit_name'].unique()}")
