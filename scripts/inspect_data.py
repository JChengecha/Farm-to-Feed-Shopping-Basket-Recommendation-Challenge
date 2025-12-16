import pandas as pd

try:
    train = pd.read_csv('../data/Train.csv')
    test = pd.read_csv('../data/Test.csv')
    customer_data = pd.read_csv('../data/customer_data.csv')
    sku_data = pd.read_csv('../data/sku_data.csv')
    sample_submission = pd.read_csv('../data/SampleSubmission.csv')

    print("--- Train Info ---")
    print(train.info())
    print("\n--- Train Head ---")
    print(train.head())

    print("\n--- Test Info ---")
    print(test.info())
    print("\n--- Test Head ---")
    print(test.head())

    print("\n--- Customer Data Info ---")
    print(customer_data.info())
    print("\n--- Customer Data Head ---")
    print(customer_data.head())

    print("\n--- SKU Data Info ---")
    print(sku_data.info())
    print("\n--- SKU Data Head ---")
    print(sku_data.head())
    
    print("\n--- Sample Submission Head ---")
    print(sample_submission.head())

except Exception as e:
    print(f"Error: {e}")
