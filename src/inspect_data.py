
import pandas as pd

# Load Amazon reviews dataset
data = pd.read_csv("dataset/Reviews.csv")

# Display first five records
print("\nFirst 5 Records:")
print(data.head())

# Display dataset information
print("\nDataset Information:")
print(data.info())

# Display dataset shape
print("\nDataset Shape:")
print(data.shape)

# Display column names
print("\nColumn Names:")
print(data.columns.tolist())

# Check missing values
print("\nMissing Values:")
print(data.isnull().sum())
