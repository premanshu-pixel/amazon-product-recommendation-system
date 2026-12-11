
import pandas as pd

# Load dataset
data = pd.read_csv("dataset/Reviews.csv")

print("Original Dataset Shape:", data.shape)

# Select required columns
data = data[['UserId', 'ProductId', 'Score']]

# Remove missing values
data = data.dropna()

# Remove duplicate user-product ratings
data = data.drop_duplicates(
    subset=['UserId', 'ProductId']
)

# Convert ratings into numeric values
data['Score'] = pd.to_numeric(
    data['Score'], errors='coerce'
)

data = data.dropna(subset=['Score'])

# Keep valid ratings between 1 and 5
data = data[
    (data['Score'] >= 1) &
    (data['Score'] <= 5)
]

print("Cleaned Dataset Shape:", data.shape)

# Save cleaned dataset
data.to_csv(
    "dataset/cleaned_reviews.csv",
    index=False
)

print("\nData preprocessing completed!")
print("Cleaned dataset saved successfully.")
