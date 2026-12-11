
import pandas as pd
import matplotlib.pyplot as plt

# Load dataset
data = pd.read_csv("dataset/cleaned_reviews.csv")

# Basic statistics
total_users = data['UserId'].nunique()
total_products = data['ProductId'].nunique()
total_ratings = len(data)

# Recommendation methods
models = [
    "User-Based CF",
    "Item-Based CF"
]

# Display comparison
comparison = pd.DataFrame({
    "Model": models,
    "Method": [
        "User Similarity",
        "Product Similarity"
    ],
    "Approach": [
        "Cosine Similarity",
        "Cosine Similarity"
    ]
})

print("\nRecommendation Model Comparison")
print(comparison)

print("\nDataset Statistics")
print("Total Users:", total_users)
print("Total Products:", total_products)
print("Total Ratings:", total_ratings)

# Plot comparison
plt.figure(figsize=(8, 5))

plt.bar(
    models,
    [1, 1]
)

plt.title("Collaborative Filtering Models Implemented")
plt.ylabel("Implementation Status")
plt.ylim(0, 1.2)

plt.savefig("model_comparison.png")
plt.show()

print("\nComparison completed!")
