
import pandas as pd

# Load cleaned dataset
data = pd.read_csv("dataset/cleaned_reviews.csv")

# Count unique users and products
total_users = data['UserId'].nunique()
total_products = data['ProductId'].nunique()
total_ratings = len(data)

print("Total Users:", total_users)
print("Total Products:", total_products)
print("Total Ratings:", total_ratings)

# Rating distribution
print("\nRating Distribution:")
print(data['Score'].value_counts().sort_index())

# Average rating
print("\nAverage Rating:", data['Score'].mean())

# Top 10 most rated products
print("\nTop 10 Most Rated Products:")
print(data['ProductId'].value_counts().head(10))

# Top 10 most active users
print("\nTop 10 Active Users:")
print(data['UserId'].value_counts().head(10))
