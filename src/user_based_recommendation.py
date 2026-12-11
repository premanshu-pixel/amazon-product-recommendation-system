
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

# Load cleaned dataset
data = pd.read_csv("dataset/cleaned_reviews.csv")

# Select users with at least 20 ratings
user_counts = data['UserId'].value_counts()
active_users = user_counts[user_counts >= 20].index

data = data[data['UserId'].isin(active_users)]

# Select products with at least 20 ratings
product_counts = data['ProductId'].value_counts()
popular_products = product_counts[product_counts >= 20].index

data = data[data['ProductId'].isin(popular_products)]

print("Filtered Dataset Shape:", data.shape)

# Select a manageable sample of users
selected_users = data['UserId'].value_counts().head(300).index
data = data[data['UserId'].isin(selected_users)]

# Create User-Product Rating Matrix
rating_matrix = data.pivot_table(
    index='UserId',
    columns='ProductId',
    values='Score'
).fillna(0)

print("Rating Matrix Shape:", rating_matrix.shape)

# Calculate user similarity
similarity = cosine_similarity(rating_matrix)

similarity_df = pd.DataFrame(
    similarity,
    index=rating_matrix.index,
    columns=rating_matrix.index
)

# Recommendation function
def recommend_products(user_id, top_n=5):

    if user_id not in similarity_df.index:
        print("User not found!")
        return

    similar_users = similarity_df[user_id].sort_values(
        ascending=False
    ).iloc[1:6]

    recommendations = {}

    for similar_user in similar_users.index:

        user_ratings = rating_matrix.loc[similar_user]

        for product, rating in user_ratings.items():

            if rating > 0 and rating_matrix.loc[user_id, product] == 0:
                recommendations[product] = max(
                    recommendations.get(product, 0),
                    rating
                )

    recommended = sorted(
        recommendations.items(),
        key=lambda x: x[1],
        reverse=True
    )[:top_n]

    print("\nRecommended Products for User:", user_id)

    for product, score in recommended:
        print("Product ID:", product, "| Rating:", score)


# Test recommendation
test_user = rating_matrix.index[0]

recommend_products(test_user)
