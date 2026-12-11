
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

# Load cleaned dataset
data = pd.read_csv("dataset/cleaned_reviews.csv")

# Select active users
user_counts = data['UserId'].value_counts()
active_users = user_counts[user_counts >= 20].index

data = data[data['UserId'].isin(active_users)]

# Select popular products
product_counts = data['ProductId'].value_counts()
popular_products = product_counts[product_counts >= 20].index

data = data[data['ProductId'].isin(popular_products)]

# Select top 300 users
selected_users = data['UserId'].value_counts().head(300).index
data = data[data['UserId'].isin(selected_users)]

# Create User-Product Matrix
rating_matrix = data.pivot_table(
    index='UserId',
    columns='ProductId',
    values='Score'
).fillna(0)

# Calculate product similarity
item_similarity = cosine_similarity(rating_matrix.T)

item_similarity_df = pd.DataFrame(
    item_similarity,
    index=rating_matrix.columns,
    columns=rating_matrix.columns
)

# Recommendation function
def recommend_products(user_id, top_n=5):

    if user_id not in rating_matrix.index:
        print("User not found!")
        return

    user_ratings = rating_matrix.loc[user_id]
    rated_products = user_ratings[user_ratings > 0]

    scores = {}

    for product, rating in rated_products.items():

        similar_products = item_similarity_df[product].sort_values(
            ascending=False
        ).iloc[1:6]

        for similar_product, similarity in similar_products.items():

            if user_ratings[similar_product] == 0:

                scores[similar_product] = (
                    scores.get(similar_product, 0)
                    + similarity * rating
                )

    recommendations = sorted(
        scores.items(),
        key=lambda x: x[1],
        reverse=True
    )[:top_n]

    print("\nItem-Based Recommendations for:", user_id)

    for product, score in recommendations:
        print("Product ID:", product, "| Score:", round(score, 3))


# Test recommendation
test_user = rating_matrix.index[0]

recommend_products(test_user)
