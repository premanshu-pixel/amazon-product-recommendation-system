
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.model_selection import train_test_split

# Load dataset
data = pd.read_csv("dataset/cleaned_reviews.csv")

print("Original Dataset Shape:", data.shape)

# Filter active users
user_counts = data['UserId'].value_counts()
active_users = user_counts[user_counts >= 20].index
data = data[data['UserId'].isin(active_users)]

# Filter popular products
product_counts = data['ProductId'].value_counts()
popular_products = product_counts[product_counts >= 20].index
data = data[data['ProductId'].isin(popular_products)]

# Select top 300 users
selected_users = data['UserId'].value_counts().head(300).index
data = data[data['UserId'].isin(selected_users)]

# Split dataset
train_data, test_data = train_test_split(
    data,
    test_size=0.2,
    random_state=42
)

# Create rating matrix
rating_matrix = train_data.pivot_table(
    index='UserId',
    columns='ProductId',
    values='Score'
).fillna(0)

print("\nTraining Matrix Shape:", rating_matrix.shape)
print("Testing Data Shape:", test_data.shape)

# Calculate similarities
user_similarity = cosine_similarity(rating_matrix)
item_similarity = cosine_similarity(rating_matrix.T)

user_similarity_df = pd.DataFrame(
    user_similarity,
    index=rating_matrix.index,
    columns=rating_matrix.index
)

item_similarity_df = pd.DataFrame(
    item_similarity,
    index=rating_matrix.columns,
    columns=rating_matrix.columns
)


# User-Based Rating Prediction
def predict_user_rating(user_id, product_id):

    if user_id not in rating_matrix.index:
        return np.nan

    if product_id not in rating_matrix.columns:
        return np.nan

    similar_users = user_similarity_df[user_id].drop(user_id)

    ratings = rating_matrix[product_id]

    common_users = ratings[ratings > 0].index
    similar_users = similar_users.loc[
        similar_users.index.intersection(common_users)
    ]

    if len(similar_users) == 0:
        return np.nan

    top_users = similar_users.sort_values(
        ascending=False
    ).head(10)

    top_ratings = rating_matrix.loc[top_users.index, product_id]

    denominator = np.abs(top_users).sum()

    if denominator == 0:
        return np.nan

    prediction = np.dot(top_users, top_ratings) / denominator

    return np.clip(prediction, 1, 5)


# Item-Based Rating Prediction
def predict_item_rating(user_id, product_id):

    if user_id not in rating_matrix.index:
        return np.nan

    if product_id not in rating_matrix.columns:
        return np.nan

    user_ratings = rating_matrix.loc[user_id]

    rated_products = user_ratings[user_ratings > 0]

    similarities = item_similarity_df[product_id][
        rated_products.index
    ]

    top_items = similarities.sort_values(
        ascending=False
    ).head(10)

    if len(top_items) == 0:
        return np.nan

    ratings = user_ratings[top_items.index]

    denominator = np.abs(top_items).sum()

    if denominator == 0:
        return np.nan

    prediction = np.dot(top_items, ratings) / denominator

    return np.clip(prediction, 1, 5)


# Evaluation function
def evaluate_model(predict_function, model_name):

    actual = []
    predicted = []

    for _, row in test_data.iterrows():

        prediction = predict_function(
            row['UserId'],
            row['ProductId']
        )

        if not np.isnan(prediction):

            actual.append(row['Score'])
            predicted.append(prediction)

    if len(actual) == 0:
        print("No predictions available for", model_name)
        return None

    rmse = np.sqrt(
        mean_squared_error(actual, predicted)
    )

    mae = mean_absolute_error(actual, predicted)

    print("\n", model_name, "Evaluation")
    print("Evaluated Ratings:", len(actual))
    print("RMSE:", round(rmse, 4))
    print("MAE:", round(mae, 4))

    return {
        "Model": model_name,
        "RMSE": rmse,
        "MAE": mae,
        "Evaluated Ratings": len(actual)
    }


# Evaluate both models
user_results = evaluate_model(
    predict_user_rating,
    "User-Based CF"
)

item_results = evaluate_model(
    predict_item_rating,
    "Item-Based CF"
)

# Save results
results = pd.DataFrame([
    result for result in [user_results, item_results]
    if result is not None
])

print("\nFinal Rating Prediction Comparison")
print(results)

results.to_csv(
    "rating_prediction_results.csv",
    index=False
)

print("\nEvaluation completed successfully!")
