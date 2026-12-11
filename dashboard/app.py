
import streamlit as st
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

# Page configuration
st.set_page_config(
    page_title="Product Recommendation System",
    page_icon="🛒",
    layout="wide"
)

st.title("🛒 Amazon Product Recommendation System")
st.write("Collaborative Filtering Recommendation Engine")

# Load dataset
@st.cache_data
def load_data():
    return pd.read_csv("dataset/cleaned_reviews.csv")

data = load_data()

# Prepare recommendation model
@st.cache_resource
def prepare_model(data):

    # Select active users
    user_counts = data['UserId'].value_counts()
    active_users = user_counts[user_counts >= 20].index

    filtered_data = data[
        data['UserId'].isin(active_users)
    ]

    # Select popular products
    product_counts = filtered_data['ProductId'].value_counts()
    popular_products = product_counts[product_counts >= 20].index

    filtered_data = filtered_data[
        filtered_data['ProductId'].isin(popular_products)
    ]

    # Select top 300 users
    selected_users = (
        filtered_data['UserId'].value_counts().head(300).index
    )

    filtered_data = filtered_data[
        filtered_data['UserId'].isin(selected_users)
    ]

    # Create rating matrix
    rating_matrix = filtered_data.pivot_table(
        index='UserId',
        columns='ProductId',
        values='Score'
    ).fillna(0)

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

    return rating_matrix, user_similarity_df, item_similarity_df


with st.spinner("Preparing recommendation models..."):
    rating_matrix, user_similarity_df, item_similarity_df = prepare_model(data)


# User-Based Recommendation
def user_based_recommend(user_id, top_n=5):

    similar_users = user_similarity_df[user_id].sort_values(
        ascending=False
    ).iloc[1:6]

    scores = {}

    for similar_user, similarity in similar_users.items():

        user_ratings = rating_matrix.loc[similar_user]

        for product, rating in user_ratings.items():

            if rating > 0 and rating_matrix.loc[user_id, product] == 0:

                scores[product] = (
                    scores.get(product, 0) + similarity * rating
                )

    return sorted(
        scores.items(),
        key=lambda x: x[1],
        reverse=True
    )[:top_n]


# Item-Based Recommendation
def item_based_recommend(user_id, top_n=5):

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

    return sorted(
        scores.items(),
        key=lambda x: x[1],
        reverse=True
    )[:top_n]


# Sidebar
st.sidebar.header("Recommendation Settings")

recommendation_type = st.sidebar.selectbox(
    "Choose Recommendation Algorithm",
    ["User-Based CF", "Item-Based CF"]
)

user_ids = rating_matrix.index.tolist()

selected_user = st.sidebar.selectbox(
    "Select User ID",
    user_ids
)

top_n = st.sidebar.slider(
    "Number of Recommendations",
    min_value=1,
    max_value=10,
    value=5
)


# Dataset statistics
st.subheader("Dataset Overview")

col1, col2, col3 = st.columns(3)

col1.metric("Total Users", f"{data['UserId'].nunique():,}")
col2.metric("Total Products", f"{data['ProductId'].nunique():,}")
col3.metric("Total Ratings", f"{len(data):,}")


# Generate recommendations
if st.button("Get Recommendations"):

    if recommendation_type == "User-Based CF":
        recommendations = user_based_recommend(
            selected_user, top_n
        )
    else:
        recommendations = item_based_recommend(
            selected_user, top_n
        )

    st.subheader("Recommended Products")

    if recommendations:

        recommendation_df = pd.DataFrame(
            recommendations,
            columns=["Product ID", "Recommendation Score"]
        )

        recommendation_df["Recommendation Score"] = (
            recommendation_df["Recommendation Score"].round(3)
        )

        st.dataframe(
            recommendation_df,
            use_container_width=True,
            hide_index=True
        )

    else:
        st.warning("No recommendations found for this user.")

# User rating history
st.subheader("User Rating History")

user_history = rating_matrix.loc[selected_user]
user_history = user_history[user_history > 0].sort_values(
    ascending=False
)

st.write("Products already rated by the selected user:")

st.dataframe(
    user_history.rename("Rating").reset_index(),
    use_container_width=True,
    hide_index=True
)
# Model Performance Comparison
st.divider()

st.header("📊 Model Performance Comparison")

results = pd.read_csv("model_evaluation_results.csv")

st.dataframe(
    results.round(4),
    use_container_width=True,
    hide_index=True
)

# Performance metrics
st.subheader("Best Recommendation Model")

best_model = results.loc[
    results["Precision@5"].idxmax()
]

st.metric(
    "Best Model",
    best_model["Model"]
)

st.metric(
    "Precision@5",
    f"{best_model['Precision@5']:.2%}"
)

st.metric(
    "Recall@5",
    f"{best_model['Recall@5']:.2%}"
)

st.success("Recommendation System is ready!")
