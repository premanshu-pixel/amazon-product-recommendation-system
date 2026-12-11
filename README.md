# Amazon Product Recommendation System

## About the Project

The Amazon Product Recommendation System is a Data Science and Machine Learning project that recommends products to users based on their previous ratings and the preferences of other users.

This project uses **Collaborative Filtering** to generate personalized product recommendations using the Amazon Fine Food Reviews dataset.

## Features

- User-Based Collaborative Filtering
- Item-Based Collaborative Filtering
- Product recommendations based on user ratings
- Model comparison using Precision@K, Recall@K, and RMSE
- Data analysis and visualization
- Interactive Streamlit dashboard

## Technologies Used

- Python
- Pandas and NumPy
- Scikit-learn
- Matplotlib and Seaborn
- Streamlit
- Git and GitHub

## Dataset

The project uses the Amazon Fine Food Reviews dataset from Kaggle.

Dataset link: https://www.kaggle.com/datasets/snap/amazon-fine-food-reviews

Download `Reviews.csv` and place it inside the `dataset/` folder.

**Note:** Dataset files are not included in this repository because of their large file size.

## Project Structure

```text
recommendation-engine/
│
├── dataset/
│   └── (Download dataset here)
│
├── src/
│   ├── inspect_data.py
│   ├── preprocess_data.py
│   ├── analyze_data.py
│   ├── user_based_recommendation.py
│   ├── item_based_recommendation.py
│   ├── compare_models.py
│   ├── evaluate_models.py
│   └── visualize_results.py
│
├── dashboard/
│   └── app.py
│
├── README.md
├── requirements.txt
└── .gitignore
```

## Installation and Setup

1. Clone the repository:

```bash
git clone https://github.com/premanshu-pixel/amazon-product-recommendation-system.git
```

2. Open the project folder:

```bash
cd amazon-product-recommendation-system
```

3. Create a virtual environment:

```bash
python -m venv venv
```

4. Activate the environment:

```bash
venv\Scripts\activate
```

5. Install the required libraries:

```bash
pip install -r requirements.txt
```

6. Download the dataset from Kaggle and place `Reviews.csv` inside the `dataset/` folder.

## Running the Project

Run the preprocessing script:

```bash
python src/preprocess_data.py
```

Run the recommendation algorithms:

```bash
python src/user_based_recommendation.py
```

```bash
python src/item_based_recommendation.py
```

Run model evaluation:

```bash
python src/evaluate_models.py
```

Launch the Streamlit dashboard:

```bash
streamlit run dashboard/app.py
```

## Recommendation Techniques

**1. User-Based Collaborative Filtering**

Finds users with similar rating patterns and recommends products that similar users liked.

**2. Item-Based Collaborative Filtering**

Finds products with similar rating patterns and recommends products based on a user's previous ratings.

## Model Evaluation

The recommendation models are evaluated using:

- Precision@K
- Recall@K
- Root Mean Squared Error (RMSE)

The project also includes visual comparisons of model performance.

## Future Improvements

- Display actual product names instead of Product IDs.
- Improve recommendation accuracy.
- Integrate real-time