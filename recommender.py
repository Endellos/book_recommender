import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics.pairwise import cosine_similarity

# Load the dataset (Replace this with your full dataset)
data = pd.read_csv('data.csv')

# Fill NaN values with appropriate defaults
data['description'] = data['description'].fillna('')  # Empty string for text
data['categories'] = data['categories'].fillna('')  # Empty string for text
data['authors'] = data['authors'].fillna('')  # Empty string for text
data['average_rating'] = data['average_rating'].fillna(0)  # Default value for numerical
data['ratings_count'] = data['ratings_count'].fillna(0)  # Default value for numerical

# ---------------------------------------------
# 1. Preprocess Text Fields (TF-IDF Representation)
# ---------------------------------------------
# TF-IDF for 'description'
tfidf_description = TfidfVectorizer(stop_words='english', max_features=5000)
description_matrix = tfidf_description.fit_transform(data['description'])

# TF-IDF for 'categories'
tfidf_categories = TfidfVectorizer(stop_words='english')
categories_matrix = tfidf_categories.fit_transform(data['categories'])

# TF-IDF for 'authors'
tfidf_authors = TfidfVectorizer(stop_words='english')
authors_matrix = tfidf_authors.fit_transform(data['authors'])

# ---------------------------------------------
# 2. Normalize Numerical Fields
# ---------------------------------------------
# Normalize numerical fields (scale between 0 and 1)
scaler = MinMaxScaler()
numerical_features = scaler.fit_transform(data[['average_rating', 'ratings_count']])

# ---------------------------------------------
# 3. Compute Similarity Matrices
# ---------------------------------------------
# Cosine similarity for each feature
similarity_description = cosine_similarity(description_matrix)
similarity_categories = cosine_similarity(categories_matrix)
similarity_authors = cosine_similarity(authors_matrix)
similarity_numerical = cosine_similarity(numerical_features)

# ---------------------------------------------
# 4. Combine Similarities with Weights
# ---------------------------------------------
# Define weights for each feature
weights = {
    'description': 0.5,
    'categories': 0.2,
    'authors': 0.2,
    'numerical': 0.1
}

# Weighted combination of similarities
final_similarity = (
        weights['description'] * similarity_description +
        weights['categories'] * similarity_categories +
        weights['authors'] * similarity_authors +
        weights['numerical'] * similarity_numerical
)


# ---------------------------------------------
# 5. Recommend Books
# ---------------------------------------------
def recommend_books_by_title(title, similarity_matrix, data, top_n=5):
    """
    Recommends top-N similar books for a given book title.
    """
    # Find the index of the given title
    if title not in data['title'].values:
        return f"'{title}' not found in the dataset."

    book_idx = data[data['title'] == title].index[0]

    # Get similarity scores for the given book
    scores = list(enumerate(similarity_matrix[book_idx]))

    # Sort scores in descending order
    sorted_scores = sorted(scores, key=lambda x: x[1], reverse=True)

    # Get indices of top-N similar books (excluding the first, itself)
    top_books = sorted_scores[1:top_n + 1]

    # Return book titles
    return [data.iloc[i[0]]['title'] for i in top_books]


# ---------------------------------------------
# 7. Example Usage
# ---------------------------------------------
# Input book title and number of recommendations
input_title = "Death in the Clouds"  # Replace with any book title
top_n = 10  # Number of recommendations

# Get recommendations
recommendations = recommend_books_by_title(input_title, final_similarity, data, top_n=top_n)

# Print recommendations
print(f"Recommendations for '{input_title}': {recommendations}")