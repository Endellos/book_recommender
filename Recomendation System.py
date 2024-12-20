import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Load the dataset (modify the path as needed)
data = pd.read_csv('data.csv')

# Preview the dataset
print(data.head())

# Combine relevant text fields for vectorization
data['combined_features'] = data['title'] + " " + data['subtitle'] + " " + data['authors'] + " " + data['categories'] + " " + data['description']
# Vectorize the combined textual features
tfidf = TfidfVectorizer(stop_words='english')
tfidf_matrix = tfidf.fit_transform(data['combined_features'])

# Compute cosine similarity matrix
cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)

# Preview the similarity matrix
print(cosine_sim)


# Function to get book recommendations based on a given book title
def recommend_books(book_title, cosine_sim=cosine_sim, df=data):
    # Find the index of the book that matches the title
    idx = df.index[df['title'] == book_title][0]

    # Get the pairwise similarity scores of all books with that book
    sim_scores = list(enumerate(cosine_sim[idx]))

    # Sort the books based on similarity scores
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)

    # Get the indices of the most similar books
    sim_scores = sim_scores[1:6]  # Top 5 recommendations
    book_indices = [i[0] for i in sim_scores]

    # Return the top 5 most similar books
    return df.iloc[book_indices][['title', 'authors', 'categories', 'average_rating']]


# Example: Recommend books similar to "Gilead"
recommendations = recommend_books("Gilead")
print(recommendations)
