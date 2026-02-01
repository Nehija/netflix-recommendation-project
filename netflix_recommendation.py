import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Load dataset
df = pd.read_csv("dataset/netflix_titles.csv")

# Show basic info
print(df.head())
print(df.info())abff
print(df.describe())

# Handle missing values and duplicates
df = df.drop_duplicates()
df = df.fillna("")

# Plot top genres
genre_counts = df['listed_in'].str.split(', ').explode().value_counts().head(10)

print(genre_counts)   # check data is not empty

genre_counts.plot(kind='bar')
plt.title("Top Netflix Genres")
plt.xlabel("Genre")
plt.ylabel("Count")
plt.show()



# Create combined features
df['combined_features'] = df['title'] + " " + df['listed_in'] + " " + df['description']

# TF-IDF
vectorizer = TfidfVectorizer(stop_words='english')
tfidf_matrix = vectorizer.fit_transform(df['combined_features'])

# Cosine similarity
cosine_sim = cosine_similarity(tfidf_matrix)

def recommend_movies(title):
    idx = df[df["title"].str.lower() == title.lower()].index

    if len(idx) == 0:
        return "Movie not found in dataset"

    idx = idx[0]
    sim_scores = list(enumerate(cosine_sim[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)

    movie_indices = [i[0] for i in sim_scores[1:6]]
    return df["title"].iloc[movie_indices]

movie_name = input("Enter a Netflix movie or show: ")
print("\nRecommended Movies:")
print(recommend_movies(movie_name))







