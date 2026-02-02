import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

@staticmethod
def load_and_prepare():
    movies = pd.read_csv("ml_latest_small/movies.csv")


    def clean_genres(x):
        if x == '(no genres listed)' or pd.isna(x):
            return 'unknown'
        return x.replace('|', ' ')

    movies['genres_clean'] = movies['genres'].apply(clean_genres)

    tfidf = TfidfVectorizer()
    tfidf_matrix = tfidf.fit_transform(movies['genres_clean'])
    cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)

    return movies, cosine_sim


def recommend(title, movies, cosine_sim, n=5):
    if title not in movies['title'].values:
        return []

    idx = movies[movies['title'] == title].index[0]
    scores = list(enumerate(cosine_sim[idx]))
    scores = sorted(scores, key=lambda x: x[1], reverse=True)[1:n+1]

    return movies['title'].iloc[[i[0] for i in scores]]
