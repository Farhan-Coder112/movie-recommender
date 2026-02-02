import streamlit as st
from recommender import load_and_prepare, recommend

st.set_page_config(page_title="🎬 Movie Recommender", layout="centered")

st.title("🎬 Movie Recommendation System")
st.write("Get movie suggestions based on genre similarity")

# Load data once
@st.cache_data
def load_data():
    return load_and_prepare()

movies, cosine_sim = load_data()

movie_list = movies['title'].values

selected_movie = st.selectbox(
    "Select a movie you like:",
    movie_list
)

num_recs = st.slider("Number of recommendations", 1, 10, 5)

if st.button("Recommend 🎥"):
    recommendations = recommend(selected_movie, movies, cosine_sim, num_recs)

    if not recommendations.empty:

        st.subheader("Recommended Movies:")
        for movie in recommendations:
            st.write("👉", movie)
    else:
        st.warning("Movie not found.")
