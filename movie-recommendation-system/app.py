import streamlit as st
import pandas as pd
from recommender import recommend_movies

st.set_page_config(page_title="Movie Recommender", layout="centered")

st.title("🎬 Movie Recommendation System")
st.write("Select a movie and get similar recommendations")

movies = pd.read_csv("data/movies.csv")
movie_list = movies['title'].tolist()

selected_movie = st.selectbox("Choose a movie:", movie_list)

if st.button("Recommend"):
    recommendations = recommend_movies(selected_movie)

    if recommendations:
        st.subheader("Recommended Movies:")
        for movie in recommendations:
            st.write("👉", movie)
    else:
        st.write("No recommendations found.")
