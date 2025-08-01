import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

# Sample movie data (replace with actual data for a real application)
data = {
    'title': ['Movie A', 'Movie B', 'Movie C', 'Movie D', 'Movie E'],
    'joy': [0.8, 0.2, 0.9, 0.1, 0.7],
    'sadness': [0.2, 0.7, 0.1, 0.9, 0.3],
    'anger': [0.1, 0.3, 0.0, 0.2, 0.5],
    'fear': [0.1, 0.4, 0.0, 0.6, 0.2]
}
df = pd.DataFrame(data)

# Function to get movie recommendations based on emotional profile
def recommend_movies(joy, sadness, anger, fear):
    user_profile = np.array([joy, sadness, anger, fear]).reshape(1, -1)
    
    #Handle potential errors in input data
    if not all(0 <= val <= 1 for val in [joy, sadness, anger, fear]):
        raise ValueError("Emotional values must be between 0 and 1.")

    movie_profiles = df[['joy', 'sadness', 'anger', 'fear']].values
    similarities = cosine_similarity(user_profile, movie_profiles)
    
    #Handle cases where no movies match the profile
    if np.all(similarities == 0):
        return "No movies match your emotional profile. Please try again."

    recommended_indices = np.argsort(similarities[0])[::-1]
    recommendations = df['title'].iloc[recommended_indices].tolist()
    return recommendations

# Example usage:  Simulate a user's emotional state
user_joy = 0.9
user_sadness = 0.1
user_anger = 0.2
user_fear = 0.0

try:
    recommendations = recommend_movies(user_joy, user_sadness, user_anger, user_fear)
    print(f"Recommended movies based on your emotional profile: {recommendations}")
except ValueError as e:
    print(f"Error: {e}")