# Movie Recommendation System

A content-based movie recommendation system built using Natural Language Processing (NLP), TF-IDF vectorization, and cosine similarity. The project analyzes movie metadata such as title, overview, genres, and tagline to recommend movies similar to a selected title.

## Overview

This project explores how textual movie information can be transformed into numerical features and used to find similar films. Instead of relying on user ratings alone, the system recommends movies based on shared content characteristics, making it suitable for a simple, interpretable recommendation engine.

## Features

- Text preprocessing for movie descriptions and metadata
- Genre and description-based feature generation
- TF-IDF vectorization for keyword weighting
- Cosine similarity to compute similarity between movies
- Recommendation function for returning similar movies
- Easy-to-follow notebook workflow for experimentation and learning

## Project Structure

- `movies.ipynb` — main notebook containing data preparation, model building, and recommendations
- `movies_metadata.csv` — movie dataset used for training and similarity analysis
- `README.md` — project overview and usage guide

## Methodology

1. Load the movie metadata dataset.
2. Select relevant columns such as title, overview, genres, and tagline.
3. Clean missing and duplicate values.
4. Combine textual features into a unified `tags` field.
5. Preprocess text using lowercasing, punctuation removal, stopword removal, and lemmatization.
6. Convert the cleaned text into TF-IDF vectors.
7. Compute cosine similarity between all movie vectors.
8. Recommend the top similar movies for a given title.

## Tech Stack

- Python
- pandas
- NumPy
- scikit-learn
- NLTK
- Matplotlib / Seaborn

## Setup

Install the required dependencies:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn nltk
```

Then open and run the notebook in Jupyter or VS Code:

```bash
jupyter notebook movies.ipynb
```

## Example Usage

```python
recommend('Avatar', n=10)
```

This returns the top 10 movies most similar to Avatar based on the textual similarity score.

## Notes

This is a classic example of a content-based recommender system. It performs well for metadata-driven recommendations, but it does not incorporate collaborative filtering, user behavior, or real-time personalization.

## License

This project is intended for educational and learning purposes.

## Author

Built as a machine learning / NLP project for movie recommendation analysis and experimentation.
