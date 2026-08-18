# Netflix Movie Recommendation

Course project for **Information Technology** (CE30120), Isfahan University of Technology, Spring 2024, Dr. Manshaei.

The project is a remake of the Netflix Prize: predict the rating a user would give a movie they have not rated yet, and cut RMSE relative to a simple baseline. The report covers collaborative filtering (memory-based, model-based, hybrid), sparsity, cold start, scalability, and the 2006 Prize (BellKor’s Pragmatic Chaos, latent-factor plus neighborhood models). The notebook is the applied half: the public Netflix Prize dump, EDA, similarity, and a stack of rating models scored with RMSE and MAPE.

## Data

Kaggle Netflix Prize files (`combined_data_1.txt` … `_4.txt`, `movie_titles.csv`). Ratings are merged into `(movie, user, rating, date)`, duplicates and NaNs dropped, then split **80/20** in time order into `train.csv` / `test.csv`. The user–movie matrix is stored sparse (`train_sparse_matrix.npz`). Most cells are empty; a few users and a few popular movies account for most ratings. New users and new movies in the test split are treated as a cold-start check.

## Notebook pipeline

1. **EDA** — rating histogram, ratings per month, per-user and per-movie counts, weekday effects, global / user / movie averages.
2. **Similarity** — user–user (full and TruncatedSVD-reduced) and movie–movie cosine on the sparse matrix; nearest movies looked up as a sanity check.
3. **Features for regression** — for each `(user, movie)` pair: global mean, user mean, movie mean, and top similar users/movies (the “13 features”).
4. **Models** (sklearn / XGBoost / Surprise):
   - XGBoost on those 13 features
   - Surprise baseline (`μ + b_u + b_i`)
   - XGBoost + baseline predictions
   - KNNBaseline (user–user and item–item)
   - SVD and SVD++ (implicit feedback)
   - XGBoost stacking the Surprise outputs, with and without the original 13 features
5. **Comparison** — all test RMSEs land around **1.07** on the sampled split; Surprise baselines/KNN/SVD overfit the train set (train RMSE can drop to ~0.3–0.9) while test stays near the same 1.07. Stacking does not beat the simple Surprise baseline by much on this sample.

The notebook expects the Prize files next to it; they are not in this repo (they are large and licensed separately).

## Files

- `Report.pdf` — survey and Prize writeup (Persian)
- `Netflix-Movie-Recommendation.ipynb` — EDA and models
