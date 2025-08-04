import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
from surprise import Dataset, Reader, SVD, KNNBaseline, accuracy
from surprise.model_selection import train_test_split as surprise_train_test_split

# Paths
data_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'data', 'processed'))
ratings_path = os.path.join(data_dir, 'ratings.csv')

# 1. Load data
ratings = pd.read_csv(ratings_path)
print(f"Loaded {len(ratings)} ratings")

# 2. Train/Test split for baseline
train_df, test_df = train_test_split(ratings, test_size=0.2, random_state=42)

# 3. Baseline: Global mean predictor
def baseline_predict(train, test):
    mu = train['rating'].mean()
    preds = np.full(len(test), mu)
    # Compute MSE and then RMSE since older sklearn versions may not support 'squared=False'
    mse = mean_squared_error(test['rating'], preds)
    rmse = np.sqrt(mse)
    print(f"Baseline (global mean) RMSE: {rmse:.4f}")

# 4. Surprise dataset setup (use only user_id, item_id, rating)
reader = Reader(rating_scale=(1, 5))
data = Dataset.load_from_df(ratings[['user_id', 'item_id', 'rating']], reader)
trainset, testset = surprise_train_test_split(data, test_size=0.2, random_state=42)

# 5. User-User and Item-Item Collaborative Filtering (KNNBaseline)
def knn_cf(sim_options, name):
    algo = KNNBaseline(sim_options=sim_options)
    algo.fit(trainset)
    preds = algo.test(testset)
    rmse = accuracy.rmse(preds, verbose=False)
    print(f"{name} CF RMSE: {rmse:.4f}")

# 6. Matrix Factorization via SVD
def svd_mf():
    algo = SVD(n_factors=50, n_epochs=20, lr_all=0.005, reg_all=0.02)
    algo.fit(trainset)
    preds = algo.test(testset)
    rmse = accuracy.rmse(preds, verbose=False)
    print(f"SVD MF RMSE: {rmse:.4f}")

if __name__ == '__main__':
    # Run baseline
    baseline_predict(train_df, test_df)

    # Run KNN-based CF
    knn_cf({'user_based': True, 'name': 'cosine'}, 'User-User')
    knn_cf({'user_based': False, 'name': 'cosine'}, 'Item-Item')

    # Run matrix factorization
    svd_mf()

    print("Model training and evaluation complete.")
