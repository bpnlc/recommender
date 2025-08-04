import os
import pandas as pd
import numpy as np
from surprise import Dataset, Reader, SVD, KNNBaseline
from surprise.model_selection import train_test_split as surprise_train_test_split
from collections import defaultdict

# 1. Load data
base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
ratings_path = os.path.join(base_dir, 'data', 'processed', 'ratings.csv')
ratings = pd.read_csv(ratings_path)

# 2. Prepare Surprise dataset
def get_surprise_data(ratings_df, test_size=0.2, seed=42):
    reader = Reader(rating_scale=(1, 5))
    data = Dataset.load_from_df(ratings_df[['user_id', 'item_id', 'rating']], reader)
    return surprise_train_test_split(data, test_size=test_size, random_state=seed)

# 3. Utility: Top-N recommendations

def get_top_n(predictions, n=10):
    top_n = defaultdict(list)
    for uid, iid, true_r, est, _ in predictions:
        top_n[uid].append((iid, est))
    # Sort and keep top n
    for uid, user_ratings in top_n.items():
        user_ratings.sort(key=lambda x: x[1], reverse=True)
        top_n[uid] = [iid for (iid, _) in user_ratings[:n]]
    return top_n

# 4. Metrics: Precision@K, Recall@K, NDCG@K

def precision_recall_ndcg_at_k(predictions, k=10, threshold=4.0):
    # Build ground truth
    actual = defaultdict(list)
    for uid, iid, true_r, est, _ in predictions:
        if true_r >= threshold:
            actual[uid].append(iid)
    # Top-N
    top_n = get_top_n(predictions, n=k)

    precisions = []
    recalls = []
    ndcgs = []

    for uid, pred_items in top_n.items():
        true_items = set(actual.get(uid, []))
        if not true_items:
            continue
        # Precision@K
        hits = sum((1 for iid in pred_items if iid in true_items))
        precisions.append(hits / k)
        # Recall@K
        recalls.append(hits / len(true_items))
        # NDCG@K
        dcg = 0.0
        for idx, iid in enumerate(pred_items):
            rel = 1.0 if iid in true_items else 0.0
            if rel > 0:
                dcg += rel / np.log2(idx + 2)
        # Ideal DCG
        idcg = sum(1.0 / np.log2(i + 2) for i in range(min(len(true_items), k)))
        ndcgs.append(dcg / idcg if idcg > 0 else 0)

    return {
        'Precision@{}'.format(k): np.mean(precisions) if precisions else 0,
        'Recall@{}'.format(k): np.mean(recalls) if recalls else 0,
        'NDCG@{}'.format(k): np.mean(ndcgs) if ndcgs else 0,
    }

# 5. Evaluate algorithms

def evaluate_algorithm(algo, trainset, testset, name):
    algo.fit(trainset)
    preds = algo.test(testset)
    metrics = precision_recall_ndcg_at_k(preds, k=10, threshold=4.0)
    print(f"{name} Results:")
    for metric, value in metrics.items():
        print(f"  {metric}: {value:.4f}")
    print()

if __name__ == '__main__':
    # Split data
    trainset, testset = get_surprise_data(ratings)

    # User-User CF
    user_cf = KNNBaseline(sim_options={'user_based': True, 'name': 'cosine'})
    evaluate_algorithm(user_cf, trainset, testset, 'User-User CF')

    # Item-Item CF
    item_cf = KNNBaseline(sim_options={'user_based': False, 'name': 'cosine'})
    evaluate_algorithm(item_cf, trainset, testset, 'Item-Item CF')

    # Matrix Factorization (SVD)
    svd = SVD(n_factors=50, n_epochs=20, lr_all=0.005, reg_all=0.02)
    evaluate_algorithm(svd, trainset, testset, 'SVD MF')

    print('Ranking evaluation complete!')
