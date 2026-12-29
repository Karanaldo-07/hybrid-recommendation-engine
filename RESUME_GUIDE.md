# Hybrid movie recommendation engine

Which unseen films should a viewer explore first? Compare six ranking strategies, adjust preferences and inspect the contribution of each signal to each recommendation.

List under personal projects. This is AI-assisted work. Use these bullets after reproducing the results and checking that you can explain the code. No employment or production deployment is implied.

- Built a hybrid recommender from 100,000 MovieLens ratings with sparse user and item collaborative filtering and 32-dimensional SVD embeddings.
- Benchmarked six rankers on a chronological split, measuring NDCG@10 of 0.171 for the hybrid and 0.157 for popularity across 93 returning viewers.
- Implemented explainable FastAPI recommendations, genre filtering and batch scoring for up to 32 requests with a separate cold-start benchmark.

**Skills** — Python, NumPy, SciPy, pandas, scikit-learn, FastAPI, Plotly, cosine similarity, sparse matrices, matrix factorization, ranking metrics, pytest.

## Evidence

Across 93 returning viewers, hybrid NDCG@10 was 0.171 versus 0.157 for popularity. Precision@10 was 0.146 versus 0.125. Small returning cohort, historical rating timestamps and incomplete exposure labels. Training contains 244 films without any likes. New films are outside the benchmark. Unrated items may still be relevant. These offline scores cannot establish commercial impact.

## Tailor the emphasis

- **Machine Learning Engineer** — Explain the sparse similarity products, projection and separation of offline fitting from serving.
- **Data Scientist** — Compare cohort eligibility, zero-hit rates and catalog exposure across methods.
- **Python Developer** — Demonstrate request validation, the batch contract and local dashboard.

[GitHub repository](https://github.com/Karanaldo-07/hybrid-recommendation-engine)
