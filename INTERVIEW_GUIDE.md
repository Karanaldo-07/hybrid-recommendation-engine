# Interview guide · Personalized Movie Ranking and Recommendation Diversity

## 30 seconds

Which unseen films should a viewer explore first? Compare six ranking strategies, adjust preferences and inspect the contribution of each signal to each recommendation. Across 93 returning viewers, hybrid NDCG@10 was 0.171 versus 0.157 for popularity. Precision@10 was 0.146 versus 0.125. The blend covered 12.6% of eligible films versus 4.6% for popularity, but mean genre diversity fell from 0.706 to 0.654. The hybrid missed every future like for 47 of 93 viewers. SVD alone had the widest coverage. A genre-only ranker repeatedly surfaced similar titles, with a zero-hit rate of 79.6%.

## Two-minute walkthrough

Compare personalized movie rankings, novelty and coverage on unseen ratings. GroupLens Research at the University of Minnesota collected 100,000 ratings from 943 viewers on 1,682 films. Only the ratings and film metadata are read. The SHA-256 check pins the archive. Nulls, duplicate pairs, out-of-range ratings and invalid metadata fail the build.

For research use subject to [GroupLens conditions](https://files.grouplens.org/datasets/movielens/ml-100k-README.txt). Obtain separate permission before redistribution or commercial use. No endorsement is implied. Keep the archive and trained index local.

F. Maxwell Harper and Joseph A. Konstan (2015), [The MovieLens Datasets: History and Context](https://doi.org/10.1145/2827872), ACM TiiS 5(4), Article 19.

All 79,999 ratings before 1998-03-07 02:21:09 UTC form the training set. Ties at the cutoff belong to the 20,001 future rows. Training covers 751 viewers and 1,616 films at 6.59% density. Median history is 66 ratings per viewer and median volume is 23 ratings per film. A like is a rating of four or five. Even a low rating removes that title from the candidate set.

Each component is clipped at zero and divided by its maximum with a small numerical floor. The blend uses fixed weights. Popularity counts likes (10%). Genre overlap compares normalized multi-hot genre vectors with the viewer profile (10%). User collaborative filtering sums likes from up to 40 cosine neighbors weighted by similarity (25%). Item collaborative filtering adds item cosine similarities to liked films (20%). Truncated SVD learns 32-dimensional item vectors from the binary matrix. Projecting the profile onto those directions gives the final component (35%). Exact vector products are cheap at this scale. An unseen viewer gets popularity unless they supply favorite films.

### Evaluation protocol

Evaluate all unseen training films, without sampling negatives. Of 301 future viewers, 287 had at least one relevant known film. The warm group required five historical likes. Two users with shorter positive histories were excluded. Another 192 had no history. New items account for 95 of 11,303 future likes and were excluded. Default filters and no extra seeds were used.

| Warm ranker | Precision@10 | Recall@10 | NDCG@10 | Coverage | Diversity |
|---|---:|---:|---:|---:|---:|
| Popularity | .125 | .107 | .157 | .046 | .706 |
| Genres | .034 | .033 | .042 | .115 | .112 |
| User CF | .123 | .079 | .146 | .122 | .721 |
| Item CF | .134 | .067 | .151 | .082 | .727 |
| SVD | .118 | .102 | .146 | .189 | .723 |
| Hybrid | .146 | .109 | .171 | .126 | .654 |

Popularity for the separate cold group reached 0.307 precision, 0.075 recall and 0.331 NDCG at 10, with 0.006 coverage and 0.690 diversity. Precision, recall, NDCG and diversity are averaged per viewer. Coverage uses the union of all recommended films in a cohort.

Across 93 returning viewers, hybrid NDCG@10 was 0.171 versus 0.157 for popularity. Precision@10 was 0.146 versus 0.125. The blend covered 12.6% of eligible films versus 4.6% for popularity, but mean genre diversity fell from 0.706 to 0.654. The hybrid missed every future like for 47 of 93 viewers. SVD alone had the widest coverage. A genre-only ranker repeatedly surfaced similar titles, with a zero-hit rate of 79.6%. Small returning cohort, historical rating timestamps and incomplete exposure labels. Training contains 244 films without any likes. New films are outside the benchmark. Unrated items may still be relevant. These offline scores cannot establish commercial impact.

I would open the application and demonstrate the following workflow. Choose a viewer, optionally add one favorite or filter by genre, then click **Find films**. Expand **Top signal** for a score breakdown. The screen displays five picks and a fixed top-ten benchmark. Hiding titles makes a compact demonstration. Scores are relative ranking signals, not probabilities.

Use GET `/options` for training IDs and genres. POST `/recommend` accepts `{"user":1,"genre":"Drama","k":5}`. A missing or unknown user gets cold-start behavior. POST `/batch` returns ordered results for up to 32 requests. Try `[{"user":1},{"favorites":[1],"k":3},{}]` in the API docs. Unknown favorites or genres return HTTP 422. The limit is 20 seeds and 50 results per viewer.

## Trace the implementation

MovieLens ratings and genres → Global time split → Sparse interactions → Five scoring paths → Blended top K → Backtest and serving

- `source.py` prepares a reproducible input for the pipeline.
- `pipeline.py` builds [report.json](report.json). rank.py computes model scores and ranked lists.
- `app.py` serves the report and local Plotly bundle. `index.html` handles interaction and chart updates.
- `test_*.py` contains automated checks. GitHub Actions runs pytest without downloading raw data.

## Questions to answer at the keyboard

**1. What decision does the application support?**

Compare personalized movie rankings, novelty and coverage on unseen ratings.

**2. Where does the evidence come from?**

GroupLens Research at the University of Minnesota collected 100,000 ratings from 943 viewers on 1,682 films. Only the ratings and film metadata are read. The SHA-256 check pins the archive. Nulls, duplicate pairs, out-of-range ratings and invalid metadata fail the build.

For research use subject to [GroupLens conditions](https://files.grouplens.org/datasets/movielens/ml-100k-README.txt). Obtain separate permission before redistribution or commercial use. No endorsement is implied. Keep the archive and trained index local.

F. Maxwell Harper and Joseph A. Konstan (2015), [The MovieLens Datasets: History and Context](https://doi.org/10.1145/2827872), ACM TiiS 5(4), Article 19.

**3. How does a raw observation reach the screen?**

MovieLens ratings and genres → Global time split → Sparse interactions → Five scoring paths → Blended top K → Backtest and serving. The UI reads the generated report through /report.

**4. Why use a separate pipeline?**

A dashboard interaction should not trigger a new download or change the benchmark. The saved report gives everyone the same starting point.

**5. How can you detect an upstream change?**

Compare the input provenance, schema, row counts and release identifiers before re-running. Review changes to report.json before accepting them.

**6. Why use FastAPI and Plotly together?**

FastAPI provides a typed HTTP boundary and a local JavaScript bundle. Plotly lets the reader inspect points without rerunning Python.

**7. Why one timestamp boundary?**

A per-user split could train similarities on another viewer’s later feedback. A simultaneous cutoff prevents this.

**8. Why retain dislikes in a second matrix?**

They mark seen items. Using only likes as an exclusion mask could recommend films a viewer already rated poorly.

**9. How do the two collaborative paths differ?**

One finds viewers with similar histories. The other sums movie similarity to a seed set. Their neighborhoods need not agree.

**10. What does the SVD projection compute?**

If V contains retained item directions and q is the profile, V times the transpose of V times q reconstructs a low-rank item score vector without storing a square projector.

**11. Why avoid an approximate vector index?**

Only 1,616 films need scoring. Exact multiplication avoids index tuning and retrieval error.

**12. How is precision different from recall?**

Three hits in ten with six future likes give precision 0.30 and recall 0.50.

**13. What is NDCG?**

Each binary hit at rank r earns one divided by log2 of r plus one, with the plus one inside the logarithm. Divide by the best possible discounted sum for that user.

**14. How does diversity differ from coverage?**

Diversity averages pairwise cosine distances between the genre vectors within one list. Coverage counts distinct titles served across the cohort divided by the training catalog.

**15. Why could cold precision be higher?**

The cohort can have more future likes per viewer and a different popularity mix. Directly comparing two different groups confounds the method with eligibility.

**16. How do you attribute a recommendation?**

Show the weighted score contributed by each component. The largest term explains the dominant signal without implying causality.

**17. How are ties resolved?**

The catalog is sorted by movie ID. A stable descending sort preserves that order when scores tie.

**18. What breaks at much larger scale?**

Full catalog scoring becomes expensive. Retrieve candidate sets separately, measure retrieval recall, then rerank the union.

**19. What did the measured run show?**

Across 93 returning viewers, hybrid NDCG@10 was 0.171 versus 0.157 for popularity. Precision@10 was 0.146 versus 0.125.

**20. What would you tell a stakeholder?**

The blend covered 12.6% of eligible films versus 4.6% for popularity, but mean genre diversity fell from 0.706 to 0.654. The hybrid missed every future like for 47 of 93 viewers. SVD alone had the widest coverage. A genre-only ranker repeatedly surfaced similar titles, with a zero-hit rate of 79.6%.

**21. What restricts generalization?**

Small returning cohort, historical rating timestamps and incomplete exposure labels. Training contains 244 films without any likes. New films are outside the benchmark. Unrated items may still be relevant. These offline scores cannot establish commercial impact.

**22. What alternative would you try?**

Run rolling cutoffs with separate validation for blend weights and evaluate a diversity reranker on untouched test windows.

**23. How do you verify a change?**

Run pytest, rebuild the report and compare both totals and denominators against the committed result. Create a fixture with all boundary timestamps tied and inspect which rows enter training.

**24. How do you know the demo is using your new result?**

Restart the process, download /report and compare it with report.json. Request a cold ranking, add the first film as a favorite and verify that it disappears.

## Reproduce

From a clean checkout in Windows PowerShell, use Python 3.12 and run these commands in order.

```powershell
uv venv --python 3.12 --seed
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python pipeline.py
.\.venv\Scripts\python -m pytest -q
.\.venv\Scripts\python -m uvicorn app:app --port 8000
```

Install uv first or use `python -m venv .venv` with Python 3.12 instead of line one. On Linux use `python3.12 -m venv .venv` and `.venv/bin/python`. Open [the dashboard](http://127.0.0.1:8000) and [interactive API docs](http://127.0.0.1:8000/docs). Stop with Ctrl+C. The report is included for quick viewing. Run the pipeline before testing all features. Rebuild from the repository root. Restart the server after rebuilding. Only load artifacts generated locally. A Dockerfile is supplied for optional container builds. The image downloads and trains at startup. The container workflow starts from an empty cache and checks the trained service over HTTP. See the README for the smoke test.
