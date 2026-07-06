# System Architecture

## 1. High-level pipeline

```mermaid
flowchart LR
    A[Synthetic Interaction Generator\nwith engineered latent structure] --> B[From-Scratch ALS\nMatrix Factorization]
    A --> C[Content-Based Item Similarity\ncategory + price]
    B --> D[Warm-item Recommendations]
    C --> E[Cold-start Recommendations]
    D --> F[FastAPI /recommend]
    E --> F
    C --> G[FastAPI /similar-items]
```

## 2. Why an *engineered* latent structure in the synthetic data

Every user and item gets a true latent taste/style vector across
`n_latent_segments` segments; interaction propensity is generated as the
dot product of those vectors -- a genuine low-rank structure, not just
random noise. This makes it possible to write controlled tests asking "does
our from-scratch ALS actually recover a structure close to the true one?"
rather than only checking that training completes without an error. See
`tests/test_als.py::test_als_recovers_known_low_rank_structure`.

## 3. A documented data-generation bug: popularity baked into "ground truth"

An earlier version of the generator applied the same activity-scale factor
to both users *and* items. Averaged over many users with a symmetric
Dirichlet prior, an item's mean true propensity across the population
converges almost exactly (correlation 1.000, verified numerically) to that
item's own scale factor -- meaning "popularity" was entirely determined by
an item's arbitrary size, not by which users' segments it actually served.

The practical consequence: a trivial "recommend what's popular" baseline
became *unbeatable*, not because it was a good heuristic, but because the
synthetic ground truth didn't reward personalization at all. This was
caught by comparing the from-scratch ALS model against a popularity
baseline (a standard practice in real recommender-system evaluation, not
optional polish) rather than only checking that the model trained without
error.

**Fix:** the activity-scale factor is now applied only to users (some
users are just more active -- realistic); item profiles are left as
unit-sum Dirichlet draws, so an item's appeal depends on *which* segment it
serves, not an arbitrary overall size. After the fix, ALS clearly beats
both the popularity and random baselines (see Results in the README).

## 4. A second documented bug: content-based similarity backwards

The first content-based similarity implementation concatenated one-hot
category with standardized log-price into a single vector and took cosine
similarity. A test asking "are two same-category items more similar than
two different-category items?" failed: same-category items with slightly
different prices scored *lower* similarity than different-category items
that happened to share a price, because the unbounded, signed standardized
price feature could dominate or invert what the small one-hot category
dimensions contributed to the cosine angle.

**Fix:** category similarity (1.0 if same category, 0.0 otherwise) and
price similarity (a bounded Gaussian kernel on log-price, naturally in
[0, 1]) are computed *separately* and combined with explicit weights,
rather than relying on raw cosine over a naively concatenated heterogeneous
feature vector.

## 5. Why ALS from scratch, not a library

The Alternating Least Squares algorithm (Hu, Koren & Volinsky 2008) has a
closed-form per-row update that's genuinely tractable to implement
correctly with numpy/scipy. Implementing it directly -- confidence
weighting, the per-row weighted ridge regression solve, and validating
convergence against known ground truth -- demonstrates the underlying math
rather than treating collaborative filtering as a black box, and removes
any dependency-install risk from a compiled C-extension library.

## 6. Why warm and cold-start recommendations are returned as separate lists

ALS scores and content-based similarity scores are on different, mutually
incomparable numeric scales. Merging them into a single ranked list would
silently favor whichever score happens to have a larger numeric range, not
whichever recommendation is actually better. The API returns
`recommendations` (ALS, warm items) and `cold_start_recommendations`
(content-based, new products) as two distinct lists -- mirroring how real
e-commerce UIs commonly present "Recommended for you" and "New arrivals"
as separate sections rather than one blended ranking.

## 7. Deployment scope

The Docker image runs the **entire pipeline at build time** (generate data
-> train ALS + content similarity -> evaluate against baselines), so a
model that fails to train, or a code change that breaks the pipeline, fails
the image build itself. This mirrors the same design choice made in the
other repos in this series.
