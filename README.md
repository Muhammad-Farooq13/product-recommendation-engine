# E-Commerce Product Recommendation Engine

[![CI](https://img.shields.io/badge/CI-GitHub%20Actions-2088FF?logo=githubactions&logoColor=white)](.github/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue?logo=python&logoColor=white)](pyproject.toml)
[![NumPy](https://img.shields.io/badge/ALS-from--scratch%20numpy%2Fscipy-013243?logo=numpy&logoColor=white)](src/models/als.py)
[![scikit-learn](https://img.shields.io/badge/content--based-scikit--learn-F7931E?logo=scikitlearn&logoColor=white)](src/models/content_based.py)
[![FastAPI](https://img.shields.io/badge/serving-FastAPI-009688?logo=fastapi&logoColor=white)](src/api/main.py)
[![Docker](https://img.shields.io/badge/container-Docker-2496ED?logo=docker&logoColor=white)](docker/Dockerfile)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

A hybrid recommendation engine: **Alternating Least Squares matrix
factorization implemented from scratch** (following Hu, Koren & Volinsky
2008) for personalized recommendations, plus a **content-based fallback**
for the cold-start problem pure collaborative filtering cannot solve at
all — brand-new products with zero interaction history.

This README documents two real bugs, found and fixed with controlled
tests before shipping, not after: a data-generation flaw that made a
trivial "just recommend what's popular" baseline unbeatable, and a
content-based similarity bug that ranked same-category items as *less*
similar than different-category ones. Both are in
[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) in full.

---

## Table of Contents

- [Business Problem](#business-problem)
- [Architecture](#architecture)
- [Project Structure](#project-structure)
- [Dataset](#dataset)
- [Why ALS From Scratch](#why-als-from-scratch)
- [Two Bugs Caught Before Shipping](#two-bugs-caught-before-shipping)
- [Results](#results)
- [Installation & Usage](#installation--usage)
- [API](#api)
- [Testing & CI](#testing--ci)
- [Deployment](#deployment)
- [Future Work](#future-work)
- [License](#license)
- [Contact](#contact)

---

## Business Problem

Personalization drives significant revenue in e-commerce — but pure
collaborative filtering has a fundamental blind spot: it can only
recommend items that already have interaction history. A brand-new product
launch gets zero recommendations from a CF model on day one, precisely
when merchandising teams most need it to get initial visibility.

**Who faces this problem:** any e-commerce platform, marketplace, or
content platform with a growing catalog and a "new arrivals" problem.

**Current industry approaches:**
- **Pure collaborative filtering** (matrix factorization, neighborhood
  methods) — strong once items have interaction history, structurally
  blind to anything new.
- **Pure content-based filtering** — solves cold-start but misses the
  cross-category serendipity collaborative filtering captures (customers
  who buy X also buy seemingly-unrelated Y).
- **Rule-based "new arrivals" carousels** — better than nothing, but not
  personalized at all.

**This system's approach:** a hybrid that uses each technique for what
it's actually good at — ALS for warm items with real interaction signal,
content-based similarity specifically for the cold-start items ALS cannot
touch — and keeps the two recommendation lists separate rather than forcing
an artificial blended ranking across incomparable scores.

---

## Architecture

Full diagrams and both documented bugs in
[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

```mermaid
flowchart LR
    A[Synthetic Interactions] --> B[From-Scratch ALS]
    A --> C[Content-Based Similarity]
    B --> D[/recommend: warm items/]
    C --> E[/recommend: cold-start items/]
    C --> F[/similar-items/]
```

---

## Project Structure

```
product-recommendation-engine/
├── src/
│   ├── data_generation/generate_data.py   # synthetic interactions with engineered latent structure
│   ├── models/
│   │   ├── als.py                         # from-scratch Implicit ALS (Hu/Koren/Volinsky)
│   │   ├── content_based.py               # category+price similarity, cold-start fallback
│   │   ├── evaluation.py                  # precision@k, recall@k, NDCG@k
│   │   └── train.py                       # trains + evaluates vs popularity/random baselines
│   └── api/
│       ├── main.py                        # FastAPI recommendation service
│       └── schemas.py                     # Pydantic response models
├── tests/                                 # 38 pytest tests, incl. ground-truth ALS recovery
│                                           #   and the two bug-regression tests below
├── configs/config.yaml                    # single source of truth for the pipeline
├── docs/                                  # architecture (both bugs documented), API, deployment
├── docker/Dockerfile                      # runs the FULL pipeline at build time
├── docker-compose.yml
├── .github/workflows/ci.yml               # lint, test, docker build + smoke test
├── Makefile
└── requirements.txt
```

---

## Dataset

Real e-commerce interaction logs are proprietary. `src/data_generation/generate_data.py`
generates synthetic data with a genuine, controllable latent structure:

- **2,000 users, 500 items**, 8 true latent taste/style segments
- Interaction propensity = dot product of user and item latent vectors — a
  real low-rank structure, not random noise, so ALS's recovery of it can be
  checked against ground truth
- **~46,000 implicit interactions** (view/purchase counts), ~4.6% density
  — realistic e-commerce sparsity
- **25 items with zero training interactions** — simulated cold-start
  products
- Deterministic with a fixed seed — `make pipeline` reproduces the exact
  same dataset and metrics every time

---

## Why ALS From Scratch

The Alternating Least Squares algorithm for implicit feedback (Hu, Koren &
Volinsky, 2008) has a closed-form per-row weighted ridge-regression update
that's genuinely implementable correctly with numpy/scipy — confidence
weighting, the alternating solve, and validating convergence against known
ground truth. Doing this by hand rather than calling a library
demonstrates the underlying math and removes any dependency-install risk
from a compiled C-extension package.

---

## Two Bugs Caught Before Shipping

### Bug 1: popularity accidentally baked into the ground truth

The first version of the synthetic data generator applied the same
"activity scale" factor to both users and items. Averaged over many users,
an item's mean true propensity converges almost exactly (**correlation
1.000**, verified numerically) to that item's own scale factor — meaning
"popularity" was entirely an artifact of arbitrary item size, not
personalization. The practical result: a trivial popularity baseline
became *unbeatable* by ALS, not because ALS was wrong, but because the
data didn't reward personalization at all.

**Fix:** the activity-scale factor is now applied only to users (real
users do vary in overall activity — that's fine); items are left as
unit-sum Dirichlet draws, so an item's appeal depends on *which* segment
it serves, not its size. `tests/test_generate_data.py::test_item_factors_without_activity_scale_have_no_magnitude_variation`
guards against this regressing.

### Bug 2: content-based similarity ranked same-category items as *less* similar

Concatenating one-hot category with standardized log-price into a single
vector, then taking cosine similarity, let the unbounded, signed price
feature dominate or invert the categorical signal. Two same-category items
with slightly different prices scored **lower** similarity (~0.0) than two
different-category items that happened to share a price (~0.33) — backwards.

**Fix:** category similarity (binary, same/different) and price similarity
(a bounded Gaussian kernel on log-price) are computed **separately** and
combined with explicit weights, rather than relying on raw cosine over a
naive concatenation. `tests/test_content_based.py::test_same_category_different_price_still_beats_different_category_same_price`
guards against this regressing.

---

## Results

ALS is evaluated against **both** a random baseline and a popularity
baseline — the standard comparison any real recommender-system evaluation
should report, not optional polish:

<p align="center">
  <img src="assets/als_vs_baselines.png" width="95%" alt="ALS vs random and popularity baselines across precision@10, recall@10, NDCG@10" />
</p>

| Method | Precision@10 | Recall@10 | NDCG@10 |
|---|---|---|---|
| Random | 0.0104 | 0.0226 | 0.0162 |
| Popularity | 0.0104 | 0.0226 | 0.0166 |
| **ALS (champion)** | **0.0124** | **0.0269** | **0.0187** |

ALS beats popularity by **~19%** on precision@10 and recall@10, and
**~13%** on NDCG@10 — a real, if modest, personalization signal, honestly
reported at the scale this synthetic dataset actually supports (absolute
numbers are small because the test set holds out only ~4-5 interactions
per user against a 500-item catalog).

**Cold-start content-based fallback:** for the 25 items with zero training
interactions, content-based similarity scores correlate with true
user-specific propensity (from synthetic ground truth) at **rank
correlation 0.176** — positive and meaningful, though modest, using only
category and price similarity with no interaction data whatsoever.

*(Regenerate with `make pipeline` — deterministic with the fixed seed, so these numbers reproduce exactly.)*

---

## Installation & Usage

```bash
git clone <YOUR_GITHUB_URL>
cd product-recommendation-engine
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

make pipeline    # generate data -> train ALS + content-based, evaluate vs baselines
make api         # FastAPI at http://localhost:8003
```

## API

Interactive docs at `http://localhost:8003/docs`. Full reference:
[`docs/API.md`](docs/API.md).

```bash
curl "http://localhost:8003/recommend/1?k=5"
curl "http://localhost:8003/similar-items/1?k=5"
```

## Testing & CI

```bash
make test
```

38 tests across six files, including:
- **`test_als_recovers_known_low_rank_structure`** — verifies the
  from-scratch ALS implementation actually recovers a known ground-truth
  structure, not just that it runs.
- **`test_als_beats_random_baseline_precision`** and the two bug-regression
  tests described above — permanent guards against both bugs this project
  documents reappearing.

```
======================== 38 passed in ~2s ==========================
```

`.github/workflows/ci.yml` runs this on every push across Python 3.11 and
3.12: ruff lint, black format check, the full `generate → train` pipeline,
pytest with coverage, then a real Docker build and container smoke-test
against `/health` and `/recommend/1`.

## Deployment

See [`docs/DEPLOYMENT.md`](docs/DEPLOYMENT.md). The Docker image runs the
**entire pipeline at build time** — data generation and model training
happen inside the build itself, so a broken pipeline fails the build.

```bash
docker build -f docker/Dockerfile -t product-recommendation-api .
docker run -p 8003:8003 product-recommendation-api
```

> As with the other repos in this series, I couldn't execute `docker build`
> itself in the sandbox used to author this project (no Docker daemon
> available there) — every individual pipeline command was independently
> verified in isolation instead, and CI executes a real build + smoke-test
> on every push.

## Future Work

- Data-driven cold-start evaluation (early post-launch click signal) once
  real data replaces the synthetic ground-truth-based check
- Hyperparameter search over ALS regularization/factors with a proper
  validation split, rather than the current fixed configuration
- A learned blending model (rather than two separate lists) once enough
  real user feedback exists to calibrate relative trust between ALS and
  content-based scores
- Implicit feedback beyond raw counts — dwell time, cart-adds vs. purchases
  weighted differently

## License

MIT — see [LICENSE](LICENSE).

## Contact

**Muhammad Farooq Shafi**
Email: [mfarooqsgafee333@gmail.com](mailto:mfarooqsgafee333@gmail.com)
LinkedIn: [linkedin.com/in/muhammadfarooqshafi](https://www.linkedin.com/in/muhammadfarooqshafi/)
Facebook: [facebook.com/profile.php?id=61575167257313](https://www.facebook.com/profile.php?id=61575167257313)
GitHub: https://github.com/Muhammad-Farooq13
