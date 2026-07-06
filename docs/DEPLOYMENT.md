# Deployment Guide

## Local (no Docker)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

make pipeline   # generate data -> train ALS + content-based, evaluate vs baselines
make api        # FastAPI at http://localhost:8003
```

## Docker

```bash
docker build -f docker/Dockerfile -t product-recommendation-api:latest .
docker run -p 8003:8003 product-recommendation-api:latest
```

The Dockerfile runs the entire pipeline (`generate_data` -> `train`) at
build time -- no external network access needed beyond `pip install`, since
this pipeline uses a from-scratch numpy/scipy ALS implementation rather
than a GPU-dependent framework. If the pipeline breaks, the build fails.

> As with the other repos in this series, I couldn't execute `docker build`
> itself in the sandbox used to author this project (no Docker daemon
> available there) -- but every individual command the Dockerfile runs was
> independently executed and verified in isolation in that same session,
> and CI does execute a real build + smoke-test on every push.

## docker-compose

```bash
docker compose up --build
```

API available at http://localhost:8003/docs

## Cloud deployment targets

Standard stateless container exposing port 8003 with a `/health` endpoint
— deploys as-is to Render, Railway, AWS App Runner/ECS Fargate, Azure
Container Apps, or Google Cloud Run.

## Swapping in real data

Replace `src/data_generation/generate_data.py`'s output with real
`users.csv` / `items.csv` / `interactions.csv` files matching the same
schema (`user_id`, `item_id`, `interaction_count`; `item_id`, `category`,
`price`), and the rest of the pipeline — ALS training, content-based
fallback, evaluation, and the API — runs unchanged. The one thing that
would need to be dropped is the `ground_truth_factors.npz`-based cold-start
evaluation (Section 3 of `docs/ARCHITECTURE.md`), which only exists because
the data is synthetic; a real deployment would instead rely on early
post-launch click signal or historical launch data for structurally
similar products to validate cold-start quality.
