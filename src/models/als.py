"""
Alternating Least Squares (ALS) matrix factorization for implicit feedback,
implemented from scratch following Hu, Koren & Volinsky (2008),
"Collaborative Filtering for Implicit Feedback Datasets".

Why implement this instead of calling a library (e.g. `implicit`)?
The algorithm is genuinely simple to derive and implement correctly with
numpy/scipy, and doing so end to end -- confidence weighting, the closed-form
per-row least-squares update, and validating convergence against a known
ground-truth structure -- demonstrates the underlying math rather than
treating it as a black box. It also removes any dependency-install risk
from a compiled C-extension library.

Core idea: implicit feedback (view/purchase counts) isn't a rating -- a
count of 0 doesn't mean "hated it," it means "no signal yet." Hu et al.
handle this by converting counts into a *confidence* that a preference of 1
(interacted) or 0 (didn't) is correct:

    confidence(u, i) = 1 + alpha * count(u, i)

and solving, alternately fixing item factors Y and solving for user factors
X (and vice versa), the regularized weighted least squares problem:

    min_X,Y  sum_u,i  c_ui * (p_ui - x_u^T y_i)^2  +  lambda * (||X||^2 + ||Y||^2)

Each alternating step has a closed-form solution per row (user or item):

    x_u = (Y^T C_u Y + lambda*I)^-1 Y^T C_u p_u
"""

from __future__ import annotations

import logging

import numpy as np
from scipy import sparse

logger = logging.getLogger(__name__)


class ImplicitALS:
    """Alternating Least Squares matrix factorization for implicit feedback."""

    def __init__(
        self,
        n_factors: int = 20,
        n_iterations: int = 15,
        regularization: float = 0.1,
        confidence_scaling: float = 40.0,
        random_state: int = 42,
    ):
        self.n_factors = n_factors
        self.n_iterations = n_iterations
        self.regularization = regularization
        self.alpha = confidence_scaling
        self.random_state = random_state
        self.user_factors: np.ndarray | None = None
        self.item_factors: np.ndarray | None = None
        self.loss_history: list[float] = []

    def _init_factors(self, n_users: int, n_items: int) -> None:
        rng = np.random.default_rng(self.random_state)
        scale = 0.01
        self.user_factors = rng.normal(0, scale, size=(n_users, self.n_factors))
        self.item_factors = rng.normal(0, scale, size=(n_items, self.n_factors))

    def _als_step(
        self,
        confidence_matrix: sparse.csr_matrix,
        fixed_factors: np.ndarray,
        n_rows: int,
    ) -> np.ndarray:
        """One ALS half-step: solve for `n_rows` new factor rows given the
        other side's fixed factors, using the closed-form weighted ridge
        regression solution per row."""
        n_factors = fixed_factors.shape[1]
        YtY = fixed_factors.T @ fixed_factors  # (n_factors, n_factors), shared across all rows
        reg_I = self.regularization * np.eye(n_factors)

        new_factors = np.zeros((n_rows, n_factors))
        for row in range(n_rows):
            start, end = (
                confidence_matrix.indptr[row],
                confidence_matrix.indptr[row + 1],
            )
            col_indices = confidence_matrix.indices[start:end]
            confidences = confidence_matrix.data[start:end]

            if len(col_indices) == 0:
                # No interactions at all for this row (e.g. a cold-start item
                # or a user with zero training interactions) -- leave factors
                # at their small random initialization rather than solving
                # an under-determined system.
                continue

            Y_subset = fixed_factors[col_indices]  # (n_nonzero, n_factors)
            # p_ui = 1 for every observed interaction here (implicit feedback)
            C_minus_I = confidences - 1.0
            A = YtY + (Y_subset * C_minus_I[:, None]).T @ Y_subset + reg_I
            b = (Y_subset * confidences[:, None]).sum(axis=0)
            new_factors[row] = np.linalg.solve(A, b)

        return new_factors

    def _compute_loss(
        self,
        confidence_csr: sparse.csr_matrix,
        user_factors: np.ndarray,
        item_factors: np.ndarray,
    ) -> float:
        """Weighted reconstruction loss (sampled over observed interactions
        only, for tractability) plus regularization -- used to confirm
        monotonic convergence, not as a metric reported anywhere else."""
        coo = confidence_csr.tocoo()
        pred = np.sum(user_factors[coo.row] * item_factors[coo.col], axis=1)
        error = (1.0 - pred) ** 2 * coo.data
        reg = self.regularization * (np.sum(user_factors**2) + np.sum(item_factors**2))
        return float(error.sum() + reg)

    def fit(self, interaction_counts: sparse.csr_matrix) -> "ImplicitALS":
        n_users, n_items = interaction_counts.shape
        self._init_factors(n_users, n_items)

        confidence = interaction_counts.copy().astype(np.float64)
        confidence.data = 1.0 + self.alpha * confidence.data
        confidence_csr = confidence.tocsr()
        confidence_csc = confidence.tocsc()

        logger.info(
            "Starting ALS: %d users, %d items, %d factors, %d iterations",
            n_users,
            n_items,
            self.n_factors,
            self.n_iterations,
        )
        for iteration in range(self.n_iterations):
            self.user_factors = self._als_step(confidence_csr, self.item_factors, n_users)
            self.item_factors = self._als_step(confidence_csc.T.tocsr(), self.user_factors, n_items)

            loss = self._compute_loss(confidence_csr, self.user_factors, self.item_factors)
            self.loss_history.append(loss)
            logger.info("Iteration %d/%d - loss: %.2f", iteration + 1, self.n_iterations, loss)

        return self

    def recommend_scores(self, user_id_idx: int) -> np.ndarray:
        """Predicted preference scores for every item, for one user (0-indexed)."""
        return self.user_factors[user_id_idx] @ self.item_factors.T

    def save(self, path: str) -> None:
        np.savez_compressed(
            path,
            user_factors=self.user_factors,
            item_factors=self.item_factors,
            loss_history=np.array(self.loss_history),
        )

    @classmethod
    def load(cls, path: str, **init_kwargs) -> "ImplicitALS":
        data = np.load(path)
        model = cls(**init_kwargs)
        model.user_factors = data["user_factors"]
        model.item_factors = data["item_factors"]
        model.loss_history = list(data["loss_history"])
        return model
