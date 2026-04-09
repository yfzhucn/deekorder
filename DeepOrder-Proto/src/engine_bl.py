"""
DeepOrder Prototype - Black-Litterman 意图融合引擎。

将“基准先验（Prior）”与“买手主观观点（Views）”通过协方差与置信矩阵进行融合，
输出后验期望收益与后验权重，服务订货决策。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np


@dataclass
class BlackLittermanEngine:
    """
    Black-Litterman 简化实现。

    Attributes:
        tau: 先验协方差缩放系数，通常取较小正数（如 0.05）。
        risk_aversion: 风险厌恶系数，用于从后验收益反推出权重。
    """

    tau: float = 0.05
    risk_aversion: float = 2.5

    def _validate_inputs(
        self,
        prior_weights: np.ndarray,
        cov_matrix: np.ndarray,
        views_P: np.ndarray,
        views_Q: np.ndarray,
        omega: np.ndarray,
    ) -> Tuple[int, int]:
        """
        检查矩阵维度一致性。

        Returns:
            (n_assets, n_views)
        """
        if prior_weights.ndim != 1:
            raise ValueError("[BlackLittermanEngine] prior_weights 必须是一维向量。")
        if cov_matrix.ndim != 2 or cov_matrix.shape[0] != cov_matrix.shape[1]:
            raise ValueError("[BlackLittermanEngine] cov_matrix 必须是方阵。")
        if views_P.ndim != 2:
            raise ValueError("[BlackLittermanEngine] views_P 必须是二维矩阵。")
        if views_Q.ndim != 1:
            raise ValueError("[BlackLittermanEngine] views_Q 必须是一维向量。")
        if omega.ndim != 2 or omega.shape[0] != omega.shape[1]:
            raise ValueError("[BlackLittermanEngine] omega 必须是方阵。")

        n_assets = prior_weights.shape[0]
        n_views = views_P.shape[0]
        if cov_matrix.shape != (n_assets, n_assets):
            raise ValueError("[BlackLittermanEngine] cov_matrix 维度与 prior_weights 不匹配。")
        if views_P.shape[1] != n_assets:
            raise ValueError("[BlackLittermanEngine] views_P 列数必须等于资产个数。")
        if views_Q.shape[0] != n_views:
            raise ValueError("[BlackLittermanEngine] views_Q 长度必须等于观点个数。")
        if omega.shape != (n_views, n_views):
            raise ValueError("[BlackLittermanEngine] omega 维度必须与观点个数一致。")
        return n_assets, n_views

    def compute_posterior(
        self,
        prior_weights: np.ndarray,
        cov_matrix: np.ndarray,
        views_P: np.ndarray,
        views_Q: np.ndarray,
        omega: np.ndarray,
    ) -> np.ndarray:
        """
        根据 Black-Litterman 公式计算后验权重。

        公式（简化版）：
        E[R] = [(tau*Sigma)^-1 + P^T*Omega^-1*P]^-1 * [(tau*Sigma)^-1*Pi + P^T*Omega^-1*Q]

        其中：
        - Pi 为先验隐含收益，常用 Pi = delta * Sigma * w_prior
        - 最后将后验收益映射为权重：w_post = (1/delta) * Sigma^-1 * E[R]

        Args:
            prior_weights: 先验权重向量，shape=(n_assets,)。
            cov_matrix: 协方差矩阵，shape=(n_assets, n_assets)。
            views_P: 观点映射矩阵，shape=(n_views, n_assets)。
            views_Q: 观点预期向量，shape=(n_views,)。
            omega: 观点置信误差协方差，shape=(n_views, n_views)。

        Returns:
            posterior_weights: 后验权重向量，shape=(n_assets,)。
        """
        w_prior = np.asarray(prior_weights, dtype=float).reshape(-1)
        sigma = np.asarray(cov_matrix, dtype=float)
        p = np.asarray(views_P, dtype=float)
        q = np.asarray(views_Q, dtype=float).reshape(-1)
        omg = np.asarray(omega, dtype=float)

        n_assets, n_views = self._validate_inputs(w_prior, sigma, p, q, omg)
        if self.tau <= 0:
            raise ValueError("[BlackLittermanEngine] tau 必须为正数。")
        if self.risk_aversion <= 0:
            raise ValueError("[BlackLittermanEngine] risk_aversion 必须为正数。")

        # 先验隐含收益 Pi = δΣw
        pi = self.risk_aversion * sigma @ w_prior

        tau_sigma = self.tau * sigma
        tau_sigma_inv = np.linalg.pinv(tau_sigma)
        omega_inv = np.linalg.pinv(omg)

        middle_inv = tau_sigma_inv + p.T @ omega_inv @ p
        middle = np.linalg.pinv(middle_inv)
        rhs = tau_sigma_inv @ pi + p.T @ omega_inv @ q
        posterior_returns = middle @ rhs

        # 将后验收益映射为权重，并进行归一化，便于订货占比分配解释
        posterior_weights_raw = (1.0 / self.risk_aversion) * np.linalg.pinv(sigma) @ posterior_returns
        weight_sum = np.sum(posterior_weights_raw)
        if np.isclose(weight_sum, 0.0):
            posterior_weights = posterior_weights_raw
        else:
            posterior_weights = posterior_weights_raw / weight_sum

        print(f"[BlackLittermanEngine] n_assets={n_assets}, n_views={n_views}")
        print(f"[BlackLittermanEngine] prior_weights shape={w_prior.shape}")
        print(f"[BlackLittermanEngine] cov_matrix shape={sigma.shape}")
        print(f"[BlackLittermanEngine] views_P shape={p.shape}, views_Q shape={q.shape}")
        print(f"[BlackLittermanEngine] omega shape={omg.shape}")
        print("[BlackLittermanEngine] 先验隐含收益 Pi=", np.round(pi, 6))
        print("[BlackLittermanEngine] 后验收益 E[R]=", np.round(posterior_returns, 6))
        print("[BlackLittermanEngine] 后验权重（归一化）=", np.round(posterior_weights, 6))
        return posterior_weights

