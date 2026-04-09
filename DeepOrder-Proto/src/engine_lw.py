"""
DeepOrder Prototype - Ledoit-Wolf 随机降噪引擎。

用于对高噪声样本协方差矩阵进行收缩估计，提升矩阵稳健性与可逆性。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf


@dataclass
class LedoitWolfEngine:
    """
    Ledoit-Wolf 协方差收缩引擎。
    """

    def shrink_covariance(self, timeseries_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        计算原始样本协方差矩阵，并返回 Ledoit-Wolf 收缩后的稳健协方差矩阵。

        Args:
            timeseries_df: 时序数据，行为时间（周/日），列为资产（SKU/品类）序列。

        Returns:
            (sample_cov_df, robust_cov_df)
            - sample_cov_df: 原始样本协方差矩阵；
            - robust_cov_df: Ledoit-Wolf 收缩协方差矩阵。
        """
        if timeseries_df.shape[0] < 2:
            raise ValueError("[LedoitWolfEngine] 至少需要 2 个时间点才能计算协方差。")
        if timeseries_df.shape[1] < 2:
            raise ValueError("[LedoitWolfEngine] 至少需要 2 个资产维度。")
        if timeseries_df.isna().any().any():
            raise ValueError("[LedoitWolfEngine] 输入包含 NaN，请先做缺失值处理。")

        # 原始样本协方差（按列资产计算）
        sample_cov_df = timeseries_df.cov()

        # Ledoit-Wolf 接收 numpy 格式，shape=(n_samples, n_features)
        lw = LedoitWolf(store_precision=True, assume_centered=False)
        lw.fit(timeseries_df.values)
        robust_cov = lw.covariance_
        robust_cov_df = pd.DataFrame(
            robust_cov, index=timeseries_df.columns, columns=timeseries_df.columns
        )

        eig_sample = np.linalg.eigvalsh(sample_cov_df.values)
        eig_robust = np.linalg.eigvalsh(robust_cov_df.values)

        print(f"[LedoitWolfEngine] 输入时序矩阵 shape={timeseries_df.shape}")
        print(f"[LedoitWolfEngine] 样本协方差 shape={sample_cov_df.shape}")
        print(f"[LedoitWolfEngine] 收缩协方差 shape={robust_cov_df.shape}")
        print(f"[LedoitWolfEngine] 收缩强度 shrinkage_={lw.shrinkage_:.6f}")
        print(
            "[LedoitWolfEngine] 样本协方差特征值范围=",
            (float(eig_sample.min()), float(eig_sample.max())),
        )
        print(
            "[LedoitWolfEngine] 收缩协方差特征值范围=",
            (float(eig_robust.min()), float(eig_robust.max())),
        )
        return sample_cov_df, robust_cov_df

