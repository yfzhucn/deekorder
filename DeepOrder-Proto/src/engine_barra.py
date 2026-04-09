"""
DeepOrder Prototype - 零售多因子归因引擎（Barra 思路简化版）。

核心能力：
1. 对主数据做类别编码 + 数值标准化；
2. 使用 PCA 提取核心隐性因子（累计解释方差 >= 90%）；
3. 对给定收益向量做因子回归，估计因子收益率。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


@dataclass
class BarraEngine:
    """
    零售多因子归因引擎。

    Attributes:
        variance_ratio_target: PCA 保留累计解释方差比例，默认 0.90。
    """

    variance_ratio_target: float = 0.90
    categorical_features: List[str] = field(
        default_factory=lambda: ["category", "price_tier", "color_type", "tech_tag"]
    )
    numeric_features: List[str] = field(default_factory=lambda: ["original_price"])

    def __post_init__(self) -> None:
        self.preprocessor: Optional[ColumnTransformer] = None
        self.pca: Optional[PCA] = None
        self.pipeline: Optional[Pipeline] = None
        self.factor_columns_: Optional[List[str]] = None
        self.sku_index_: Optional[pd.Index] = None
        self.factor_exposure_: Optional[pd.DataFrame] = None

    def _build_pipeline(self) -> Pipeline:
        """
        构建预处理 + PCA 的流水线。

        Returns:
            sklearn Pipeline 对象。
        """
        preprocessor = ColumnTransformer(
            transformers=[
                (
                    "cat",
                    OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                    self.categorical_features,
                ),
                ("num", StandardScaler(), self.numeric_features),
            ],
            remainder="drop",
        )

        # n_components 设为方差比例阈值时，PCA 会自动选择主成分个数
        pca = PCA(n_components=self.variance_ratio_target, svd_solver="full")
        pipeline = Pipeline(steps=[("preprocessor", preprocessor), ("pca", pca)])
        return pipeline

    def fit_transform(self, mdm_df: pd.DataFrame) -> pd.DataFrame:
        """
        对主数据进行因子暴露提取。

        Args:
            mdm_df: 主数据 DataFrame，必须包含 sku_id、类目与价格字段。

        Returns:
            因子暴露矩阵 DataFrame（index 为 sku_id，列为 factor_1, factor_2, ...）。
        """
        required_cols = set(["sku_id"] + self.categorical_features + self.numeric_features)
        missing = required_cols.difference(set(mdm_df.columns))
        if missing:
            raise ValueError(f"[BarraEngine] 缺失必要字段: {missing}")

        self.pipeline = self._build_pipeline()
        features_df = mdm_df[self.categorical_features + self.numeric_features].copy()
        transformed = self.pipeline.fit_transform(features_df)

        self.preprocessor = self.pipeline.named_steps["preprocessor"]
        self.pca = self.pipeline.named_steps["pca"]

        n_factors = transformed.shape[1]
        self.factor_columns_ = [f"factor_{i + 1}" for i in range(n_factors)]
        exposure_df = pd.DataFrame(
            transformed,
            columns=self.factor_columns_,
            index=mdm_df["sku_id"].values,
        )
        exposure_df.index.name = "sku_id"
        self.sku_index_ = exposure_df.index
        self.factor_exposure_ = exposure_df

        explained = np.cumsum(self.pca.explained_variance_ratio_)
        print(f"[BarraEngine] 输入主数据 shape={mdm_df.shape}")
        print(f"[BarraEngine] 因子暴露矩阵 shape={exposure_df.shape}")
        print(
            "[BarraEngine] PCA 累计解释方差（前10项）=",
            np.round(explained[:10], 4),
        )
        print(f"[BarraEngine] 最终累计解释方差={explained[-1]:.4f}")
        return exposure_df

    def factor_regression(
        self,
        exposure_matrix: pd.DataFrame | np.ndarray,
        returns: pd.Series | np.ndarray,
    ) -> pd.Series:
        """
        因子收益回归：R = X * F + eps。

        Args:
            exposure_matrix: 因子暴露矩阵，shape=(n_assets, n_factors)。
            returns: 资产收益向量，shape=(n_assets,)。

        Returns:
            因子收益率 Series，index 为 factor 名称。
        """
        if isinstance(exposure_matrix, pd.DataFrame):
            x = exposure_matrix.values
            factor_names = exposure_matrix.columns.tolist()
        else:
            x = np.asarray(exposure_matrix, dtype=float)
            factor_names = [f"factor_{i + 1}" for i in range(x.shape[1])]

        y = np.asarray(returns, dtype=float).reshape(-1)
        if x.shape[0] != y.shape[0]:
            raise ValueError(
                f"[BarraEngine] exposure_matrix 行数({x.shape[0]}) "
                f"与 returns 长度({y.shape[0]})不一致"
            )

        model = LinearRegression(fit_intercept=True)
        model.fit(x, y)
        y_hat = model.predict(x)

        factor_returns = pd.Series(model.coef_, index=factor_names, name="factor_return")
        r2 = model.score(x, y)
        rmse = float(np.sqrt(np.mean((y - y_hat) ** 2)))

        print(f"[BarraEngine] 回归输入 X shape={x.shape}, y shape={y.shape}")
        print(f"[BarraEngine] 线性回归 R^2={r2:.4f}, RMSE={rmse:.6f}")
        print("[BarraEngine] 因子收益率（前10项）=\n", factor_returns.head(10))
        print(f"[BarraEngine] 截距项（alpha）={model.intercept_:.6f}")
        return factor_returns

    def explain_one_sku(self, sku_id: str) -> pd.Series:
        """
        输出单个 SKU 的因子暴露分解，便于 notebook 演示。

        Args:
            sku_id: 目标 SKU ID。

        Returns:
            该 SKU 的因子暴露向量。
        """
        if self.factor_exposure_ is None:
            raise RuntimeError("[BarraEngine] 请先执行 fit_transform。")
        if sku_id not in self.factor_exposure_.index:
            raise KeyError(f"[BarraEngine] 未找到 sku_id={sku_id}")

        exposure = self.factor_exposure_.loc[sku_id]
        print(f"[BarraEngine] SKU={sku_id} 因子暴露分解：\n{exposure}")
        return exposure

