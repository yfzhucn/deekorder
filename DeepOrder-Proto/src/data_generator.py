"""
DeepOrder Prototype - 模拟数据构造器。

本模块用于构建两类数据：
1. 商品主数据（MDM）：包含 SKU 静态属性；
2. 进销存历史数据（ERP）：包含按周的销量与折扣率。

数据生成时注入了可解释业务逻辑，例如：
- “碳板”标签的 SKU 一般定价更高，但销量也普遍更高；
- “跑步”和“休闲”两大品类在周度层面存在正相关波动。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from faker import Faker


@dataclass
class MockDataGenerator:
    """
    生成 DeepOrder 原型所需的模拟数据。

    Attributes:
        n_skus: 生成的 SKU 数量，默认 600（满足至少 500 的要求）。
        n_weeks: 历史周数，默认 20。
        seed: 随机种子，用于保证实验可复现。
    """

    n_skus: int = 600
    n_weeks: int = 20
    seed: int = 42

    def __post_init__(self) -> None:
        """初始化随机数发生器与 Faker。"""
        self.rng = np.random.default_rng(self.seed)
        self.fake = Faker("zh_CN")
        Faker.seed(self.seed)

        self.categories: List[str] = ["跑步", "篮球", "休闲", "训练", "户外"]
        self.price_tiers: List[str] = ["高", "中", "低"]
        self.color_types: List[str] = ["亮色", "基础色"]
        self.tech_tags: List[str] = ["碳板", "防泼水", "缓震泡棉", "透气网面", "基础款"]

    def generate_mdm(self) -> pd.DataFrame:
        """
        生成商品主数据（MDM）。

        Returns:
            包含 sku_id, category, price_tier, color_type, tech_tag, original_price 的 DataFrame。
        """
        # 品类分布（跑步和休闲比例略高，模拟真实零售中的核心基础盘）
        category_probs = np.array([0.30, 0.16, 0.26, 0.16, 0.12], dtype=float)
        category_choices = self.rng.choice(
            self.categories, size=self.n_skus, p=category_probs
        )

        # 价格带与品类耦合：跑步/篮球更容易进入高价段
        price_tier_list: List[str] = []
        tech_tag_list: List[str] = []
        color_type_list: List[str] = []
        original_price_list: List[float] = []

        base_price_by_tier: Dict[str, Tuple[int, int]] = {
            "高": (1099, 1799),
            "中": (699, 1099),
            "低": (299, 699),
        }

        for cat in category_choices:
            if cat in {"跑步", "篮球"}:
                tier = self.rng.choice(self.price_tiers, p=[0.42, 0.40, 0.18])
            elif cat == "休闲":
                tier = self.rng.choice(self.price_tiers, p=[0.20, 0.52, 0.28])
            else:
                tier = self.rng.choice(self.price_tiers, p=[0.25, 0.45, 0.30])

            # 科技标签与价格带联动：高价段更可能带“碳板”等科技属性
            if tier == "高":
                tech = self.rng.choice(self.tech_tags, p=[0.38, 0.18, 0.20, 0.16, 0.08])
            elif tier == "中":
                tech = self.rng.choice(self.tech_tags, p=[0.20, 0.20, 0.26, 0.22, 0.12])
            else:
                tech = self.rng.choice(self.tech_tags, p=[0.06, 0.20, 0.24, 0.20, 0.30])

            color_type = self.rng.choice(self.color_types, p=[0.42, 0.58])
            min_price, max_price = base_price_by_tier[tier]
            base_price = float(self.rng.uniform(min_price, max_price))

            # 技术标签价格溢价（“碳板”显著更高）
            tech_premium = {
                "碳板": 280.0,
                "防泼水": 120.0,
                "缓震泡棉": 160.0,
                "透气网面": 90.0,
                "基础款": 0.0,
            }[tech]

            # 亮色一般需要更多工艺，给少量价格上浮（业务假设）
            color_premium = 45.0 if color_type == "亮色" else 0.0
            price_noise = float(self.rng.normal(0, 35))
            original_price = max(199.0, base_price + tech_premium + color_premium + price_noise)

            price_tier_list.append(tier)
            tech_tag_list.append(tech)
            color_type_list.append(color_type)
            original_price_list.append(round(original_price, 2))

        mdm_df = pd.DataFrame(
            {
                "sku_id": [f"SKU-{i:04d}" for i in range(1, self.n_skus + 1)],
                "category": category_choices,
                "price_tier": price_tier_list,
                "color_type": color_type_list,
                "tech_tag": tech_tag_list,
                "original_price": original_price_list,
            }
        )

        print(f"[MockDataGenerator] MDM 生成完成，shape={mdm_df.shape}")
        print("[MockDataGenerator] MDM 字段预览：", mdm_df.columns.tolist())
        print("[MockDataGenerator] tech_tag 分布：\n", mdm_df["tech_tag"].value_counts())
        return mdm_df

    def _build_category_weekly_signal(self) -> Dict[str, np.ndarray]:
        """
        构造品类层面的周度需求信号。

        关键点：
        - 跑步和休闲引入共同冲击，制造显式正相关；
        - 篮球/训练/户外有各自波动，避免所有品类完全同步。
        """
        t = np.arange(self.n_weeks, dtype=float)
        seasonality = 1.0 + 0.10 * np.sin(2 * np.pi * t / self.n_weeks * 1.7)
        trend = 1.0 + 0.015 * t

        # 通过二维高斯冲击注入“跑步”和“休闲”相关性
        cov = np.array([[1.0, 0.68], [0.68, 1.0]], dtype=float)
        shocks = self.rng.multivariate_normal(mean=[0.0, 0.0], cov=cov, size=self.n_weeks)
        run_shock = 1.0 + 0.08 * shocks[:, 0]
        casual_shock = 1.0 + 0.08 * shocks[:, 1]

        other_noise = self.rng.normal(0.0, 0.06, size=(self.n_weeks, 3))

        category_signal: Dict[str, np.ndarray] = {
            "跑步": seasonality * trend * run_shock,
            "休闲": seasonality * trend * casual_shock,
            "篮球": seasonality * (1.0 + 0.03 * t) * (1.0 + other_noise[:, 0]),
            "训练": seasonality * (1.0 + 0.01 * t) * (1.0 + other_noise[:, 1]),
            "户外": seasonality * (1.0 + 0.02 * t) * (1.0 + other_noise[:, 2]),
        }
        return category_signal

    def generate_erp(self, mdm_df: pd.DataFrame) -> pd.DataFrame:
        """
        基于主数据生成 20 周 ERP 流水（销量 + 折扣率）。

        Args:
            mdm_df: 主数据 DataFrame。

        Returns:
            ERP DataFrame，包含 week, sku_id, sales_qty, discount_rate。
        """
        category_signal = self._build_category_weekly_signal()

        # 品类基础需求强度
        base_demand = {
            "跑步": 35.0,
            "篮球": 24.0,
            "休闲": 33.0,
            "训练": 20.0,
            "户外": 18.0,
        }

        records: List[Dict[str, object]] = []
        for week in range(1, self.n_weeks + 1):
            week_promo_lift = 0.02 if week in {8, 12, 16, 20} else 0.0
            for row in mdm_df.itertuples(index=False):
                # 价格带基础折扣率：高价折扣低，低价折扣高（可销策略）
                tier_discount_center = {"高": 0.10, "中": 0.16, "低": 0.22}[row.price_tier]
                discount_noise = float(self.rng.normal(0.0, 0.02))
                discount_rate = np.clip(
                    tier_discount_center + week_promo_lift + discount_noise, 0.02, 0.45
                )

                # 价格对销量抑制：价格越高，销量倾向下降
                price_effect = np.exp(-(float(row.original_price) - 650.0) / 1500.0)

                # 科技标签对销量提升：碳板带来明显增益
                tech_effect = {
                    "碳板": 1.32,
                    "防泼水": 1.10,
                    "缓震泡棉": 1.16,
                    "透气网面": 1.08,
                    "基础款": 0.95,
                }[row.tech_tag]

                # 亮色对短期销量有轻微拉动（陈列吸引）
                color_effect = 1.04 if row.color_type == "亮色" else 1.00
                discount_effect = 1.0 + 1.35 * float(discount_rate)
                week_effect = float(category_signal[row.category][week - 1])
                random_effect = float(self.rng.lognormal(mean=0.0, sigma=0.18))

                expected_sales = (
                    base_demand[row.category]
                    * week_effect
                    * price_effect
                    * tech_effect
                    * color_effect
                    * discount_effect
                    * random_effect
                )
                sales_qty = int(max(0, np.round(expected_sales)))

                records.append(
                    {
                        "week": week,
                        "sku_id": row.sku_id,
                        "sales_qty": sales_qty,
                        "discount_rate": round(float(discount_rate), 4),
                    }
                )

        erp_df = pd.DataFrame(records)
        print(f"[MockDataGenerator] ERP 生成完成，shape={erp_df.shape}")
        print(
            "[MockDataGenerator] ERP 唯一周数与SKU数：",
            erp_df["week"].nunique(),
            erp_df["sku_id"].nunique(),
        )

        # 额外验证：跑步与休闲聚合销量相关系数（应当为正）
        merged = erp_df.merge(mdm_df[["sku_id", "category"]], on="sku_id", how="left")
        weekly_cat_sales = (
            merged.groupby(["week", "category"], as_index=False)["sales_qty"].sum()
            .pivot(index="week", columns="category", values="sales_qty")
            .fillna(0.0)
        )
        run_casual_corr = weekly_cat_sales["跑步"].corr(weekly_cat_sales["休闲"])
        print(
            f"[MockDataGenerator] 跑步 vs 休闲 周度销量相关系数 = {run_casual_corr:.4f}（预期为正）"
        )
        return erp_df

    def generate_all(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        一次性生成 MDM + ERP 数据。

        Returns:
            (mdm_df, erp_df)
        """
        mdm_df = self.generate_mdm()
        erp_df = self.generate_erp(mdm_df)
        return mdm_df, erp_df

