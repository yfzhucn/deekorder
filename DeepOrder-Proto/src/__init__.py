"""
DeepOrder Prototype 核心模块导出。

该包包含：
1. MockDataGenerator：模拟主数据与进销存时序数据；
2. BarraEngine：主数据多因子编码、降维与因子回归；
3. LedoitWolfEngine：时序协方差矩阵随机降噪；
4. BlackLittermanEngine：买手观点与先验权重融合。
"""

from .data_generator import MockDataGenerator
from .engine_barra import BarraEngine
from .engine_lw import LedoitWolfEngine
from .engine_bl import BlackLittermanEngine

__all__ = [
    "MockDataGenerator",
    "BarraEngine",
    "LedoitWolfEngine",
    "BlackLittermanEngine",
]

