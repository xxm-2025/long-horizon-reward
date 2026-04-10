"""
Long-Horizon Agent RL Reward 设计实验框架

面向多步搜索问答任务，实现并对比多种 reward 设计策略的信号质量。
涵盖 Search-R1++、PLAN-MCTS、Tree-GRPO、Agent-STAR、HCAPO、Context-Folding、DECS 等论文的核心方法。

模块结构：
- types: 核心数据结构（Trajectory, Step, RewardResult 等）
- rewards: Reward 函数实现（EM/F1/F1+/双门控/课程学习/步骤级过程奖励）
- credit: Credit Assignment（GRPO/Tree-GRPO/HCAPO 优势估计）
- analysis: 信号分析与可视化
- data_loader: 数据加载与 mock 数据生成
"""

from reward_framework.types import (
    StepType,
    Step,
    Trajectory,
    TrajectoryGroup,
    StepReward,
    RewardResult,
)

__all__ = [
    "StepType",
    "Step",
    "Trajectory",
    "TrajectoryGroup",
    "StepReward",
    "RewardResult",
]
