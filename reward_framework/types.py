"""
核心数据类型定义

定义多步搜索问答任务中 agent 交互轨迹的数据结构，以及 reward 函数输出的统一格式。
一条典型轨迹: Question → Think → Search(q1) → Observation → Think → Search(q2) → Observation → Answer

数据结构层次:
  Step → Trajectory → TrajectoryGroup（同一问题的一组采样）
  RewardResult / StepReward 用于承载 reward 函数的输出
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional


class StepType(Enum):
    """步骤类型枚举"""

    THINK = "think"
    SEARCH = "search"
    ANSWER = "answer"
    OBSERVATION = "observation"


@dataclass
class Step:
    """
    轨迹中的单个步骤

    Args:
        step_idx: 步骤在轨迹中的索引（从 0 开始）
        step_type: 步骤类型
        content: 步骤文本内容（思考内容 / 搜索 query / 搜索结果 / 最终答案）
        token_count: 该步骤的 token 数量
        metadata: 额外元信息，如搜索 query 的原始文本、tool call 参数等
    """

    step_idx: int
    step_type: StepType
    content: str
    token_count: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class Trajectory:
    """
    一条完整的 agent 交互轨迹

    Args:
        traj_id: 轨迹唯一标识
        question: 原始问题
        steps: 轨迹中所有步骤的有序列表
        ground_truth: 标准答案（字符串，可包含多个可接受答案用 | 分隔）
        final_answer: agent 给出的最终答案，None 表示未给出
        is_correct: 最终答案是否正确（外部预计算或由 reward 函数填充）
        total_tokens: 轨迹总 token 数
        group_id: 所属 TrajectoryGroup 的标识（同一问题的不同采样共享）
        metadata: 额外元信息
    """

    traj_id: str
    question: str
    steps: list[Step]
    ground_truth: str
    final_answer: Optional[str] = None
    is_correct: Optional[bool] = None
    total_tokens: int = 0
    group_id: Optional[str] = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def num_searches(self) -> int:
        """搜索动作次数"""
        return sum(1 for s in self.steps if s.step_type == StepType.SEARCH)

    @property
    def num_thinks(self) -> int:
        """思考步骤次数"""
        return sum(1 for s in self.steps if s.step_type == StepType.THINK)

    @property
    def has_answer(self) -> bool:
        """是否给出了答案"""
        return self.final_answer is not None

    @property
    def think_tokens(self) -> int:
        """思考步骤的总 token 数"""
        return sum(s.token_count for s in self.steps if s.step_type == StepType.THINK)

    @property
    def observation_tokens(self) -> int:
        """观测（搜索结果）的总 token 数"""
        return sum(
            s.token_count for s in self.steps if s.step_type == StepType.OBSERVATION
        )

    @property
    def action_steps(self) -> list[Step]:
        """所有动作步骤（search + answer），不含 think 和 observation"""
        return [
            s
            for s in self.steps
            if s.step_type in (StepType.SEARCH, StepType.ANSWER)
        ]


@dataclass
class TrajectoryGroup:
    """
    同一问题的一组轨迹（用于 GRPO 等需要组内比较的算法）

    Args:
        group_id: 组标识（通常等于问题的 hash 或序号）
        question: 原始问题
        ground_truth: 标准答案
        trajectories: 该问题的所有采样轨迹
    """

    group_id: str
    question: str
    ground_truth: str
    trajectories: list[Trajectory]

    @property
    def group_size(self) -> int:
        return len(self.trajectories)

    @property
    def success_rate(self) -> float:
        """组内成功率"""
        correct = sum(1 for t in self.trajectories if t.is_correct)
        return correct / len(self.trajectories) if self.trajectories else 0.0


@dataclass
class StepReward:
    """
    单个步骤的奖励信号

    Args:
        step_idx: 步骤索引
        reward: 奖励值
        label: 标签，如 "critical" / "redundant" / "neutral"
    """

    step_idx: int
    reward: float
    label: Optional[str] = None


@dataclass
class RewardResult:
    """
    一条轨迹经过某个 reward 函数后的完整结果

    Args:
        traj_id: 对应轨迹的 ID
        reward_name: reward 函数名称
        trajectory_reward: 轨迹级别的总奖励（标量）
        step_rewards: 每一步的奖励（步骤级信号，某些 reward 函数不提供则为空）
        advantage: 经过组内归一化后的优势值（由 credit assignment 模块填充）
        metadata: 额外信息，如各子项得分明细
    """

    traj_id: str
    reward_name: str
    trajectory_reward: float
    step_rewards: list[StepReward] = field(default_factory=list)
    advantage: Optional[float] = None
    metadata: dict[str, Any] = field(default_factory=dict)
