"""
Reward 函数实现

实现文献中的多种 reward 设计策略，每个函数接收 Trajectory 返回 RewardResult。
支持轨迹级和步骤级两种粒度的奖励信号。

包含的 reward 函数:
1. EMReward          - 精确匹配（Search-R1++）
2. F1Reward          - Token 级 F1 分数（Search-R1++）
3. F1PlusReward      - F1 + 动作级惩罚（Search-R1++）
4. DualGateReward    - 微观×宏观 双门控（PLAN-MCTS）
5. CurriculumReward  - 分阶段从密集到稀疏（Agent-STAR）
6. StepLevelReward   - 步骤级过程奖励（融合 Context-Folding 的 token 惩罚 + DECS 的冗余惩罚）

所有 reward 函数继承 BaseReward，通过 REWARD_REGISTRY 统一管理。
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from collections import Counter
from typing import Optional

from reward_framework.types import (
    RewardResult,
    Step,
    StepReward,
    StepType,
    Trajectory,
    TrajectoryGroup,
)


# ============================================================
# 工具函数
# ============================================================


def normalize_answer(text: str) -> str:
    """答案标准化：小写、去标点、去冠词、压缩空格"""
    text = text.lower()
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    text = re.sub(r"[^\w\s]", "", text)
    text = " ".join(text.split())
    return text


def compute_em(prediction: str, ground_truth: str) -> float:
    """
    精确匹配分数

    Args:
        prediction: 模型预测答案
        ground_truth: 标准答案（多个可接受答案用 | 分隔）

    Returns:
        1.0 匹配，0.0 不匹配
    """
    pred_norm = normalize_answer(prediction)
    for gt in ground_truth.split("|"):
        if normalize_answer(gt) == pred_norm:
            return 1.0
    return 0.0


def compute_f1(prediction: str, ground_truth: str) -> float:
    """
    Token 级 F1 分数

    Args:
        prediction: 模型预测答案
        ground_truth: 标准答案（取所有可接受答案中的最高 F1）

    Returns:
        F1 分数 [0, 1]
    """
    pred_tokens = normalize_answer(prediction).split()
    if not pred_tokens:
        return 0.0

    best_f1 = 0.0
    for gt in ground_truth.split("|"):
        gt_tokens = normalize_answer(gt).split()
        if not gt_tokens:
            continue
        common = Counter(pred_tokens) & Counter(gt_tokens)
        num_common = sum(common.values())
        if num_common == 0:
            continue
        precision = num_common / len(pred_tokens)
        recall = num_common / len(gt_tokens)
        f1 = 2 * precision * recall / (precision + recall)
        best_f1 = max(best_f1, f1)
    return best_f1


def _estimate_search_relevance(search_step: Step, trajectory: Trajectory) -> float:
    """
    估计一次搜索的相关性（简化版：基于搜索 query 和问题的词重叠）

    Args:
        search_step: 搜索步骤
        trajectory: 所属轨迹

    Returns:
        相关性分数 [0, 1]
    """
    query_tokens = set(normalize_answer(search_step.content).split())
    question_tokens = set(normalize_answer(trajectory.question).split())
    if not query_tokens or not question_tokens:
        return 0.0
    overlap = query_tokens & question_tokens
    return len(overlap) / max(len(query_tokens), 1)


# ============================================================
# Reward 基类
# ============================================================


class BaseReward(ABC):
    """Reward 函数基类"""

    name: str = "base"

    @abstractmethod
    def compute(self, trajectory: Trajectory) -> RewardResult:
        """
        计算单条轨迹的奖励

        Args:
            trajectory: 输入轨迹

        Returns:
            该轨迹的奖励结果
        """
        ...

    def compute_group(
        self, group: TrajectoryGroup
    ) -> list[RewardResult]:
        """
        计算一组轨迹的奖励（带组内归一化 advantage）

        Args:
            group: 同一问题的轨迹组

        Returns:
            每条轨迹的奖励结果列表，advantage 字段已填充
        """
        results = [self.compute(t) for t in group.trajectories]
        rewards = [r.trajectory_reward for r in results]
        mean_r = sum(rewards) / len(rewards) if rewards else 0.0
        std_r = (
            (sum((r - mean_r) ** 2 for r in rewards) / len(rewards)) ** 0.5
            if len(rewards) > 1
            else 1.0
        )
        std_r = max(std_r, 1e-8)
        for result, reward in zip(results, rewards):
            result.advantage = (reward - mean_r) / std_r
        return results


# ============================================================
# 1. EM Reward (Search-R1++)
# ============================================================


class EMReward(BaseReward):
    """
    精确匹配奖励：答案完全匹配得 1 分，否则 0 分。
    最基础的稀疏 outcome reward。
    """

    name = "EM"

    def compute(self, trajectory: Trajectory) -> RewardResult:
        if not trajectory.has_answer:
            score = 0.0
        else:
            score = compute_em(trajectory.final_answer, trajectory.ground_truth)  # type: ignore
        return RewardResult(
            traj_id=trajectory.traj_id,
            reward_name=self.name,
            trajectory_reward=score,
        )


# ============================================================
# 2. F1 Reward (Search-R1++)
# ============================================================


class F1Reward(BaseReward):
    """
    Token 级 F1 奖励：部分匹配也有非零奖励。
    比 EM 更密集，但可能诱发答案回避行为。
    """

    name = "F1"

    def compute(self, trajectory: Trajectory) -> RewardResult:
        if not trajectory.has_answer:
            score = 0.0
        else:
            score = compute_f1(trajectory.final_answer, trajectory.ground_truth)  # type: ignore
        return RewardResult(
            traj_id=trajectory.traj_id,
            reward_name=self.name,
            trajectory_reward=score,
        )


# ============================================================
# 3. F1+ Reward (Search-R1++)
# ============================================================


class F1PlusReward(BaseReward):
    """
    F1+ 奖励 = F1 - alpha * (no_search) - beta * (no_answer)

    在 F1 基础上增加动作级惩罚，阻止"答案回避"行为。
    alpha: 未执行搜索的惩罚（默认 0.1）
    beta: 未给出答案的惩罚（默认 0.1）
    """

    name = "F1+"

    def __init__(self, alpha: float = 0.1, beta: float = 0.1):
        """
        Args:
            alpha: 无搜索动作惩罚系数
            beta: 无答案惩罚系数
        """
        self.alpha = alpha
        self.beta = beta

    def compute(self, trajectory: Trajectory) -> RewardResult:
        if not trajectory.has_answer:
            f1_score = 0.0
        else:
            f1_score = compute_f1(trajectory.final_answer, trajectory.ground_truth)  # type: ignore

        no_search_penalty = self.alpha if trajectory.num_searches == 0 else 0.0
        no_answer_penalty = self.beta if not trajectory.has_answer else 0.0
        score = f1_score - no_search_penalty - no_answer_penalty

        return RewardResult(
            traj_id=trajectory.traj_id,
            reward_name=self.name,
            trajectory_reward=score,
            metadata={
                "f1": f1_score,
                "no_search_penalty": no_search_penalty,
                "no_answer_penalty": no_answer_penalty,
            },
        )


# ============================================================
# 4. Dual-Gate Reward (PLAN-MCTS)
# ============================================================


class DualGateReward(BaseReward):
    """
    双门控评估奖励（PLAN-MCTS 思路）

    micro_score: 各搜索步骤的执行成功率（硬门控，0/1 均值）
    macro_score: 当前状态离最终目标的距离（基于 F1 作为近似）
    最终奖励 = micro * macro

    微观门控确保"步骤真的执行成功了"，宏观门控确保"整体方向正确"。
    """

    name = "DualGate"

    def __init__(self, macro_samples: int = 1):
        """
        Args:
            macro_samples: 宏观评分的采样次数（用于降低方差，这里简化为 1）
        """
        self.macro_samples = macro_samples

    def _compute_micro(self, trajectory: Trajectory) -> float:
        """
        微观门控：每个搜索步骤是否"成功执行"

        简化实现：检查每次 search 后是否跟着一个非空的 observation
        """
        search_indices = [
            i for i, s in enumerate(trajectory.steps) if s.step_type == StepType.SEARCH
        ]
        if not search_indices:
            return 0.0

        success_count = 0
        for idx in search_indices:
            next_idx = idx + 1
            if next_idx < len(trajectory.steps):
                obs = trajectory.steps[next_idx]
                if (
                    obs.step_type == StepType.OBSERVATION
                    and len(obs.content.strip()) > 0
                ):
                    success_count += 1
        return success_count / len(search_indices)

    def _compute_macro(self, trajectory: Trajectory) -> float:
        """
        宏观门控：当前状态离最终目标的战略距离

        简化实现：用最终答案的 F1 作为近似
        """
        if not trajectory.has_answer:
            return 0.0
        return compute_f1(trajectory.final_answer, trajectory.ground_truth)  # type: ignore

    def compute(self, trajectory: Trajectory) -> RewardResult:
        micro = self._compute_micro(trajectory)
        macro = self._compute_macro(trajectory)
        score = micro * macro

        # 步骤级：给每个搜索步骤标注微观成功/失败
        step_rewards: list[StepReward] = []
        for i, step in enumerate(trajectory.steps):
            if step.step_type == StepType.SEARCH:
                next_idx = i + 1
                micro_ok = (
                    next_idx < len(trajectory.steps)
                    and trajectory.steps[next_idx].step_type == StepType.OBSERVATION
                    and len(trajectory.steps[next_idx].content.strip()) > 0
                )
                step_rewards.append(
                    StepReward(
                        step_idx=i,
                        reward=macro if micro_ok else 0.0,
                        label="micro_pass" if micro_ok else "micro_fail",
                    )
                )

        return RewardResult(
            traj_id=trajectory.traj_id,
            reward_name=self.name,
            trajectory_reward=score,
            step_rewards=step_rewards,
            metadata={"micro": micro, "macro": macro},
        )


# ============================================================
# 5. Curriculum Reward (Agent-STAR)
# ============================================================


class CurriculumReward(BaseReward):
    """
    课程学习奖励（Agent-STAR 思路）

    根据训练阶段（epoch）选择不同的奖励组合：
    - SUM 阶段 (epoch 1-2):   密集奖励 = micro + macro + success
    - MACRO 阶段 (epoch 3-4): 半稀疏 = macro + success
    - SUCCESS 阶段 (epoch 5):  纯稀疏 = success only
    """

    name = "Curriculum"

    def __init__(self, epoch: int = 1):
        """
        Args:
            epoch: 当前训练 epoch（1-5），决定使用哪种奖励组合
        """
        self.epoch = epoch
        self._dual_gate = DualGateReward()

    @property
    def stage(self) -> str:
        """当前课程阶段"""
        if self.epoch <= 2:
            return "SUM"
        elif self.epoch <= 4:
            return "MACRO"
        else:
            return "SUCCESS"

    def set_epoch(self, epoch: int) -> None:
        """
        设置当前 epoch

        Args:
            epoch: 训练 epoch 数
        """
        self.epoch = epoch

    def compute(self, trajectory: Trajectory) -> RewardResult:
        dg = self._dual_gate.compute(trajectory)
        micro = dg.metadata["micro"]
        macro = dg.metadata["macro"]
        success = 1.0 if trajectory.is_correct else 0.0

        stage = self.stage
        if stage == "SUM":
            score = 0.3 * micro + 0.3 * macro + 0.4 * success
        elif stage == "MACRO":
            score = 0.5 * macro + 0.5 * success
        else:
            score = success

        return RewardResult(
            traj_id=trajectory.traj_id,
            reward_name=f"{self.name}({stage})",
            trajectory_reward=score,
            step_rewards=dg.step_rewards,
            metadata={
                "micro": micro,
                "macro": macro,
                "success": success,
                "stage": stage,
                "epoch": self.epoch,
            },
        )


# ============================================================
# 6. Step-Level Process Reward (Context-Folding + DECS)
# ============================================================


class StepLevelReward(BaseReward):
    """
    步骤级过程奖励（融合 Context-Folding 和 DECS 的思路）

    在 outcome reward 基础上叠加两种 token 级惩罚：
    1. Token 冗余惩罚（Context-Folding）：思考步骤 token 过多时施加惩罚
    2. 搜索效率奖励：搜索 query 与问题的相关性

    最终奖励 = outcome + lambda1 * token_penalty + lambda2 * search_efficiency
    """

    name = "StepLevel"

    def __init__(
        self,
        lambda_token: float = 0.1,
        lambda_search: float = 0.1,
        think_token_threshold: int = 200,
    ):
        """
        Args:
            lambda_token: token 冗余惩罚权重
            lambda_search: 搜索效率奖励权重
            think_token_threshold: 思考步骤 token 数超过此阈值开始惩罚
        """
        self.lambda_token = lambda_token
        self.lambda_search = lambda_search
        self.think_token_threshold = think_token_threshold

    def compute(self, trajectory: Trajectory) -> RewardResult:
        outcome = compute_f1(trajectory.final_answer, trajectory.ground_truth) if trajectory.has_answer else 0.0  # type: ignore

        step_rewards: list[StepReward] = []
        total_token_penalty = 0.0
        total_search_reward = 0.0

        for step in trajectory.steps:
            if step.step_type == StepType.THINK:
                # token 冗余惩罚：超出阈值的部分按比例惩罚
                excess = max(0, step.token_count - self.think_token_threshold)
                penalty = -excess / max(self.think_token_threshold, 1)
                total_token_penalty += penalty
                step_rewards.append(
                    StepReward(
                        step_idx=step.step_idx,
                        reward=penalty,
                        label="redundant" if excess > 0 else "efficient",
                    )
                )
            elif step.step_type == StepType.SEARCH:
                relevance = _estimate_search_relevance(step, trajectory)
                total_search_reward += relevance
                step_rewards.append(
                    StepReward(
                        step_idx=step.step_idx,
                        reward=relevance,
                        label="relevant" if relevance > 0.3 else "irrelevant",
                    )
                )
            elif step.step_type == StepType.ANSWER:
                step_rewards.append(
                    StepReward(step_idx=step.step_idx, reward=outcome, label="answer")
                )

        score = (
            outcome
            + self.lambda_token * total_token_penalty
            + self.lambda_search * total_search_reward
        )

        return RewardResult(
            traj_id=trajectory.traj_id,
            reward_name=self.name,
            trajectory_reward=score,
            step_rewards=step_rewards,
            metadata={
                "outcome": outcome,
                "token_penalty": total_token_penalty,
                "search_reward": total_search_reward,
            },
        )


# ============================================================
# Registry
# ============================================================

REWARD_REGISTRY: dict[str, BaseReward] = {
    "EM": EMReward(),
    "F1": F1Reward(),
    "F1+": F1PlusReward(),
    "DualGate": DualGateReward(),
    "Curriculum": CurriculumReward(),
    "StepLevel": StepLevelReward(),
}


def get_all_rewards(trajectory: Trajectory) -> dict[str, RewardResult]:
    """
    用所有已注册的 reward 函数对一条轨迹打分

    Args:
        trajectory: 输入轨迹

    Returns:
        reward_name → RewardResult 的映射
    """
    return {name: reward.compute(trajectory) for name, reward in REWARD_REGISTRY.items()}


def get_all_group_rewards(group: TrajectoryGroup) -> dict[str, list[RewardResult]]:
    """
    用所有已注册的 reward 函数对一组轨迹打分（含组内 advantage）

    Args:
        group: 轨迹组

    Returns:
        reward_name → RewardResult 列表 的映射
    """
    return {
        name: reward.compute_group(group)
        for name, reward in REWARD_REGISTRY.items()
    }
