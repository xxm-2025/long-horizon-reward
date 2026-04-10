"""
Credit Assignment 实现

在轨迹级 outcome reward 的基础上，将奖励信号分配到各个步骤，解决"哪一步才是关键"的问题。

包含三种 credit 分配方案：
1. GRPOAdvantage        - 标准 GRPO 组内归一化（轨迹级，所有步骤共享同一 advantage）
2. TreeGRPOAdvantage    - 树结构双层优势估计（Tree-GRPO: intra-tree + inter-tree）
3. HCAPOCredit          - 后见之明信用分配（HCAPO: 用结果信息反推每步重要性）

Tree-GRPO 需要树结构的轨迹数据（共享前缀的分支），
HCAPO 通过自归一化重要性比率实现，不依赖树结构。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

from reward_framework.types import (
    RewardResult,
    StepReward,
    Trajectory,
    TrajectoryGroup,
)


# ============================================================
# 1. 标准 GRPO Advantage
# ============================================================


def compute_grpo_advantage(
    rewards: list[float],
) -> list[float]:
    """
    标准 GRPO 组内归一化 advantage

    A_i = (R_i - mean(R)) / std(R)

    所有步骤共享同一个 advantage 值（轨迹级信号）。

    Args:
        rewards: 组内各轨迹的 reward 列表

    Returns:
        对应的 advantage 列表
    """
    n = len(rewards)
    if n <= 1:
        return [0.0] * n
    mean_r = sum(rewards) / n
    var_r = sum((r - mean_r) ** 2 for r in rewards) / n
    std_r = max(math.sqrt(var_r), 1e-8)
    return [(r - mean_r) / std_r for r in rewards]


# ============================================================
# 2. Tree-GRPO 双层优势估计
# ============================================================


@dataclass
class TreeNode:
    """
    树结构中的节点，对应一个 agent step

    Args:
        step_idx: 在原始轨迹中的步骤索引
        traj_ids: 经过该节点的所有轨迹 ID
        children: 子节点列表（分支点的不同选择）
        parent: 父节点
    """

    step_idx: int
    traj_ids: list[str] = field(default_factory=list)
    children: list[TreeNode] = field(default_factory=list)
    parent: Optional[TreeNode] = None


def build_prefix_tree(
    group: TrajectoryGroup, reward_map: dict[str, float]
) -> TreeNode:
    """
    从一组轨迹构建前缀树

    共享相同前缀步骤的轨迹会合并到同一条路径上，
    在第一个分歧步骤处分叉形成子树。

    Args:
        group: 轨迹组
        reward_map: traj_id → trajectory_reward 的映射

    Returns:
        树的根节点
    """
    root = TreeNode(step_idx=-1, traj_ids=[t.traj_id for t in group.trajectories])

    def _get_step_key(traj: Trajectory, idx: int) -> Optional[str]:
        if idx >= len(traj.steps):
            return None
        s = traj.steps[idx]
        return f"{s.step_type.value}::{s.content[:100]}"

    def _build(node: TreeNode, trajs: list[Trajectory], depth: int) -> None:
        # 按当前深度的步骤内容分组
        buckets: dict[str, list[Trajectory]] = {}
        for t in trajs:
            key = _get_step_key(t, depth)
            if key is None:
                continue
            buckets.setdefault(key, []).append(t)

        for _key, bucket_trajs in buckets.items():
            child = TreeNode(
                step_idx=depth,
                traj_ids=[t.traj_id for t in bucket_trajs],
                parent=node,
            )
            node.children.append(child)
            if len(bucket_trajs) > 1:
                _build(child, bucket_trajs, depth + 1)

    _build(root, list(group.trajectories), 0)
    return root


def compute_tree_grpo_advantage(
    group: TrajectoryGroup,
    reward_map: dict[str, float],
    intra_weight: float = 1.0,
    inter_weight: float = 1.0,
) -> dict[str, list[StepReward]]:
    """
    Tree-GRPO 双层优势估计

    Intra-tree: 同一分支点的兄弟轨迹间比较 → 步骤级偏好信号
    Inter-tree: 全局所有轨迹间比较 → 轨迹级基线

    最终 advantage = intra-tree + inter-tree

    Args:
        group: 轨迹组
        reward_map: traj_id → reward 的映射
        intra_weight: intra-tree advantage 的权重
        inter_weight: inter-tree advantage 的权重

    Returns:
        traj_id → 步骤级 StepReward 列表 的映射
    """
    # Inter-tree: 全局归一化
    all_rewards = list(reward_map.values())
    inter_advantages = compute_grpo_advantage(all_rewards)
    traj_ids = list(reward_map.keys())
    inter_map = dict(zip(traj_ids, inter_advantages))

    # Intra-tree: 构建前缀树，在每个分支点做局部归一化
    root = build_prefix_tree(group, reward_map)
    intra_map: dict[str, dict[int, float]] = {tid: {} for tid in traj_ids}

    def _traverse(node: TreeNode) -> None:
        if len(node.children) <= 1:
            for child in node.children:
                _traverse(child)
            return

        # 分支点：计算各分支的平均 reward，做局部归一化
        branch_rewards: list[float] = []
        branch_tids: list[list[str]] = []
        for child in node.children:
            child_rewards = [reward_map[tid] for tid in child.traj_ids]
            branch_rewards.append(
                sum(child_rewards) / len(child_rewards) if child_rewards else 0.0
            )
            branch_tids.append(child.traj_ids)

        local_advantages = compute_grpo_advantage(branch_rewards)
        step_idx = node.children[0].step_idx

        for adv, tids in zip(local_advantages, branch_tids):
            for tid in tids:
                intra_map[tid][step_idx] = adv

        for child in node.children:
            _traverse(child)

    _traverse(root)

    # 合并 intra + inter
    result: dict[str, list[StepReward]] = {}
    traj_lookup = {t.traj_id: t for t in group.trajectories}

    for tid in traj_ids:
        traj = traj_lookup[tid]
        inter_adv = inter_map[tid]
        step_rewards: list[StepReward] = []
        for step in traj.steps:
            intra_adv = intra_map[tid].get(step.step_idx, 0.0)
            combined = inter_weight * inter_adv + intra_weight * intra_adv
            label = "critical" if combined > 0.5 else ("redundant" if combined < -0.5 else "neutral")
            step_rewards.append(
                StepReward(step_idx=step.step_idx, reward=combined, label=label)
            )
        result[tid] = step_rewards

    return result


# ============================================================
# 3. HCAPO 后见之明信用分配
# ============================================================


def compute_hcapo_credit(
    trajectory: Trajectory,
    trajectory_reward: float,
    gamma: float = 0.95,
    c_min: float = 0.8,
    c_max: float = 1.2,
    omega: float = 1.0,
    grpo_advantage: float = 0.0,
) -> list[StepReward]:
    """
    HCAPO 后见之明信用分配

    核心思路：已知最终结果后，反推每个步骤的重要性。
    使用"后见之明概率提升"来估计每步的关键程度。

    简化实现（不依赖 LLM inference）：
    用启发式规则近似"后见之明概率"：
    - 搜索步骤：query 与最终答案的相关性越高 → 后见概率越高
    - 思考步骤：内容中包含答案关键词 → 后见概率高
    - 与基线（所有步骤均值）比较得到重要性比率 rho

    Args:
        trajectory: 输入轨迹
        trajectory_reward: 该轨迹的 outcome reward
        gamma: 折扣因子
        c_min: 重要性比率下界
        c_max: 重要性比率上界
        omega: 微观 advantage 的权重
        grpo_advantage: 该轨迹的 GRPO 宏观 advantage

    Returns:
        步骤级 StepReward 列表
    """
    if not trajectory.steps:
        return []

    T = len(trajectory.steps)
    gt_tokens = set(trajectory.ground_truth.lower().split())

    # 估计每步的"后见之明概率" π_hind(a_t)
    hindsight_scores: list[float] = []
    for step in trajectory.steps:
        content_tokens = set(step.content.lower().split())
        if step.step_type == StepType.SEARCH:
            # 搜索 query 包含答案关键词 → 关键搜索
            overlap = len(content_tokens & gt_tokens)
            score = min(1.0, overlap / max(len(gt_tokens), 1) + 0.3)
        elif step.step_type == StepType.THINK:
            overlap = len(content_tokens & gt_tokens)
            score = min(1.0, overlap / max(len(gt_tokens), 1) + 0.2)
        elif step.step_type == StepType.ANSWER:
            score = 0.8 if trajectory.is_correct else 0.2
        else:  # OBSERVATION
            score = 0.5
        hindsight_scores.append(max(score, 0.01))

    # 自归一化重要性比率: rho_t = pi_hind(a_t) / mean(pi_hind)
    mean_hind = sum(hindsight_scores) / len(hindsight_scores)
    rhos = [
        max(c_min, min(c_max, h / max(mean_hind, 1e-8))) for h in hindsight_scores
    ]

    # 折扣回报 G_{i,t} = gamma^(T-t) * R
    # 后见 Q 值: Q^H_{i,t} = rho_t * G_{i,t}
    q_values = [rhos[t] * (gamma ** (T - t)) * trajectory_reward for t in range(T)]

    # 微观 advantage: 归一化 Q^H
    mean_q = sum(q_values) / len(q_values) if q_values else 0.0
    var_q = sum((q - mean_q) ** 2 for q in q_values) / len(q_values) if q_values else 1.0
    std_q = max(math.sqrt(var_q), 1e-8)
    micro_advantages = [(q - mean_q) / std_q for q in q_values]

    # 最终 advantage = GRPO(宏观) + omega * Micro(微观)
    step_rewards: list[StepReward] = []
    for t in range(T):
        combined = grpo_advantage + omega * micro_advantages[t]
        # 成功轨迹的 do-no-harm 保护：不惩罚
        if trajectory.is_correct and combined < 0:
            combined = 0.0
        label = "critical" if micro_advantages[t] > 0.5 else (
            "redundant" if micro_advantages[t] < -0.5 else "neutral"
        )
        step_rewards.append(
            StepReward(step_idx=t, reward=combined, label=label)
        )

    return step_rewards


# ============================================================
# 便捷接口
# ============================================================

# 导入时避免循环依赖
from reward_framework.types import StepType  # noqa: E402


def analyze_credit_assignment(
    group: TrajectoryGroup,
    reward_map: dict[str, float],
) -> dict[str, dict[str, list[StepReward]]]:
    """
    对一组轨迹同时运行三种 credit 分配方案，便于横向对比

    Args:
        group: 轨迹组
        reward_map: traj_id → reward

    Returns:
        {method_name: {traj_id: [StepReward, ...]}} 三层嵌套字典
    """
    results: dict[str, dict[str, list[StepReward]]] = {}

    # 1. GRPO（uniform credit）
    advantages = compute_grpo_advantage(list(reward_map.values()))
    traj_ids = list(reward_map.keys())
    grpo_map = dict(zip(traj_ids, advantages))

    uniform_credit: dict[str, list[StepReward]] = {}
    for traj in group.trajectories:
        adv = grpo_map[traj.traj_id]
        uniform_credit[traj.traj_id] = [
            StepReward(step_idx=s.step_idx, reward=adv, label="uniform")
            for s in traj.steps
        ]
    results["GRPO(uniform)"] = uniform_credit

    # 2. Tree-GRPO
    results["Tree-GRPO"] = compute_tree_grpo_advantage(group, reward_map)

    # 3. HCAPO
    hcapo_credit: dict[str, list[StepReward]] = {}
    for traj in group.trajectories:
        adv = grpo_map[traj.traj_id]
        hcapo_credit[traj.traj_id] = compute_hcapo_credit(
            traj,
            trajectory_reward=reward_map[traj.traj_id],
            grpo_advantage=adv,
        )
    results["HCAPO"] = hcapo_credit

    return results
