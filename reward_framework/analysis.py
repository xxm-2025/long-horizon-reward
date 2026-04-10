"""
信号分析与可视化

对不同 reward 函数和 credit assignment 方案的输出进行定量分析和可视化对比。

分析维度：
1. 信号分布: 各 reward 函数对轨迹的打分分布（直方图 / 箱线图）
2. 信号稀疏度: 非零信号的比例、信息熵
3. Credit 区分度: 关键步骤 vs 冗余步骤的 reward 差异
4. 排序一致性: 不同 reward 对轨迹的排序与 ground truth 的 Kendall's tau
5. 步骤级热力图: 展示每个步骤的 reward 信号强度

所有可视化均输出到 output/ 目录。
"""

from __future__ import annotations

import math
import os
from collections import defaultdict
from typing import Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

from reward_framework.types import (
    RewardResult,
    StepReward,
    Trajectory,
    TrajectoryGroup,
)

# 输出目录
OUTPUT_DIR = "output/figures"


def ensure_output_dir() -> None:
    os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# 1. 信号分布分析
# ============================================================


def plot_reward_distributions(
    all_results: dict[str, list[RewardResult]],
    title: str = "Reward Signal Distribution Comparison",
    filename: str = "reward_distributions.png",
) -> str:
    """
    绘制各 reward 函数的打分分布对比图（箱线图 + 散点）

    Args:
        all_results: {reward_name: [RewardResult, ...]} 多种 reward 的结果
        title: 图标题
        filename: 输出文件名

    Returns:
        输出文件路径
    """
    ensure_output_dir()

    names = list(all_results.keys())
    data = [
        [r.trajectory_reward for r in results] for results in all_results.values()
    ]

    fig, ax = plt.subplots(figsize=(10, 5))
    bp = ax.boxplot(data, labels=names, patch_artist=True, showmeans=True)

    colors = plt.cm.Set2.colors  # type: ignore
    for i, patch in enumerate(bp["boxes"]):
        patch.set_facecolor(colors[i % len(colors)])
        patch.set_alpha(0.7)

    # 叠加散点
    for i, d in enumerate(data):
        x = [i + 1] * len(d)
        ax.scatter(x, d, alpha=0.3, s=15, color="gray", zorder=3)

    ax.set_title(title, fontsize=13)
    ax.set_ylabel("Reward Score")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    path = os.path.join(OUTPUT_DIR, filename)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


# ============================================================
# 2. 信号稀疏度分析
# ============================================================


def compute_sparsity_metrics(
    results: list[RewardResult],
) -> dict[str, float]:
    """
    计算一组 reward 结果的稀疏度指标

    Args:
        results: 某个 reward 函数的输出列表

    Returns:
        包含以下指标的字典:
        - nonzero_ratio: 非零信号的比例
        - entropy: 归一化后的信息熵（越高越密集）
        - mean: 均值
        - std: 标准差
        - unique_ratio: 唯一值比例（越高区分度越好）
    """
    rewards = [r.trajectory_reward for r in results]
    n = len(rewards)
    if n == 0:
        return {"nonzero_ratio": 0, "entropy": 0, "mean": 0, "std": 0, "unique_ratio": 0}

    nonzero = sum(1 for r in rewards if abs(r) > 1e-8)
    mean_r = sum(rewards) / n
    std_r = math.sqrt(sum((r - mean_r) ** 2 for r in rewards) / n) if n > 1 else 0
    unique_vals = len(set(round(r, 4) for r in rewards))

    # 信息熵（将 rewards 离散化为 20 个 bin）
    if std_r < 1e-8:
        entropy = 0.0
    else:
        min_r, max_r = min(rewards), max(rewards)
        bin_width = (max_r - min_r) / 20 if max_r > min_r else 1.0
        bins: dict[int, int] = defaultdict(int)
        for r in rewards:
            b = int((r - min_r) / bin_width) if bin_width > 0 else 0
            bins[b] += 1
        entropy = -sum(
            (c / n) * math.log2(c / n) for c in bins.values() if c > 0
        )
        max_entropy = math.log2(min(20, n))
        entropy = entropy / max_entropy if max_entropy > 0 else 0

    return {
        "nonzero_ratio": nonzero / n,
        "entropy": entropy,
        "mean": mean_r,
        "std": std_r,
        "unique_ratio": unique_vals / n,
    }


def plot_sparsity_comparison(
    all_results: dict[str, list[RewardResult]],
    filename: str = "sparsity_comparison.png",
) -> str:
    """
    绘制各 reward 函数的稀疏度指标对比（雷达图风格的柱状图）

    Args:
        all_results: {reward_name: [RewardResult, ...]}
        filename: 输出文件名

    Returns:
        输出文件路径
    """
    ensure_output_dir()

    metrics_all = {}
    for name, results in all_results.items():
        metrics_all[name] = compute_sparsity_metrics(results)

    metric_names = ["nonzero_ratio", "entropy", "std", "unique_ratio"]
    metric_labels = ["Non-zero Ratio", "Entropy (norm.)", "Std Dev", "Unique Ratio"]

    fig, axes = plt.subplots(1, len(metric_names), figsize=(14, 4), sharey=False)
    reward_names = list(metrics_all.keys())
    colors = plt.cm.Set2.colors  # type: ignore

    for ax, mn, ml in zip(axes, metric_names, metric_labels):
        vals = [metrics_all[rn][mn] for rn in reward_names]
        bars = ax.bar(
            range(len(reward_names)),
            vals,
            color=[colors[i % len(colors)] for i in range(len(reward_names))],
            alpha=0.8,
        )
        ax.set_title(ml, fontsize=10)
        ax.set_xticks(range(len(reward_names)))
        ax.set_xticklabels(reward_names, rotation=45, ha="right", fontsize=8)
        ax.grid(axis="y", alpha=0.3)

        for bar, val in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.01,
                f"{val:.2f}",
                ha="center",
                va="bottom",
                fontsize=7,
            )

    plt.suptitle("Reward Signal Sparsity Comparison", fontsize=13, y=1.02)
    plt.tight_layout()

    path = os.path.join(OUTPUT_DIR, filename)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


# ============================================================
# 3. Credit 区分度分析
# ============================================================


def compute_credit_discrimination(
    credit_results: dict[str, list[StepReward]],
) -> dict[str, float]:
    """
    计算 credit 分配的区分度：关键步骤和冗余步骤之间的 reward 差异

    Args:
        credit_results: {traj_id: [StepReward, ...]}

    Returns:
        包含以下指标:
        - critical_mean: "critical" 标签步骤的平均 reward
        - redundant_mean: "redundant" 标签步骤的平均 reward
        - discrimination: critical_mean - redundant_mean（越大越好）
        - label_coverage: 有标签的步骤比例
    """
    critical_rewards: list[float] = []
    redundant_rewards: list[float] = []
    total_steps = 0

    for step_rewards in credit_results.values():
        for sr in step_rewards:
            total_steps += 1
            if sr.label == "critical":
                critical_rewards.append(sr.reward)
            elif sr.label == "redundant":
                redundant_rewards.append(sr.reward)

    c_mean = sum(critical_rewards) / len(critical_rewards) if critical_rewards else 0
    r_mean = sum(redundant_rewards) / len(redundant_rewards) if redundant_rewards else 0
    labeled = len(critical_rewards) + len(redundant_rewards)

    return {
        "critical_mean": c_mean,
        "redundant_mean": r_mean,
        "discrimination": c_mean - r_mean,
        "critical_count": len(critical_rewards),
        "redundant_count": len(redundant_rewards),
        "label_coverage": labeled / max(total_steps, 1),
    }


def plot_credit_comparison(
    all_credit: dict[str, dict[str, list[StepReward]]],
    filename: str = "credit_comparison.png",
) -> str:
    """
    对比不同 credit assignment 方案的区分度

    Args:
        all_credit: {method_name: {traj_id: [StepReward, ...]}}
        filename: 输出文件名

    Returns:
        输出文件路径
    """
    ensure_output_dir()

    methods = list(all_credit.keys())
    discriminations = []
    critical_means = []
    redundant_means = []

    for method in methods:
        metrics = compute_credit_discrimination(all_credit[method])
        discriminations.append(metrics["discrimination"])
        critical_means.append(metrics["critical_mean"])
        redundant_means.append(metrics["redundant_mean"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # 区分度柱状图
    colors = plt.cm.Set2.colors  # type: ignore
    bars = ax1.bar(
        methods,
        discriminations,
        color=[colors[i % len(colors)] for i in range(len(methods))],
        alpha=0.8,
    )
    ax1.set_title("Credit Discrimination\n(Critical - Redundant)", fontsize=11)
    ax1.set_ylabel("Mean Reward Difference")
    ax1.grid(axis="y", alpha=0.3)
    for bar, val in zip(bars, discriminations):
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                 f"{val:.3f}", ha="center", fontsize=9)

    # Critical vs Redundant 对比
    x = range(len(methods))
    width = 0.35
    ax2.bar([i - width / 2 for i in x], critical_means, width, label="Critical Steps", color="seagreen", alpha=0.8)
    ax2.bar([i + width / 2 for i in x], redundant_means, width, label="Redundant Steps", color="indianred", alpha=0.8)
    ax2.set_xticks(list(x))
    ax2.set_xticklabels(methods, rotation=15)
    ax2.set_title("Step Reward by Label", fontsize=11)
    ax2.set_ylabel("Mean Reward")
    ax2.legend()
    ax2.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, filename)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


# ============================================================
# 4. 排序一致性 (Kendall's Tau)
# ============================================================


def _kendall_tau(ranking_a: list[float], ranking_b: list[float]) -> float:
    """
    计算 Kendall's tau 排序相关系数

    Args:
        ranking_a: 排序A的分数
        ranking_b: 排序B的分数

    Returns:
        tau 值 [-1, 1]
    """
    n = len(ranking_a)
    if n < 2:
        return 0.0
    concordant = 0
    discordant = 0
    for i in range(n):
        for j in range(i + 1, n):
            a_diff = ranking_a[i] - ranking_a[j]
            b_diff = ranking_b[i] - ranking_b[j]
            if a_diff * b_diff > 0:
                concordant += 1
            elif a_diff * b_diff < 0:
                discordant += 1
    total = concordant + discordant
    return (concordant - discordant) / total if total > 0 else 0.0


def compute_ranking_consistency(
    all_results: dict[str, list[RewardResult]],
    ground_truth_ranking: Optional[list[float]] = None,
) -> dict[str, dict[str, float]]:
    """
    计算各 reward 函数之间以及与 ground truth 的排序一致性

    Args:
        all_results: {reward_name: [RewardResult, ...]}（需要对应相同的轨迹集合）
        ground_truth_ranking: 人工标注的轨迹质量排序分数（可选）

    Returns:
        {reward_a: {reward_b: tau}} 两两之间的 Kendall's tau
    """
    names = list(all_results.keys())
    rankings: dict[str, list[float]] = {
        name: [r.trajectory_reward for r in results]
        for name, results in all_results.items()
    }

    if ground_truth_ranking is not None:
        rankings["GroundTruth"] = ground_truth_ranking
        names.append("GroundTruth")

    result: dict[str, dict[str, float]] = {}
    for a in names:
        result[a] = {}
        for b in names:
            result[a][b] = _kendall_tau(rankings[a], rankings[b])
    return result


def plot_ranking_heatmap(
    tau_matrix: dict[str, dict[str, float]],
    filename: str = "ranking_consistency.png",
) -> str:
    """
    绘制排序一致性热力图

    Args:
        tau_matrix: compute_ranking_consistency 的输出
        filename: 输出文件名

    Returns:
        输出文件路径
    """
    ensure_output_dir()

    names = list(tau_matrix.keys())
    n = len(names)
    matrix = [[tau_matrix[a][b] for b in names] for a in names]

    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(matrix, cmap="RdYlGn", vmin=-1, vmax=1, aspect="auto")

    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(names, rotation=45, ha="right", fontsize=9)
    ax.set_yticklabels(names, fontsize=9)

    for i in range(n):
        for j in range(n):
            ax.text(j, i, f"{matrix[i][j]:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if abs(matrix[i][j]) > 0.5 else "black")

    plt.colorbar(im, ax=ax, label="Kendall's Tau")
    ax.set_title("Reward Ranking Consistency (Kendall's Tau)", fontsize=12)
    plt.tight_layout()

    path = os.path.join(OUTPUT_DIR, filename)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


# ============================================================
# 5. 步骤级热力图
# ============================================================


def plot_step_reward_heatmap(
    trajectories: list[Trajectory],
    credit_results: dict[str, dict[str, list[StepReward]]],
    max_trajs: int = 8,
    filename: str = "step_reward_heatmap.png",
) -> str:
    """
    绘制步骤级 reward 热力图，横轴为步骤，纵轴为不同 credit 方案

    选取前 max_trajs 条轨迹进行展示。

    Args:
        trajectories: 轨迹列表
        credit_results: {method_name: {traj_id: [StepReward, ...]}}
        max_trajs: 最多展示的轨迹数
        filename: 输出文件名

    Returns:
        输出文件路径
    """
    ensure_output_dir()

    trajs = trajectories[:max_trajs]
    methods = list(credit_results.keys())
    n_methods = len(methods)

    fig, axes = plt.subplots(
        len(trajs), 1,
        figsize=(14, 2.5 * len(trajs)),
        squeeze=False,
    )

    for ti, traj in enumerate(trajs):
        ax = axes[ti][0]
        max_steps = len(traj.steps)

        # 构建 n_methods x max_steps 的矩阵
        matrix = []
        for method in methods:
            step_rewards = credit_results[method].get(traj.traj_id, [])
            row = [0.0] * max_steps
            for sr in step_rewards:
                if sr.step_idx < max_steps:
                    row[sr.step_idx] = sr.reward
            matrix.append(row)

        im = ax.imshow(matrix, aspect="auto", cmap="RdYlGn", vmin=-2, vmax=2)

        ax.set_yticks(range(n_methods))
        ax.set_yticklabels(methods, fontsize=8)
        ax.set_xticks(range(max_steps))

        # 步骤类型标注
        step_labels = [f"{s.step_type.value[0].upper()}{s.step_idx}" for s in traj.steps]
        ax.set_xticklabels(step_labels, fontsize=7, rotation=45)

        status = "correct" if traj.is_correct else "wrong"
        ax.set_title(
            f"Traj {traj.traj_id} ({status}) | Q: {traj.question[:60]}...",
            fontsize=9,
            loc="left",
        )

        # 数值标注
        for i in range(n_methods):
            for j in range(max_steps):
                val = matrix[i][j]
                if abs(val) > 0.01:
                    ax.text(j, i, f"{val:.1f}", ha="center", va="center", fontsize=6,
                            color="white" if abs(val) > 1 else "black")

    plt.colorbar(im, ax=axes.ravel().tolist(), label="Step Reward", shrink=0.6)
    plt.suptitle("Step-Level Credit Assignment Comparison", fontsize=13, y=1.01)
    plt.tight_layout()

    path = os.path.join(OUTPUT_DIR, filename)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


# ============================================================
# 6. 课程学习可视化
# ============================================================


def plot_curriculum_stages(
    group: TrajectoryGroup,
    filename: str = "curriculum_stages.png",
) -> str:
    """
    展示 Agent-STAR 课程学习三个阶段的 reward 分布变化

    Args:
        group: 轨迹组
        filename: 输出文件名

    Returns:
        输出文件路径
    """
    ensure_output_dir()
    from reward_framework.rewards import CurriculumReward

    stages = [("SUM (Epoch 1-2)", 1), ("MACRO (Epoch 3-4)", 3), ("SUCCESS (Epoch 5)", 5)]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), sharey=True)

    for ax, (stage_name, epoch) in zip(axes, stages):
        cr = CurriculumReward(epoch=epoch)
        results = cr.compute_group(group)
        rewards = [r.trajectory_reward for r in results]
        advantages = [r.advantage for r in results]

        colors = ["seagreen" if t.is_correct else "indianred" for t in group.trajectories]
        ax.bar(range(len(rewards)), rewards, color=colors, alpha=0.7)
        ax.set_title(stage_name, fontsize=11)
        ax.set_xlabel("Trajectory Index")
        ax.set_xticks(range(len(rewards)))
        ax.grid(axis="y", alpha=0.3)

    axes[0].set_ylabel("Reward Score")

    # 图例
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor="seagreen", alpha=0.7, label="Correct"),
        Patch(facecolor="indianred", alpha=0.7, label="Wrong"),
    ]
    axes[-1].legend(handles=legend_elements, loc="upper right")

    plt.suptitle("Curriculum Learning: Dense → Sparse Reward Transition", fontsize=13)
    plt.tight_layout()

    path = os.path.join(OUTPUT_DIR, filename)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


# ============================================================
# 综合报告
# ============================================================


def generate_analysis_report(
    all_results: dict[str, list[RewardResult]],
) -> str:
    """
    生成纯文本分析报告摘要

    Args:
        all_results: 所有 reward 函数的结果

    Returns:
        Markdown 格式的分析报告文本
    """
    lines: list[str] = []
    lines.append("# Reward Signal Analysis Report\n")

    for name, results in all_results.items():
        metrics = compute_sparsity_metrics(results)
        lines.append(f"## {name}")
        lines.append(f"- Trajectories: {len(results)}")
        lines.append(f"- Mean Reward: {metrics['mean']:.4f}")
        lines.append(f"- Std Dev: {metrics['std']:.4f}")
        lines.append(f"- Non-zero Ratio: {metrics['nonzero_ratio']:.2%}")
        lines.append(f"- Entropy (normalized): {metrics['entropy']:.4f}")
        lines.append(f"- Unique Value Ratio: {metrics['unique_ratio']:.2%}")
        lines.append("")

    return "\n".join(lines)
