"""
主入口脚本 —— 运行完整的 reward 信号分析流水线

用法：
  # 使用 mock 数据（框架验证 / demo）
  python -m reward_framework.run_analysis

  # 使用真实数据
  python -m reward_framework.run_analysis --data path/to/trajectories.json

输出：
  output/figures/   - 所有可视化图表
  output/report.md  - 分析报告摘要
"""

from __future__ import annotations

import argparse
import os
import sys

from reward_framework.data_loader import generate_mock_data, load_trajectories_from_json
from reward_framework.types import TrajectoryGroup
from reward_framework.rewards import (
    REWARD_REGISTRY,
    get_all_rewards,
    get_all_group_rewards,
    RewardResult,
)
from reward_framework.credit import analyze_credit_assignment
from reward_framework.analysis import (
    plot_reward_distributions,
    plot_sparsity_comparison,
    plot_credit_comparison,
    compute_ranking_consistency,
    plot_ranking_heatmap,
    plot_step_reward_heatmap,
    plot_curriculum_stages,
    generate_analysis_report,
)


def run_pipeline(groups: list[TrajectoryGroup]) -> None:
    """
    运行完整分析流水线

    Args:
        groups: 轨迹组列表
    """
    os.makedirs("output/figures", exist_ok=True)

    print(f"[INFO] 共 {len(groups)} 组数据，"
          f"共 {sum(g.group_size for g in groups)} 条轨迹")
    print()

    # ========== 1. 各 reward 函数打分 ==========
    print("=" * 60)
    print("[Step 1] 计算各 reward 函数的轨迹级分数...")
    print("=" * 60)

    all_traj_results: dict[str, list[RewardResult]] = {
        name: [] for name in REWARD_REGISTRY
    }

    for group in groups:
        group_results = get_all_group_rewards(group)
        for name, results in group_results.items():
            all_traj_results[name].extend(results)

    for name, results in all_traj_results.items():
        rewards = [r.trajectory_reward for r in results]
        mean_r = sum(rewards) / len(rewards) if rewards else 0
        print(f"  {name:15s} | mean={mean_r:.4f} | "
              f"nonzero={sum(1 for r in rewards if abs(r) > 1e-8)}/{len(rewards)}")

    # ========== 2. 信号分布可视化 ==========
    print()
    print("=" * 60)
    print("[Step 2] 绘制 reward 信号分布对比...")
    print("=" * 60)
    path = plot_reward_distributions(all_traj_results)
    print(f"  -> {path}")

    # ========== 3. 稀疏度分析 ==========
    print()
    print("=" * 60)
    print("[Step 3] 计算信号稀疏度指标...")
    print("=" * 60)
    path = plot_sparsity_comparison(all_traj_results)
    print(f"  -> {path}")

    # ========== 4. Credit Assignment 对比 ==========
    print()
    print("=" * 60)
    print("[Step 4] 运行三种 Credit Assignment 方案...")
    print("=" * 60)

    all_credit_results: dict[str, dict[str, list]] = {}
    first_group = groups[0]

    # 用 F1+ reward 作为 outcome signal 做 credit 分析
    f1plus = REWARD_REGISTRY["F1+"]
    group_f1plus = f1plus.compute_group(first_group)
    reward_map = {r.traj_id: r.trajectory_reward for r in group_f1plus}

    credit_results = analyze_credit_assignment(first_group, reward_map)
    for method, traj_credits in credit_results.items():
        print(f"  {method}:")
        from reward_framework.analysis import compute_credit_discrimination
        disc = compute_credit_discrimination(traj_credits)
        print(f"    discrimination = {disc['discrimination']:.4f} "
              f"(critical={disc['critical_count']}, redundant={disc['redundant_count']})")

    path = plot_credit_comparison(credit_results)
    print(f"  -> {path}")

    # ========== 5. 步骤级热力图 ==========
    print()
    print("=" * 60)
    print("[Step 5] 绘制步骤级 reward 热力图...")
    print("=" * 60)
    path = plot_step_reward_heatmap(
        first_group.trajectories, credit_results, max_trajs=min(6, first_group.group_size)
    )
    print(f"  -> {path}")

    # ========== 6. 排序一致性 ==========
    print()
    print("=" * 60)
    print("[Step 6] 计算排序一致性 (Kendall's Tau)...")
    print("=" * 60)

    # 用第一组的结果做排序一致性分析
    first_group_results: dict[str, list[RewardResult]] = {}
    for name in REWARD_REGISTRY:
        reward_fn = REWARD_REGISTRY[name]
        first_group_results[name] = reward_fn.compute_group(first_group)

    # 构造 ground truth ranking: correct=1, wrong=0
    gt_ranking = [1.0 if t.is_correct else 0.0 for t in first_group.trajectories]

    tau_matrix = compute_ranking_consistency(first_group_results, gt_ranking)
    for name in REWARD_REGISTRY:
        tau = tau_matrix[name].get("GroundTruth", 0)
        print(f"  {name:15s} vs GroundTruth: tau = {tau:.4f}")

    path = plot_ranking_heatmap(tau_matrix)
    print(f"  -> {path}")

    # ========== 7. 课程学习可视化 ==========
    print()
    print("=" * 60)
    print("[Step 7] 绘制课程学习阶段对比...")
    print("=" * 60)
    path = plot_curriculum_stages(first_group)
    print(f"  -> {path}")

    # ========== 8. 生成报告 ==========
    print()
    print("=" * 60)
    print("[Step 8] 生成分析报告...")
    print("=" * 60)
    report = generate_analysis_report(all_traj_results)
    report_path = "output/report.md"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report)
    print(f"  -> {report_path}")

    print()
    print("=" * 60)
    print("[DONE] 所有分析完成！输出目录: output/")
    print("=" * 60)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Long-Horizon Agent RL Reward 信号分析"
    )
    parser.add_argument(
        "--data",
        type=str,
        default=None,
        help="轨迹数据 JSON 文件路径（不指定则使用 mock 数据）",
    )
    parser.add_argument(
        "--num-questions",
        type=int,
        default=5,
        help="Mock 数据的问题数量（仅在不指定 --data 时有效）",
    )
    parser.add_argument(
        "--group-size",
        type=int,
        default=8,
        help="每个问题的采样轨迹数（仅在不指定 --data 时有效）",
    )
    args = parser.parse_args()

    if args.data:
        print(f"[INFO] 从文件加载数据: {args.data}")
        groups = load_trajectories_from_json(args.data)
    else:
        print(f"[INFO] 使用 mock 数据 (questions={args.num_questions}, "
              f"group_size={args.group_size})")
        groups = generate_mock_data(
            num_questions=args.num_questions,
            group_size=args.group_size,
        )

    run_pipeline(groups)


if __name__ == "__main__":
    main()
