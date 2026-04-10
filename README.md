# Long-Horizon Agent RL Reward Design

面向多步搜索问答任务的强化学习奖励信号分析框架。

## 研究内容

系统实现并对比 long-horizon agent RL 训练中的多种 reward 设计策略，涵盖：

- **6 种 Reward 函数**：EM、F1、F1+（Search-R1++）、DualGate（PLAN-MCTS）、Curriculum（Agent-STAR）、StepLevel（Context-Folding + DECS）
- **3 种 Credit Assignment**：GRPO（baseline）、Tree-GRPO（双层优势估计）、HCAPO（后见之明信用分配）
- **5 类分析指标 + 6 种可视化**

## 快速开始

```bash
# 使用 mock 数据运行完整分析
python3 -m reward_framework

# 使用自定义数据
python3 -m reward_framework --data path/to/data.json
```

输出在 `output/` 目录下，包含图表和分析报告。

## 依赖

```
matplotlib
```

## 参考文献

- Search-R1++ (arXiv:2602.19526)
- PLAN-MCTS (arXiv:2602.14083)
- Tree-GRPO (arXiv:2509.21240)
- Agent-STAR (arXiv:2603.21972)
- HCAPO (arXiv:2603.08754)
- Context-Folding (arXiv:2510.11967)
- DECS (arXiv:2509.25827)
- ArenaRL (arXiv:2601.06487)
