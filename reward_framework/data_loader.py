"""
数据加载与 Mock 数据生成

提供两种数据来源：
1. load_trajectories_from_json: 从 JSON 文件加载真实轨迹数据
2. generate_mock_data: 生成模拟的多步搜索问答轨迹（用于框架验证和 demo）

JSON 数据格式约定（你的真实数据需要转成这个格式）：
{
    "groups": [
        {
            "group_id": "q001",
            "question": "Who directed Inception?",
            "ground_truth": "Christopher Nolan",
            "trajectories": [
                {
                    "traj_id": "q001_t0",
                    "steps": [
                        {"step_type": "think", "content": "I need to search...", "token_count": 30},
                        {"step_type": "search", "content": "Inception director", "token_count": 5},
                        {"step_type": "observation", "content": "Inception is a 2010 film directed by Christopher Nolan...", "token_count": 150},
                        {"step_type": "think", "content": "The director is Christopher Nolan", "token_count": 15},
                        {"step_type": "answer", "content": "Christopher Nolan", "token_count": 5}
                    ],
                    "final_answer": "Christopher Nolan",
                    "is_correct": true
                },
                ...
            ]
        },
        ...
    ]
}
"""

from __future__ import annotations

import json
import random
from typing import Optional

from reward_framework.types import Step, StepType, Trajectory, TrajectoryGroup


def load_trajectories_from_json(path: str) -> list[TrajectoryGroup]:
    """
    从 JSON 文件加载轨迹数据

    Args:
        path: JSON 文件路径

    Returns:
        TrajectoryGroup 列表
    """
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    groups: list[TrajectoryGroup] = []
    for g in data["groups"]:
        trajs: list[Trajectory] = []
        for t in g["trajectories"]:
            steps: list[Step] = []
            for i, s in enumerate(t["steps"]):
                steps.append(
                    Step(
                        step_idx=i,
                        step_type=StepType(s["step_type"]),
                        content=s["content"],
                        token_count=s.get("token_count", len(s["content"].split())),
                        metadata=s.get("metadata", {}),
                    )
                )
            final_answer = t.get("final_answer")
            is_correct = t.get("is_correct")
            total_tokens = sum(s.token_count for s in steps)
            trajs.append(
                Trajectory(
                    traj_id=t["traj_id"],
                    question=g["question"],
                    steps=steps,
                    ground_truth=g["ground_truth"],
                    final_answer=final_answer,
                    is_correct=is_correct,
                    total_tokens=total_tokens,
                    group_id=g["group_id"],
                    metadata=t.get("metadata", {}),
                )
            )
        groups.append(
            TrajectoryGroup(
                group_id=g["group_id"],
                question=g["question"],
                ground_truth=g["ground_truth"],
                trajectories=trajs,
            )
        )
    return groups


# ============================================================
# Mock 数据生成
# ============================================================

_MOCK_QA = [
    {
        "question": "Who wrote the novel '1984' and in what year was it published?",
        "ground_truth": "George Orwell|1949",
        "search_queries_good": ["1984 novel author", "1984 publication year George Orwell"],
        "search_queries_bad": ["best novels of all time", "dystopian fiction list"],
        "observations_good": [
            "1984 is a dystopian novel by English author George Orwell, published in 1949.",
            "George Orwell wrote 1984, which was published on 8 June 1949 by Secker & Warburg.",
        ],
        "observations_bad": [
            "Top 100 novels include To Kill a Mockingbird, Pride and Prejudice...",
            "Dystopian fiction is a genre of speculative fiction...",
        ],
        "correct_answer": "George Orwell",
        "wrong_answers": ["Aldous Huxley", "Ray Bradbury"],
    },
    {
        "question": "What is the capital of Australia and what is its population?",
        "ground_truth": "Canberra",
        "search_queries_good": ["capital of Australia", "Canberra population"],
        "search_queries_bad": ["largest city Australia", "Sydney facts"],
        "observations_good": [
            "Canberra is the capital city of Australia with a population of approximately 467,000.",
            "The capital of Australia is Canberra, located in the Australian Capital Territory.",
        ],
        "observations_bad": [
            "Sydney is the largest city in Australia with a population of 5.3 million.",
            "Melbourne is known for its culture and sports events...",
        ],
        "correct_answer": "Canberra",
        "wrong_answers": ["Sydney", "Melbourne"],
    },
    {
        "question": "Which company developed the Transformer architecture and in which paper was it introduced?",
        "ground_truth": "Google|Attention Is All You Need",
        "search_queries_good": ["Transformer architecture paper", "Attention Is All You Need authors"],
        "search_queries_bad": ["deep learning models", "neural network history"],
        "observations_good": [
            "The Transformer was introduced in 'Attention Is All You Need' by Vaswani et al. from Google Brain, published in 2017.",
            "Google researchers proposed the Transformer architecture in the landmark paper 'Attention Is All You Need'.",
        ],
        "observations_bad": [
            "Deep learning has revolutionized artificial intelligence...",
            "Neural networks have a long history dating back to the 1940s...",
        ],
        "correct_answer": "Google",
        "wrong_answers": ["OpenAI", "Facebook"],
    },
    {
        "question": "What is the highest mountain in Africa and how tall is it?",
        "ground_truth": "Mount Kilimanjaro|5895",
        "search_queries_good": ["highest mountain Africa", "Kilimanjaro height meters"],
        "search_queries_bad": ["African geography", "tallest mountains world"],
        "observations_good": [
            "Mount Kilimanjaro in Tanzania is the highest mountain in Africa at 5,895 meters above sea level.",
            "Kilimanjaro, standing at 5,895m, is Africa's tallest peak and the world's highest free-standing mountain.",
        ],
        "observations_bad": [
            "Africa is the second-largest continent with diverse geography...",
            "The tallest mountains in the world are in the Himalayas...",
        ],
        "correct_answer": "Mount Kilimanjaro",
        "wrong_answers": ["Mount Kenya", "Mount Elbrus"],
    },
    {
        "question": "Who painted the Mona Lisa and where is it currently displayed?",
        "ground_truth": "Leonardo da Vinci|Louvre",
        "search_queries_good": ["Mona Lisa painter", "Mona Lisa museum location"],
        "search_queries_bad": ["famous paintings", "Italian art Renaissance"],
        "observations_good": [
            "The Mona Lisa was painted by Leonardo da Vinci and is displayed at the Louvre Museum in Paris.",
            "Leonardo da Vinci painted the Mona Lisa between 1503 and 1519. It hangs in the Louvre, Paris.",
        ],
        "observations_bad": [
            "Famous paintings include Starry Night, The Scream, and Girl with a Pearl Earring...",
            "The Renaissance was a period of cultural rebirth in Europe...",
        ],
        "correct_answer": "Leonardo da Vinci",
        "wrong_answers": ["Michelangelo", "Raphael"],
    },
]


def _make_trajectory(
    qa: dict,
    traj_id: str,
    quality: str,
    group_id: str,
    rng: random.Random,
) -> Trajectory:
    """
    根据质量等级生成一条轨迹

    Args:
        qa: 问答数据
        traj_id: 轨迹 ID
        quality: 质量等级 "good" / "medium" / "bad" / "no_answer"
        group_id: 所属组 ID
        rng: 随机数生成器

    Returns:
        生成的轨迹
    """
    steps: list[Step] = []
    idx = 0

    num_rounds = rng.randint(1, 3) if quality != "no_answer" else rng.randint(1, 2)

    for round_i in range(num_rounds):
        # Think
        if quality == "good":
            think_content = f"Let me search for specific information about {qa['question'][:50]}..."
            think_tokens = rng.randint(20, 80)
        elif quality == "medium":
            think_content = f"I should look up some information. Round {round_i + 1}."
            think_tokens = rng.randint(50, 200)
        else:
            think_content = "Hmm, let me think about this... " * rng.randint(3, 10)
            think_tokens = rng.randint(150, 500)

        steps.append(Step(step_idx=idx, step_type=StepType.THINK, content=think_content, token_count=think_tokens))
        idx += 1

        # Search
        if quality in ("good", "medium") and round_i < len(qa["search_queries_good"]):
            query = qa["search_queries_good"][round_i]
            if quality == "medium" and rng.random() < 0.4:
                query = qa["search_queries_bad"][min(round_i, len(qa["search_queries_bad"]) - 1)]
        else:
            query = qa["search_queries_bad"][min(round_i, len(qa["search_queries_bad"]) - 1)]

        steps.append(Step(step_idx=idx, step_type=StepType.SEARCH, content=query, token_count=len(query.split())))
        idx += 1

        # Observation
        if quality in ("good", "medium") and round_i < len(qa["observations_good"]):
            obs = qa["observations_good"][round_i]
            if quality == "medium" and rng.random() < 0.3:
                obs = qa["observations_bad"][min(round_i, len(qa["observations_bad"]) - 1)]
        else:
            obs = qa["observations_bad"][min(round_i, len(qa["observations_bad"]) - 1)]

        steps.append(Step(step_idx=idx, step_type=StepType.OBSERVATION, content=obs, token_count=len(obs.split())))
        idx += 1

    # Answer (or not)
    if quality == "no_answer":
        final_answer = None
        is_correct = False
    elif quality == "good":
        final_answer = qa["correct_answer"]
        is_correct = True
    elif quality == "medium":
        final_answer = qa["correct_answer"] if rng.random() < 0.5 else rng.choice(qa["wrong_answers"])
        is_correct = final_answer == qa["correct_answer"]
    else:
        final_answer = rng.choice(qa["wrong_answers"])
        is_correct = False

    if final_answer is not None:
        think_final = f"Based on the search results, I can now answer the question."
        steps.append(Step(step_idx=idx, step_type=StepType.THINK, content=think_final, token_count=15))
        idx += 1
        steps.append(Step(step_idx=idx, step_type=StepType.ANSWER, content=final_answer, token_count=len(final_answer.split())))
        idx += 1

    total_tokens = sum(s.token_count for s in steps)

    return Trajectory(
        traj_id=traj_id,
        question=qa["question"],
        steps=steps,
        ground_truth=qa["ground_truth"],
        final_answer=final_answer,
        is_correct=is_correct,
        total_tokens=total_tokens,
        group_id=group_id,
    )


def generate_mock_data(
    num_questions: int = 5,
    group_size: int = 8,
    seed: int = 42,
) -> list[TrajectoryGroup]:
    """
    生成模拟的多步搜索问答轨迹数据

    每个问题生成 group_size 条轨迹，质量分布：
    - 25% good（搜索精准、答案正确）
    - 25% medium（搜索和答案质量参差不齐）
    - 25% bad（搜索不相关、答案错误）
    - 25% no_answer（未给出答案）

    Args:
        num_questions: 问题数量（最多 5 个）
        group_size: 每个问题的采样轨迹数
        seed: 随机种子

    Returns:
        TrajectoryGroup 列表
    """
    rng = random.Random(seed)
    num_questions = min(num_questions, len(_MOCK_QA))
    qualities = ["good", "medium", "bad", "no_answer"]

    groups: list[TrajectoryGroup] = []
    for qi in range(num_questions):
        qa = _MOCK_QA[qi]
        group_id = f"q{qi:03d}"
        trajs: list[Trajectory] = []

        for ti in range(group_size):
            quality = qualities[ti % len(qualities)]
            traj_id = f"{group_id}_t{ti:02d}"
            traj = _make_trajectory(qa, traj_id, quality, group_id, rng)
            trajs.append(traj)

        groups.append(
            TrajectoryGroup(
                group_id=group_id,
                question=qa["question"],
                ground_truth=qa["ground_truth"],
                trajectories=trajs,
            )
        )

    return groups


def save_trajectories_to_json(groups: list[TrajectoryGroup], path: str) -> None:
    """
    将轨迹数据保存为 JSON 文件

    Args:
        groups: TrajectoryGroup 列表
        path: 输出文件路径
    """
    data = {
        "groups": [
            {
                "group_id": g.group_id,
                "question": g.question,
                "ground_truth": g.ground_truth,
                "trajectories": [
                    {
                        "traj_id": t.traj_id,
                        "steps": [
                            {
                                "step_type": s.step_type.value,
                                "content": s.content,
                                "token_count": s.token_count,
                            }
                            for s in t.steps
                        ],
                        "final_answer": t.final_answer,
                        "is_correct": t.is_correct,
                    }
                    for t in g.trajectories
                ],
            }
            for g in groups
        ]
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
