# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""
Multi-Agent Contest Arena Environment.

Contestant A submits an answer; the LLM Judge evaluates it against
Contestant B's pre-defined baseline answer and returns a reward in [0, 1].
"""

import os
import random
import re
from uuid import uuid4

from openenv.core.env_server.interfaces import Environment
from openai import OpenAI

try:
    from ..models import AiContestArenaAction, AiContestArenaObservation, AiContestArenaState
except ImportError:
    from models import AiContestArenaAction, AiContestArenaObservation, AiContestArenaState

JUDGE_API_BASE_URL = os.environ.get(
    "API_BASE_URL",
    "https://router.huggingface.co/v1",
)
JUDGE_API_KEY = os.environ.get("HF_TOKEN")
JUDGE_MODEL_NAME = os.environ.get(
    "JUDGE_MODEL_NAME",
    "google/gemma-4-31B-it:novita",
)


TASKS = [
    {
        "difficulty": "Easy",
        "prompt": "Write a Python function that returns the factorial of a non-negative integer n using recursion.",
        "baseline": (
            "def factorial(n):\n"
            "    if n == 0:\n"
            "        return 1\n"
            "    return n * factorial(n - 1)"
        ),
    },
    {
        "difficulty": "Medium",
        "prompt": (
            "Write a Python function that finds all pairs in a list of integers that sum to a given target. "
            "Return a list of tuples. Each pair should appear only once."
        ),
        "baseline": (
            "def find_pairs(nums, target):\n"
            "    seen, pairs = set(), []\n"
            "    for n in nums:\n"
            "        complement = target - n\n"
            "        if complement in seen:\n"
            "            pairs.append((complement, n))\n"
            "        seen.add(n)\n"
            "    return pairs"
        ),
    },
    {
        "difficulty": "Hard",
        "prompt": (
            "Implement a Python class `LRUCache` with a fixed capacity that supports "
            "`get(key)` and `put(key, value)` operations in O(1) time."
        ),
        "baseline": (
            "from collections import OrderedDict\n\n"
            "class LRUCache:\n"
            "    def __init__(self, capacity):\n"
            "        self.cache = OrderedDict()\n"
            "        self.capacity = capacity\n\n"
            "    def get(self, key):\n"
            "        if key not in self.cache:\n"
            "            return -1\n"
            "        self.cache.move_to_end(key)\n"
            "        return self.cache[key]\n\n"
            "    def put(self, key, value):\n"
            "        if key in self.cache:\n"
            "            self.cache.move_to_end(key)\n"
            "        self.cache[key] = value\n"
            "        if len(self.cache) > self.capacity:\n"
            "            self.cache.popitem(last=False)"
        ),
    },
]

JUDGE_PROMPT = """\
You are an impartial programming contest judge. Evaluate two solutions to the problem below.

## Problem
{problem}

## Contestant A's Answer
{answer_a}

## Contestant B's Answer (Baseline)
{answer_b}

Score Contestant A's answer out of 10 based on:
1. Correctness — does it solve the problem accurately?
2. Reasoning — is the logic sound and efficient?
3. Formatting — is the code clean and readable?

Respond in this exact format:
Score: <integer 0-10>
Feedback: <one concise paragraph>
"""


def _get_judge_client() -> OpenAI:
    if not JUDGE_API_KEY:
        raise RuntimeError(
            "Missing HF_TOKEN for judge evaluation. "
            "Set HF_TOKEN in the environment for the ai_contest_arena server process."
        )

    return OpenAI(base_url=JUDGE_API_BASE_URL, api_key=JUDGE_API_KEY)


def _call_judge(problem: str, answer_a: str, answer_b: str) -> tuple[float, str]:
    """Call the LLM judge and return (normalized_reward, feedback)."""
    client = _get_judge_client()
    prompt = JUDGE_PROMPT.format(problem=problem, answer_a=answer_a, answer_b=answer_b)
    try:
        response = client.chat.completions.create(
            model=JUDGE_MODEL_NAME,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=512,
            temperature=0.2,
        )
    except Exception as err:
        raise RuntimeError(
            "LLM judge call failed. Check API_BASE_URL and HF_TOKEN for the ai_contest_arena server process. "
            f"Original error: {err}"
        ) from err

    text = response.choices[0].message.content or ""

    match = re.search(r"Score:\s*(\d+)", text)
    raw_score = int(match.group(1)) if match else 5
    raw_score = max(0, min(10, raw_score))

    # Normalize strictly to (0.0, 1.0) — never exactly 0 or 1
    reward = (raw_score + 0.5) / 11.0

    feedback_match = re.search(r"Feedback:\s*(.+)", text, re.DOTALL)
    feedback = feedback_match.group(1).strip() if feedback_match else text.strip()

    return reward, feedback


class AiContestArenaEnvironment(Environment):
    """
    Multi-Agent Contest Arena.

    On reset(), a random task (Easy / Medium / Hard) is selected.
    On step(action), the LLM Judge scores Contestant A vs the baseline
    and returns a reward strictly in (0.0, 1.0).
    """

    SUPPORTS_CONCURRENT_SESSIONS: bool = True

    def __init__(self):
        self._task: dict = {}
        self._state = AiContestArenaState(episode_id=str(uuid4()), step_count=0)

    def reset(self) -> AiContestArenaObservation:
        self._task = random.choice(TASKS)
        self._state = AiContestArenaState(
            episode_id=str(uuid4()),
            step_count=0,
            current_task=self._task["prompt"],
            judge_feedback="",
        )
        return AiContestArenaObservation(
            task_prompt=self._task["prompt"],
            judge_feedback="",
            done=False,
            reward=0.0,
        )

    def step(self, action: AiContestArenaAction) -> AiContestArenaObservation:
        self._state.step_count += 1

        if not hasattr(self, '_task') or not self._task or 'prompt' not in self._task:
            self._task = random.choice(TASKS)

        reward, feedback = _call_judge(
            problem=self._task["prompt"],
            answer_a=action.answer,
            answer_b=self._task["baseline"],
        )

        self._state.judge_feedback = feedback

        return AiContestArenaObservation(
            task_prompt=self._task["prompt"],
            judge_feedback=feedback,
            done=True,
            reward=reward,
            metadata={"difficulty": self._task["difficulty"], "raw_reward": reward},
        )

    @property
    def state(self) -> AiContestArenaState:
        return self._state
