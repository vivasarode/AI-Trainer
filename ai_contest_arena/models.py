# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""
Data models for the Multi-Agent Contest Arena Environment.

Contestant A submits an answer (Action); the environment evaluates it
against a Baseline (Contestant B) using an LLM-as-a-Judge.
"""

from openenv.core.env_server.types import Action, Observation, State
from pydantic import Field


class AiContestArenaAction(Action):
    """Contestant A's submitted answer to the current task."""

    answer: str = Field(..., description="Contestant A's solution to the current task")


class AiContestArenaObservation(Observation):
    """Observation returned after each step — task prompt and judge feedback."""

    task_prompt: str = Field(default="", description="The task/problem to solve")
    judge_feedback: str = Field(default="", description="LLM Judge's evaluation feedback")


class AiContestArenaState(State):
    """Full environment state — current task and latest judge feedback."""

    current_task: str = Field(default="", description="The active task prompt")
    judge_feedback: str = Field(default="", description="Latest judge feedback")
