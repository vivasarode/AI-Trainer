# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from fastapi import FastAPI

app = FastAPI()

@app.get("/")
def greet_json():
    return {"Hello": "World!"}

try:
    from openenv.core import create_app  # type: ignore[import]
except Exception as e:  # pragma: no cover
    raise ImportError(
        "openenv is required. Install dependencies with '\n    uv sync\n'"
    ) from e

try:
    from ..models import AiContestArenaAction, AiContestArenaObservation
    from .ai_contest_arena_environment import AiContestArenaEnvironment
except ImportError:
    from models import AiContestArenaAction, AiContestArenaObservation
    from server.ai_contest_arena_environment import AiContestArenaEnvironment


app = create_app(
    AiContestArenaEnvironment,
    AiContestArenaAction,
    AiContestArenaObservation,
    env_name="ai_contest_arena",
    max_concurrent_envs=1,
)


def main(host: str = "0.0.0.0", port: int = 8000):
    import uvicorn
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    main(port=args.port)
