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
        "openenv is required for the web interface. Install dependencies with '\n    uv sync\n'"
    ) from e

try:
    from ..models import AiServerAdminAction, AiServerAdminObservation
    from .ai_server_admin_environment import AiServerAdminEnvironment
except ModuleNotFoundError:
    from models import AiServerAdminAction, AiServerAdminObservation
    from server.ai_server_admin_environment import AiServerAdminEnvironment


# Create the app with web interface and README integration
app = create_app(
    AiServerAdminEnvironment,
    AiServerAdminAction,
    AiServerAdminObservation,
    env_name="ai_server_admin",
    max_concurrent_envs=1,  # increase this number to allow more concurrent WebSocket sessions
)


def main(host: str = "0.0.0.0", port: int = 8001):
    """
    Entry point for direct execution via uv run or python -m.

    This function enables running the server without Docker:
        uv run --project . server
        uv run --project . server --port 8001
        python -m ai_server_admin.server.app

    Args:
        host: Host address to bind to (default: "0.0.0.0")
        port: Port number to listen on (default: 8000)

    For production deployments, consider using uvicorn directly with
    multiple workers:
        uvicorn ai_server_admin.server.app:app --workers 4
    """
    import uvicorn

    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8001)
    args = parser.parse_args()
    main(port=args.port)
