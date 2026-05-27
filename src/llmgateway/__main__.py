from __future__ import annotations

import uvicorn

from llmgateway.config import env_settings


def main() -> None:
    settings = env_settings()
    uvicorn.run(
        "llmgateway.app:create_app",
        host=settings.host,
        port=settings.port,
        factory=True,
        log_config=None,  # structlog handles formatting
        access_log=False,
        timeout_graceful_shutdown=int(settings.shutdown_grace_s),
    )


if __name__ == "__main__":
    main()
