import logging
import subprocess
import time

from jobs.ticks_aggregation import aggregate_flow

logger = logging.getLogger(__name__)

WORK_POOL_NAME = "docker-pool"


def ensure_work_pool(name: str = WORK_POOL_NAME) -> None:
    """Create or update the Docker work pool used for deployments."""
    last_error: Exception | None = None
    for attempt in range(1, 31):
        try:
            subprocess.run(
                [
                    "prefect",
                    "work-pool",
                    "create",
                    name,
                    "--type",
                    "docker",
                    "--overwrite",
                ],
                check=True,
            )
            return
        except Exception as exc:
            last_error = exc
            logger.warning(
                "Waiting for Prefect server/work pool bootstrap (%s/30): %s",
                attempt,
                exc,
            )
            time.sleep(2)

    raise RuntimeError(f"Failed to create work pool {name}") from last_error


def deploy_all_flows():
    ensure_work_pool()
    aggregate_flow.deploy(
        name="aggregate_flow:1.0",
        work_pool_name=WORK_POOL_NAME,
        image="aggregation-flow:1.0",
        push=False
    )


if __name__ == "__main__":
    deploy_all_flows()
