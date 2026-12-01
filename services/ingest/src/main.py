import os
import signal
import threading
import time

from alpr_shared import RedisStreamClient, load_cameras_config, setup_logger
from .worker import CameraWorker


def wait_for_redis(client: RedisStreamClient, logger) -> None:
    while True:
        try:
            if client.ping():
                logger.info("Connected to Redis")
                return
        except Exception as exc:
            logger.warning("Waiting for Redis (%s)...", exc)
        time.sleep(2)


def main() -> None:
    logger = setup_logger("ingest")
    config_path = os.getenv("CAMERAS_CONFIG_PATH", "/app/config/cameras.yaml")

    cameras = load_cameras_config(config_path)
    if not cameras:
        logger.warning("No enabled cameras found in %s", config_path)
        return

    redis_client = RedisStreamClient()
    wait_for_redis(redis_client, logger)

    stop_event = threading.Event()

    def _handle_signal(signum, _frame) -> None:
        logger.info("Received signal %s, shutting down...", signum)
        stop_event.set()

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    workers = [
        CameraWorker(cam, redis_client, stop_event, logger)
        for cam in cameras
    ]
    for worker in workers:
        worker.start()

    logger.info("Started %d camera worker(s)", len(workers))

    while not stop_event.is_set():
        stop_event.wait(timeout=1.0)

    for worker in workers:
        worker.join(timeout=5.0)

    logger.info("Ingest service exited cleanly")


if __name__ == "__main__":
    main()