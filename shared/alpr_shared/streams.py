import os
from typing import Any, Optional, Type, TypeVar
import redis
from pydantic import BaseModel

STREAM_FRAMES = "alpr:frames"
STREAM_PLATES = "alpr:plates"
STREAM_EVENTS = "alpr:events"

T = TypeVar("T", bound=BaseModel)


class RedisStreamClient:
    def __init__(
        self,
        redis_url: Optional[str] = None,
        default_maxlen: Optional[int] = None,
    ) -> None:
        url = redis_url or os.getenv("REDIS_URL", "redis://localhost:6379/0")
        self.default_maxlen = default_maxlen or int(
            os.getenv("REDIS_STREAM_MAXLEN", "1000")
        )
        self.client = redis.Redis.from_url(url, decode_responses=True)

    def ping(self) -> bool:
        return bool(self.client.ping())

    def publish(
        self,
        stream: str,
        model: BaseModel,
        maxlen: Optional[int] = None,
    ) -> str:
        limit = maxlen if maxlen is not None else self.default_maxlen
        return self.client.xadd(
            stream,
            {"payload": model.model_dump_json()},
            maxlen=limit,
            approximate=True,
        )

    def ensure_group(self, stream: str, group: str, start_id: str = "$") -> None:
        try:
            self.client.xgroup_create(stream, group, id=start_id, mkstream=True)
        except redis.ResponseError as exc:
            if "BUSYGROUP" not in str(exc):
                raise

    def read_group(
        self,
        stream: str,
        group: str,
        consumer: str,
        model_cls: Type[T],
        count: int = 1,
        block_ms: int = 2000,
    ) -> list[tuple[str, T]]:
        response: Any = self.client.xreadgroup(
            groupname=group,
            consumername=consumer,
            streams={stream: ">"},
            count=count,
            block=block_ms,
        )
        results: list[tuple[str, T]] = []
        if not response:
            return results

        for _stream_name, entries in response:
            for msg_id, fields in entries:
                payload = fields.get("payload")
                if payload:
                    results.append((msg_id, model_cls.model_validate_json(payload)))
        return results

    def ack(self, stream: str, group: str, msg_id: str) -> int:
        return int(self.client.xack(stream, group, msg_id))