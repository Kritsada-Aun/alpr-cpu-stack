from abc import ABC, abstractmethod
from dataclasses import dataclass
import numpy as np


@dataclass
class Detection:
    bbox: tuple[int, int, int, int]  # (x1, y1, x2, y2)
    confidence: float
    label: str = "plate"


class BaseDetector(ABC):
    @abstractmethod
    def detect(self, frame: np.ndarray, conf_threshold: float = 0.45) -> list[Detection]:
        raise NotImplementedError