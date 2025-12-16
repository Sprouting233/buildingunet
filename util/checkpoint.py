import os
from dataclasses import dataclass
from typing import Optional

import torch


@dataclass
class BestTracker:
    mode: str  # 'min' or 'max'
    score: Optional[float] = None
    step: int = 0

    def update(self, value: float, step: int) -> bool:
        if self.score is None:
            self.score = value
            self.step = step
            return True

        improved = value > self.score if self.mode == 'max' else value < self.score
        if improved:
            self.score = value
            self.step = step
        return improved


def save_state_dict(model, path: str) -> None:
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    torch.save(model.state_dict(), path)

