from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Callable

import numpy as np


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def make_logger(log_path: str | Path) -> Callable[[str], None]:
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    def _log(message: str) -> None:
        print(message)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8") as f:
            f.write(message + "\n")

    return _log
