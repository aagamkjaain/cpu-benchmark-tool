import json
import os
from typing import Any, Dict, List


def format_seconds(seconds: float) -> str:
    seconds = float(seconds)
    if seconds < 60:
        return f"{seconds:.2f}s"
    m, s = divmod(seconds, 60)
    if m < 60:
        return f"{int(m)}m {s:.1f}s"
    h, m = divmod(m, 60)
    return f"{int(h)}h {int(m)}m {s:.0f}s"


def save_json(filepath: str, data: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def human_number(n: float) -> str:
    abs_n = abs(n)
    if abs_n >= 1e9:
        return f"{n/1e9:.2f}B"
    if abs_n >= 1e6:
        return f"{n/1e6:.2f}M"
    if abs_n >= 1e3:
        return f"{n/1e3:.2f}K"
    return f"{n:.0f}"


def load_json(filepath: str, default: Any) -> Any:
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default


def append_history(filepath: str, record: Dict[str, Any], max_items: int = 20) -> List[Dict[str, Any]]:
    history = load_json(filepath, default=[])
    if not isinstance(history, list):
        history = []
    history.append(record)
    history = history[-max_items:]
    save_json(filepath, history)
    return history


