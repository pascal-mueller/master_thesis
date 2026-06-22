from collections import Counter
from typing import Any

from torch import Tensor
from torch.nn import Module


def _node_to_str(node: Any) -> str:
    if hasattr(node, "name") and callable(node.name):
        return f"{node.name()}@0x{id(node):x}"

    return repr(node)


def plot_all_paths(paths: list[list[Any]]) -> None:
    path_counts = Counter(
        tuple(_node_to_str(node) for node in path)
        for path in paths
    )

    for path_idx, (_, count) in enumerate(path_counts.items()):
        suffix = "time" if count == 1 else "times"
        print(f"path {path_idx}: {count} {suffix}")


def get_parameter_name(model: Module, variable: Tensor) -> str | None:
    for name, parameter in model.named_parameters():
        if parameter is variable:
            return name

    return None
