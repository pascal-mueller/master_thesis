from __future__ import annotations

import contextlib
import io
import sys
from pathlib import Path
from typing import Any

import torch


ROOT = Path(__file__).resolve().parents[3]
PYTORCHVIZ = ROOT / "pytorchviz"
if PYTORCHVIZ.exists():
    sys.path.insert(0, str(PYTORCHVIZ))

from torchviz import make_dot  # noqa: E402


OUTPUT_DIR = ROOT / "report" / "diagrams" / "autograd"
FORMATS = ("pdf", "png")


def build_example() -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    x = torch.tensor(2.0, requires_grad=True)
    y = torch.tensor(1.0, requires_grad=True)

    v2 = x + y
    v3 = torch.sin(y)
    v4 = v2 / v3
    v5 = v4 - x

    return v5, {"x": x, "y": y}


def iter_grad_fns(root: Any) -> list[Any]:
    ordered: list[Any] = []
    seen: set[Any] = set()

    def visit(node: Any | None) -> None:
        if node is None or node in seen:
            return
        seen.add(node)
        ordered.append(node)
        for next_fn, _ in getattr(node, "next_functions", ()):
            visit(next_fn)

    visit(root)
    return ordered


def leaf_grad_annotations(output: torch.Tensor) -> dict[Any, dict[str, tuple[torch.Tensor]]]:
    output.backward(retain_graph=True)
    annotations: dict[Any, dict[str, tuple[torch.Tensor]]] = {}

    for node in iter_grad_fns(output.grad_fn):
        if "AccumulateGrad" not in type(node).__name__ or not hasattr(node, "variable"):
            continue
        grad = node.variable.grad
        if grad is not None:
            annotations[node] = {"grads": (grad.detach().clone(),)}

    return annotations


def render_variant(
    name: str,
    *,
    show_attrs: bool,
    show_saved: bool,
    max_attr_chars: int = 50,
    include_leaf_grads: bool = False,
) -> list[Path]:
    output, params = build_example()
    grads = leaf_grad_annotations(output) if include_leaf_grads else None

    with contextlib.redirect_stdout(io.StringIO()):
        dot = make_dot(
            output,
            params=params,
            show_attrs=show_attrs,
            show_saved=show_saved,
            max_attr_chars=max_attr_chars,
            grads=grads,
        )

    written: list[Path] = []
    base = OUTPUT_DIR / name
    for fmt in FORMATS:
        dot.render(str(base), format=fmt, cleanup=True)
        written.append(base.with_suffix(f".{fmt}"))
    return written


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    variants = {
        "autograd_plain": dict(show_attrs=False, show_saved=False),
        "autograd_attrs": dict(show_attrs=True, show_saved=False),
        "autograd_saved": dict(show_attrs=False, show_saved=True),
        "autograd_attrs_saved": dict(show_attrs=True, show_saved=True),
        "autograd_attrs_saved_long": dict(
            show_attrs=True,
            show_saved=True,
            max_attr_chars=200,
        ),
        "autograd_attrs_saved_leaf_grads": dict(
            show_attrs=True,
            show_saved=True,
            include_leaf_grads=True,
        ),
    }

    for name, kwargs in variants.items():
        for path in render_variant(name, **kwargs):
            print(path.relative_to(ROOT))


if __name__ == "__main__":
    main()
