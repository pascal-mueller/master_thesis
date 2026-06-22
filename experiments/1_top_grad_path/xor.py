from __future__ import annotations

import argparse
import contextlib
import csv
import io
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn as nn
from torchviz import make_dot

import semiflow as sf


RESULT_DIR = Path(__file__).resolve().parent / "results"

Y = torch.tensor([[0.0], [1.0], [1.0], [0.0]], dtype=torch.float32)
BASE_X = torch.tensor(
    [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]],
    dtype=torch.float32,
)

XOR_VARIANTS: list[tuple[str, torch.Tensor]] = [
    ("zero_one", BASE_X),
    ("plus_half", BASE_X + 0.5),
    ("minus_half", BASE_X - 0.5),
    ("centered", 2.0 * BASE_X - 1.0),
]


@dataclass
class VariantResult:
    name: str
    x: torch.Tensor
    model: "XORSimpleModel"
    final_loss: float
    final_accuracy: float
    top_parameter: str
    top_value: float
    top_path: str
    ablated_loss: float | None = None
    ablated_accuracy: float | None = None


class XORSimpleModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.mlp_hidden = nn.Linear(2, 2)
        self.mlp_out = nn.Linear(2, 1)
        self.skip = nn.Linear(2, 1, bias=False)

    def forward(self, x):
        h = torch.tanh(self.mlp_hidden(x))
        mlp_out = self.mlp_out(h)
        skip_out = self.skip(x)
        combined = mlp_out + skip_out
        return torch.sigmoid(combined)


def _format_node(node: Any) -> str | None:
    if node is None:
        return None

    name = getattr(node, "name", None)
    if callable(name):
        return f"{name()}@0x{id(node):x}"

    return repr(node)


def _format_state_value(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()

    if isinstance(value, dict):
        return {key: _format_state_value(item) for key, item in value.items()}

    if isinstance(value, list):
        return [_format_state_value(item) for item in value]

    if isinstance(value, tuple):
        return tuple(_format_state_value(item) for item in value)

    if hasattr(value, "name") and callable(value.name):
        return _format_node(value)

    return value


def _format_state_lines(value: Any, indent: int = 0) -> list[str]:
    prefix = " " * indent

    if isinstance(value, dict):
        lines = []
        for key, item in value.items():
            formatted_item = _format_state_value(item)
            if isinstance(formatted_item, (dict, list, tuple)):
                lines.append(f"{prefix}{key}:")
                lines.extend(_format_state_lines(formatted_item, indent + 2))
            else:
                lines.append(f"{prefix}{key}: {formatted_item}")
        return lines

    if isinstance(value, (list, tuple)):
        lines = []
        for item in value:
            formatted_item = _format_state_value(item)
            if isinstance(formatted_item, (dict, list, tuple)):
                lines.append(f"{prefix}-")
                lines.extend(_format_state_lines(formatted_item, indent + 2))
            else:
                lines.append(f"{prefix}- {formatted_item}")
        return lines

    return [f"{prefix}{_format_state_value(value)}"]


def _path_types(path: list[Any]) -> str:
    return " -> ".join(type(node).__name__ for node in path)


def _path_types_with_coords(path: list[tuple[Any, tuple[int, ...]]]) -> str:
    parts: list[str] = []
    for node, coord in path:
        name = type(node).__name__
        if len(coord) == 0:
            parts.append(name)
        else:
            parts.append(f"{name}{coord}")
    return " -> ".join(parts)


def _element_label(name: str, element_idx: tuple[int, ...]) -> str:
    idx = ",".join(str(i) for i in element_idx)
    return f"{name}[{idx}]"


def _find_parameter_state(semiring: sf.MaxProductSemiring, parameter: torch.Tensor) -> dict[str, Any]:
    for node, state in semiring.node_states.items():
        if type(node).__name__ == "AccumulateGrad" and getattr(node, "variable", None) is parameter:
            return state

    raise RuntimeError("Parameter state not found")


def write_node_states(semiring: sf.MaxProductSemiring, output_path: Path) -> None:
    lines = []
    for index, (node, state) in enumerate(semiring.node_states.items()):
        lines.append(f"Node {index}: {_format_node(node)}")
        lines.extend(_format_state_lines(state, indent=2))
        lines.append("")

    output_path.write_text("\n".join(lines), encoding="utf-8")


def _set_icml_style() -> None:
    sns.set_theme(
        context="paper",
        style="whitegrid",
        font="serif",
        rc={
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "axes.linewidth": 0.8,
            "grid.linewidth": 0.5,
            "lines.linewidth": 1.8,
            "figure.dpi": 150,
            "savefig.dpi": 300,
        },
    )


def write_training_plot(
    output_path: Path,
    variant_name: str,
    losses: list[float],
    accuracies: list[float],
) -> None:
    _set_icml_style()
    epochs = list(range(1, len(losses) + 1))
    fig, ax_acc = plt.subplots(figsize=(5.2, 3.2))

    sns.lineplot(
        x=epochs,
        y=accuracies,
        ax=ax_acc,
        color="#1f77b4",
        label="Accuracy",
        linewidth=2.0,
    )
    ax_acc.set_xlabel("Epoch")
    ax_acc.set_ylabel("Accuracy", color="#1f77b4")
    ax_acc.set_ylim(0.0, 1.05)
    ax_acc.tick_params(axis="y", labelcolor="#1f77b4")
    ax_acc.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax_acc.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax_acc.grid(True, axis="y", alpha=0.3)

    ax_loss = ax_acc.twinx()
    sns.lineplot(
        x=epochs,
        y=losses,
        ax=ax_loss,
        color="#d62728",
        label="Loss",
        linewidth=2.0,
    )
    ax_loss.set_ylabel("Loss", color="#d62728")
    ax_loss.tick_params(axis="y", labelcolor="#d62728")
    ax_loss.grid(False)

    acc_lines, acc_labels = ax_acc.get_legend_handles_labels()
    loss_lines, loss_labels = ax_loss.get_legend_handles_labels()
    ax_acc.legend(acc_lines + loss_lines, acc_labels + loss_labels, loc="center right", frameon=True)
    ax_loss.get_legend().remove()

    ax_acc.set_title(f"XOR training: {variant_name}")
    sns.despine(ax=ax_acc, right=False)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def write_paths_csv(output_path: Path, records: list[dict[str, Any]]) -> None:
    with output_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(
            csv_file,
            fieldnames=["parameter_element", "top_pos", "path"],
        )
        writer.writeheader()
        for record in records:
            writer.writerow(record)


def write_top_path_report(output_path: Path, top_records: list[dict[str, Any]]) -> None:
    lines = ["Top positive max-product path(s)", ""]
    for record in top_records:
        lines.append(f"parameter_element: {record['parameter_element']}")
        lines.append(f"top_pos: {record['top_pos']:.12g}")
        lines.append(f"path: {record['path']}")
        lines.append("")

    output_path.write_text("\n".join(lines), encoding="utf-8")


def train_model(
    x: torch.Tensor,
    epochs: int,
    seed: int,
) -> tuple[XORSimpleModel, list[float], list[float], float, float]:
    torch.manual_seed(seed)
    model = XORSimpleModel()
    criterion = nn.BCELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.05)

    losses = []
    accuracies = []

    for _ in range(epochs):
        model.train()
        optimizer.zero_grad()

        output = model(x)
        loss = criterion(output, Y)
        labels = (output > 0.5).float()
        accuracy = (labels == Y).float().mean()

        losses.append(float(loss.item()))
        accuracies.append(float(accuracy.item()))

        loss.backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        output = model(x)
        final_loss = float(criterion(output, Y).item())
        final_accuracy = float(((output > 0.5).float() == Y).float().mean().item())

    return model, losses, accuracies, final_loss, final_accuracy


def reconstruct_parameter_paths(
    semiring: sf.MaxProductSemiring,
    model: XORSimpleModel,
) -> list[dict[str, Any]]:
    records = []

    for name, parameter in model.named_parameters():
        state = _find_parameter_state(semiring, parameter)
        top_pos = state["top_pos"].detach().cpu()

        for element_idx in product(*[range(size) for size in parameter.shape]):
            with contextlib.redirect_stdout(io.StringIO()):
                result = semiring.reconstruct_path(parameter, element_idx=element_idx, kind="pos", return_coords=True)

            records.append(
                {
                    "parameter_element": _element_label(name, element_idx),
                    "top_pos": float(top_pos[element_idx].item()),
                    "path": _path_types_with_coords(result),
                }
            )

    return records


def analyze_variant(
    variant_name: str,
    x: torch.Tensor,
    model: XORSimpleModel,
    output_dir: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    criterion = nn.BCELoss()
    model.train()
    model.zero_grad(set_to_none=True)
    output = model(x)
    loss = criterion(output, Y)

    with contextlib.redirect_stdout(io.StringIO()):
        semiring = sf.run(loss, semiring=sf.MaxProductSemiring())

    write_node_states(semiring, output_dir / f"{variant_name}_node_states.txt")

    with contextlib.redirect_stdout(io.StringIO()):
        dot = make_dot(loss, params=dict(model.named_parameters()))
        dot.render(str(output_dir / f"{variant_name}_graph"), format="png", cleanup=True)

    records = reconstruct_parameter_paths(semiring, model)
    write_paths_csv(output_dir / f"{variant_name}_paths.csv", records)

    best_value = max(record["top_pos"] for record in records)
    tolerance = 1e-10
    top_records = [
        record
        for record in records
        if abs(record["top_pos"] - best_value) <= tolerance
    ]
    write_top_path_report(output_dir / f"{variant_name}_top_path.txt", top_records)

    return records, top_records


def evaluate_skip_ablation(model: XORSimpleModel, x: torch.Tensor) -> tuple[float, float]:
    criterion = nn.BCELoss()
    saved_skip = model.skip.weight.detach().clone()

    model.eval()
    with torch.no_grad():
        model.skip.weight.zero_()
        output = model(x)
        loss = float(criterion(output, Y).item())
        accuracy = float(((output > 0.5).float() == Y).float().mean().item())
        model.skip.weight.copy_(saved_skip)

    return loss, accuracy


def write_combined_training_plot(
    output_path: Path,
    variant_data: dict[str, tuple[list[float], list[float]]],
) -> None:
    _set_icml_style()
    fig, ax_acc = plt.subplots(figsize=(6.4, 3.8))
    ax_loss = ax_acc.twinx()

    acc_colors = ["#1f77b4", "#2ca02c", "#9467bd", "#8c564d"]  # blue, green, purple, brown
    loss_palette = sns.color_palette("Reds", n_colors=len(variant_data) + 2)[2:]
    loss_width = 1.5

    for idx, (variant_name, (losses, accuracies)) in enumerate(variant_data.items()):
        epochs = list(range(1, len(accuracies) + 1))
        sns.lineplot(
            x=epochs,
            y=accuracies,
            ax=ax_acc,
            color=acc_colors[idx],
            linewidth=1.5,
            label=f"{variant_name} accuracy",
        )
        sns.lineplot(
            x=epochs,
            y=losses,
            ax=ax_loss,
            color=loss_palette[idx],
            linewidth=loss_width,
            label=f"{variant_name} loss",
        )

    ax_acc.set_xlabel("Epoch")
    ax_acc.set_ylabel("Accuracy", color="#1f77b4")
    ax_acc.set_ylim(0.0, 1.05)
    ax_acc.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax_acc.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax_acc.tick_params(axis="y", labelcolor="#1f77b4")
    ax_acc.grid(True, axis="y", alpha=0.3)
    ax_loss.set_ylabel("Loss", color="#d62728")
    ax_loss.tick_params(axis="y", labelcolor="#d62728")
    ax_loss.grid(False)

    acc_lines, acc_labels = ax_acc.get_legend_handles_labels()
    loss_lines, loss_labels = ax_loss.get_legend_handles_labels()
    ax_acc.legend(
        acc_lines + loss_lines,
        acc_labels + loss_labels,
        fontsize=7,
        ncol=2,
        frameon=True,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.18),
    )
    ax_loss.get_legend().remove()

    ax_acc.set_title("XOR training: all encodings")
    sns.despine(ax=ax_acc, right=False)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def write_summary(output_path: Path, results: list[VariantResult]) -> None:
    with output_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(
            csv_file,
            fieldnames=[
                "variant",
                "final_loss",
                "final_accuracy",
                "ablated_loss",
                "ablated_accuracy",
                "top_parameter",
                "top_value",
                "top_path",
            ],
        )
        writer.writeheader()
        for result in results:
            writer.writerow(
                {
                    "variant": result.name,
                    "final_loss": result.final_loss,
                    "final_accuracy": result.final_accuracy,
                    "ablated_loss": result.ablated_loss,
                    "ablated_accuracy": result.ablated_accuracy,
                    "top_parameter": result.top_parameter,
                    "top_value": result.top_value,
                    "top_path": result.top_path,
                }
            )


def _format_tensor_for_table(tensor: torch.Tensor) -> str:
    tensor = tensor.detach().cpu()

    if tensor.ndim == 0:
        return f"{tensor.item():.6g}"

    if tensor.ndim == 1:
        return "[" + ", ".join(f"{value.item():.6g}" for value in tensor) + "]"

    if tensor.ndim == 2:
        rows = [
            "[" + ", ".join(f"{value.item():.6g}" for value in row) + "]"
            for row in tensor
        ]
        return "[" + "; ".join(rows) + "]"

    return str(tensor.tolist())


def _weight_record(variant_name: str, model: XORSimpleModel) -> dict[str, str]:
    return {
        "variant": variant_name,
        "mlp_hidden.weight": _format_tensor_for_table(model.mlp_hidden.weight),
        "mlp_hidden.bias": _format_tensor_for_table(model.mlp_hidden.bias),
        "mlp_out.weight": _format_tensor_for_table(model.mlp_out.weight),
        "mlp_out.bias": _format_tensor_for_table(model.mlp_out.bias),
        "skip.weight": _format_tensor_for_table(model.skip.weight),
    }


def print_weights(variant_name: str, model: XORSimpleModel) -> None:
    print(f"\nLearned weights ({variant_name} variant):")
    for key, value in _weight_record(variant_name, model).items():
        if key == "variant":
            continue
        print(f"  {key}: {value}")


def write_weights_csv(output_path: Path, records: list[dict[str, str]]) -> None:
    fieldnames = [
        "variant",
        "mlp_hidden.weight",
        "mlp_hidden.bias",
        "mlp_out.weight",
        "mlp_out.bias",
        "skip.weight",
    ]
    with output_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)


def run_experiment(
    output_dir: str | Path | None = None,
    epochs: int = 500,
    seed: int = 0,
) -> None:
    output_dir = Path(output_dir) if output_dir is not None else RESULT_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    results: list[VariantResult] = []
    variant_data: dict[str, tuple[list[float], list[float]]] = {}
    weight_records: list[dict[str, str]] = []

    for variant_name, x in XOR_VARIANTS:
        print(f"Running variant: {variant_name}")
        model, losses, accuracies, final_loss, final_accuracy = train_model(
            x=x,
            epochs=epochs,
            seed=seed,
        )
        variant_data[variant_name] = (losses, accuracies)

        print_weights(variant_name, model)
        weight_records.append(_weight_record(variant_name, model))

        write_training_plot(
            output_dir / f"{variant_name}_training.png",
            variant_name,
            losses,
            accuracies,
        )

        _, top_records = analyze_variant(
            variant_name=variant_name,
            x=x,
            model=model,
            output_dir=output_dir,
        )
        top_summary = "; ".join(record["parameter_element"] for record in top_records)
        top_path = " || ".join(record["path"] for record in top_records)

        results.append(
            VariantResult(
                name=variant_name,
                x=x,
                model=model,
                final_loss=final_loss,
                final_accuracy=final_accuracy,
                top_parameter=top_summary,
                top_value=top_records[0]["top_pos"],
                top_path=top_path,
            )
        )

    for result in results:
        ablated_loss, ablated_accuracy = evaluate_skip_ablation(result.model, result.x)
        result.ablated_loss = ablated_loss
        result.ablated_accuracy = ablated_accuracy
        print(
            f"Skip ablation for {result.name}: "
            f"loss={ablated_loss:.6g} accuracy={ablated_accuracy:.2%}"
        )

    write_summary(output_dir / "summary.csv", results)
    write_weights_csv(output_dir / "learned_weights.csv", weight_records)
    write_combined_training_plot(output_dir / "training.png", variant_data)
    print(f"Wrote results to {output_dir}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=75)
    parser.add_argument("--seed", type=int, default=1342323420099)
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()

    run_experiment(output_dir=args.output_dir, epochs=args.epochs, seed=args.seed)


if __name__ == "__main__":
    main()
