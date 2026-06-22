from __future__ import annotations

import argparse
import contextlib
import csv
import io
from itertools import product
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn as nn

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


class XORSimpleModel(nn.Module):
    def __init__(self):
        super().__init__()

        # MLP path: 2 inputs -> 2 hidden -> 1 output
        self.mlp_hidden = nn.Linear(2, 2)
        self.mlp_out = nn.Linear(2, 1)

        # Skip path: 2 inputs -> 1 output (no activation, direct connection)
        self.skip = nn.Linear(2, 1, bias=False)

    def forward(self, x):
        # MLP path with tanh activation
        h = torch.tanh(self.mlp_hidden(x))
        mlp_out = self.mlp_out(h)

        # Skip path (linear, no activation)
        skip_out = self.skip(x)

        # Combine: sigmoid(mlp_out + skip_out)
        combined = mlp_out + skip_out
        logits = torch.sigmoid(combined)
        return logits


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
            "legend.fontsize": 7,
            "axes.linewidth": 0.8,
            "grid.linewidth": 0.5,
            "lines.linewidth": 1.5,
            "figure.dpi": 150,
            "savefig.dpi": 300,
        },
    )


def _element_label(name: str, element_idx: tuple[int, ...]) -> str:
    idx = ",".join(str(i) for i in element_idx)
    return f"{name}[{idx}]"


def _find_parameter_state(semiring, parameter):
    for node, state in semiring.node_states.items():
        if type(node).__name__ == "AccumulateGrad" and getattr(node, "variable", None) is parameter:
            return state

    raise RuntimeError("Parameter state not found")


def _top_pos_by_parameter_element(loss, model: XORSimpleModel) -> dict[str, float]:
    # Semiflow currently prints debug traversal details; keep epoch output readable.
    with contextlib.redirect_stdout(io.StringIO()):
        semiring = sf.run(loss, semiring=sf.MaxProductSemiring())

    values = {}
    for name, parameter in model.named_parameters():
        state = _find_parameter_state(semiring, parameter)
        top_pos = state["top_pos"].detach().cpu()

        if top_pos.ndim == 0:
            values[name] = float(top_pos.item())
            continue

        for element_idx in product(*[range(size) for size in top_pos.shape]):
            values[_element_label(name, element_idx)] = float(top_pos[element_idx].item())

    return values


def _write_csv(output_path: Path, rows: list[tuple[int, str, float]]) -> None:
    with output_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(["epoch", "parameter_element", "top_pos"])
        writer.writerows(rows)


def _write_accuracy_csv(output_path: Path, rows: list[tuple[int, float]]) -> None:
    with output_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(["epoch", "accuracy"])
        writer.writerows(rows)


def _labels_by_group(history: dict[str, list[float]]) -> dict[str, list[str]]:
    return {
        "mlp_hidden.weight": sorted(label for label in history if label.startswith("mlp_hidden.weight")),
        "mlp_hidden.bias": sorted(label for label in history if label.startswith("mlp_hidden.bias")),
        "mlp_out": sorted(label for label in history if label.startswith("mlp_out.")),
        "skip": sorted(label for label in history if label.startswith("skip.")),
    }


def _group_colors(groups: dict[str, list[str]]) -> dict[str, tuple[float, float, float]]:
    palettes = {
        "mlp_hidden.weight": "Blues",
        "mlp_hidden.bias": "Purples",
        "mlp_out": "Greens",
        "skip": "Reds",
    }
    colors = {}
    for group_name, labels in groups.items():
        if not labels:
            continue
        palette = sns.color_palette(palettes[group_name], n_colors=len(labels) + 2)[2:]
        for label, color in zip(labels, palette, strict=True):
            colors[label] = color
    return colors


def _plot_top_pos(
    output_path: Path,
    variant_name: str,
    history: dict[str, list[float]],
    accuracies: list[float],
) -> None:
    _set_icml_style()
    groups = _labels_by_group(history)
    colors = _group_colors(groups)
    line_widths = {
        "mlp_hidden.weight": 1.6,
        "mlp_hidden.bias": 1.6,
        "mlp_out": 1.6,
        "skip": 1.1,
    }
    label_to_width = {
        label: line_widths[group_name]
        for group_name, labels in groups.items()
        for label in labels
    }

    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    for label, values in history.items():
        epochs = list(range(1, len(values) + 1))
        sns.lineplot(
            x=epochs,
            y=values,
            ax=ax,
            label=label,
            color=colors.get(label),
            linewidth=label_to_width.get(label, 1.2),
        )

    y_scale = max((max(values) for values in history.values() if values), default=1.0)
    if y_scale <= 0:
        y_scale = 1.0

    ax.set_ylim(0, y_scale)
    ax.grid(True, axis="y", alpha=0.3)
    ax2 = ax.twinx()
    ax2.set_ylim(0, 1)
    ax2.set_ylabel("Accuracy")
    ax2.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax2.set_yticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax2.grid(False)

    if accuracies:
        accuracy_epochs = list(range(1, len(accuracies) + 1))
        sns.lineplot(
            x=accuracy_epochs,
            y=accuracies,
            ax=ax2,
            label="accuracy",
            color="black",
            linestyle="--",
            linewidth=1.8,
        )

    lines, labels = ax.get_legend_handles_labels()
    accuracy_lines, accuracy_labels = ax2.get_legend_handles_labels()
    ax.legend(
        lines + accuracy_lines,
        labels + accuracy_labels,
        fontsize=6,
        ncol=3,
        frameon=True,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.18),
    )
    if ax2.get_legend() is not None:
        ax2.get_legend().remove()

    ax.set_xlabel("Epoch")
    ax.set_ylabel("top_pos value")
    ax.set_title(f"XOR max-product top_pos by parameter element: {variant_name}")
    sns.despine(ax=ax, right=False)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def train_variant(
    variant_name: str,
    x: torch.Tensor,
    output_dir: Path,
    epochs: int,
    seed: int,
) -> None:
    torch.manual_seed(seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    model = XORSimpleModel()
    criterion = nn.BCELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.05)

    history: dict[str, list[float]] = {}
    rows: list[tuple[int, str, float]] = []
    accuracy_rows: list[tuple[int, float]] = []
    accuracies: list[float] = []

    for epoch in range(epochs):
        model.train()

        # Measure current model before the update for this epoch.
        output = model(x)
        loss = criterion(output, Y)
        with torch.no_grad():
            epoch_labels = (output > 0.5).float()
            accuracy = float((epoch_labels == Y).float().mean().item())
        accuracies.append(accuracy)
        accuracy_rows.append((epoch + 1, accuracy))

        epoch_values = _top_pos_by_parameter_element(loss, model)

        for label, value in epoch_values.items():
            history.setdefault(label, []).append(value)
            rows.append((epoch + 1, label, value))

        optimizer.zero_grad()
        output = model(x)
        loss = criterion(output, Y)
        loss.backward()
        optimizer.step()

    csv_path = output_dir / "top_pos_by_parameter_element.csv"
    accuracy_csv_path = output_dir / "accuracy_by_epoch.csv"
    plot_path = output_dir / "top_pos_by_parameter_element.png"
    _write_csv(csv_path, rows)
    _write_accuracy_csv(accuracy_csv_path, accuracy_rows)
    _plot_top_pos(plot_path, variant_name, history, accuracies)

    model.eval()
    with torch.no_grad():
        final_pred = model(x)
        final_labels = (final_pred > 0.5).float()
        final_accuracy = float((final_labels == Y).float().mean().item())

    print(f"{variant_name}: final accuracy: {final_accuracy:.2%}")

    saved_skip = model.skip.weight.detach().clone()
    with torch.no_grad():
        model.skip.weight.zero_()
        no_skip_pred = model(x)
        no_skip_labels = (no_skip_pred > 0.5).float()
        no_skip_accuracy = (no_skip_labels == Y).float().mean()
        model.skip.weight.copy_(saved_skip)

    print(f"{variant_name}: accuracy without skip: {float(no_skip_accuracy.item()):.2%}")


def train_and_plot_top_pos(
    output_dir: str | Path | None = None,
    epochs: int = 500,
    seed: int = 1342323420099,
) -> None:
    output_dir = Path(output_dir) if output_dir is not None else RESULT_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    for variant_name, x in XOR_VARIANTS:
        train_variant(
            variant_name=variant_name,
            x=x,
            output_dir=output_dir / variant_name,
            epochs=epochs,
            seed=seed,
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=125)
    parser.add_argument("--seed", type=int, default=1342323420099)
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()

    train_and_plot_top_pos(output_dir=args.output_dir, epochs=args.epochs, seed=args.seed)


if __name__ == "__main__":
    main()
