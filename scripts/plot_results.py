"""Plot a dataset, the trained model's predictions, and the loss curves.

usage: python scripts/plot_results.py NAME
reads data/NAME.csv, results/NAME_grid.csv, results/NAME_history.csv
writes docs/images/NAME.png
"""
import csv
import math
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def read_csv(path):
    with open(path, newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = [[float(v) for v in row] for row in reader if row]
    return header, rows


def column(rows, i):
    return [r[i] for r in rows]


def class_of(row, first_target, num_targets):
    if num_targets == 1:
        return int(row[first_target] >= 0.5)
    targets = row[first_target:first_target + num_targets]
    return targets.index(max(targets))


def plot_predictions(ax, header, data, grid_header, grid):
    num_inputs = sum(1 for h in header if h.startswith("x"))
    num_targets = len(header) - num_inputs

    if num_inputs == 1:
        ax.scatter(column(data, 0), column(data, 1), s=6, alpha=0.4, label="data")
        ax.plot(column(grid, 0), column(grid, 1), color="black", linewidth=2, label="model")
        ax.legend()
        ax.set_xlabel("x0")
        ax.set_ylabel("y0")
        return

    side = int(round(math.sqrt(len(grid))))
    xs = sorted(set(column(grid, 0)))
    ys = sorted(set(column(grid, 1)))
    predicted = [[class_of(grid[r * side + c], 2, len(grid_header) - 2) for c in range(side)]
                 for r in range(side)]
    num_classes = max(2, num_targets)
    ax.contourf(xs, ys, predicted, levels=[k - 0.5 for k in range(num_classes + 1)],
                cmap="coolwarm" if num_classes == 2 else "viridis", alpha=0.35)

    labels = [class_of(r, num_inputs, num_targets) for r in data]
    ax.scatter(column(data, 0), column(data, 1), c=labels, s=8, edgecolors="none",
               cmap="coolwarm" if num_classes == 2 else "viridis")
    ax.set_xlabel("x0")
    ax.set_ylabel("x1")


def plot_history(ax, history):
    epochs = column(history, 0)
    ax.plot(epochs, column(history, 1), label="train loss")
    val = column(history, 3)
    if not all(math.isnan(v) for v in val):
        ax.plot(epochs, val, label="validation loss")
    ax.set_yscale("log")
    ax.set_xlabel("epoch")
    ax.set_ylabel("loss")
    ax.legend()


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    name = sys.argv[1]
    header, data = read_csv(f"data/{name}.csv")
    grid_header, grid = read_csv(f"results/{name}_grid.csv")
    _, history = read_csv(f"results/{name}_history.csv")

    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.5))
    plot_predictions(left, header, data, grid_header, grid)
    left.set_title(f"{name}: data and model predictions")
    plot_history(right, history)
    right.set_title(f"{name}: loss per epoch")
    fig.tight_layout()

    os.makedirs("docs/images", exist_ok=True)
    out = f"docs/images/{name}.png"
    fig.savefig(out, dpi=110)
    print(out)


if __name__ == "__main__":
    main()
