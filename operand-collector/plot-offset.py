#!/usr/bin/env python3
"""Plot the hardware and simulator CSVs produced by replay.sh."""
import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


PANELS = (
    ("FFMA · offset 1", "Loop iterations (64 FFMAs each)"),
    ("FFMA · offset 16", "Loop iterations (64 FFMAs each)"),
    ("FFMA · offset 64", "Loop iterations (64 FFMAs each)"),
)


def load_panel(rows, x_column, source):
    if not rows:
        raise ValueError(f"No data in {source}")
    hardware = {}
    series = {}
    for row in rows:
        x = int(row[x_column])
        time_us = float(row["hardware_median_us"])
        if x in hardware and hardware[x] != time_us:
            raise ValueError(f"Inconsistent hardware median at {x} in {source}")
        hardware[x] = time_us
        key = (row["collector"], int(row["subcore"]), int(row["register_banks"]))
        points = series.setdefault(key, {})
        if x in points:
            raise ValueError(f"Duplicate point for {key} at {x} in {source}")
        points[x] = (float(row["sim_us"]), float(row["signed_error_pct"]),
                     int(row["sim_cycles"]))
    if any(points.keys() != hardware.keys() for points in series.values()):
        raise ValueError(f"Incomplete simulator series in {source}")
    return hardware, series


def read_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def plot_device(directory, output, plotted):
    ffma = read_rows(directory / "ffma-results.csv")
    devices = {row["device"] for row in ffma}
    if len(devices) != 1 or not devices <= {"H100", "H200"}:
        raise ValueError(f"Expected results for one device in {directory}")
    device = devices.pop()
    if device in plotted:
        raise ValueError(f"More than one replay supplied for {device}")

    panels = [
        load_panel([row for row in ffma if row["layout"] == layout],
                   "repeats", f"{directory}/ffma-results.csv ({layout})")
        for layout in ("o1", "o16", "o64")
    ]
    modes = sorted(panels[0][1])
    if any(sorted(series) != modes for _, series in panels):
        raise ValueError(f"Simulator configurations differ between panels in {directory}")
    colors = dict(zip(modes, plt.get_cmap("tab10").colors, strict=False))
    for metric, title, ylabel in (
        ("runtime", "Kernel runtime", "Runtime (µs)"),
        ("error", "Simulator error against hardware", "Signed error (%)"),
        ("cycles", "Simulator cycles (hardware cycles not measured)", "Simulator cycles"),
    ):
        fig, axes = plt.subplots(1, 3, figsize=(13.5, 5))
        fig.suptitle(f"{device} · {title}", x=0.07, ha="left", fontsize=16)
        for ax, (panel_title, xlabel), (hardware, series) in zip(axes, PANELS, panels):
            x = sorted(hardware)
            ax.set(title=panel_title, xlabel=xlabel, ylabel=ylabel)
            ax.grid(axis="y", alpha=0.22)
            if metric == "runtime":
                ax.plot(x, [hardware[value] for value in x], color="black", marker="o",
                        linewidth=2, label="Hardware", zorder=4)
            elif metric == "error":
                ax.axhline(0, color="0.35", linewidth=1)
            for key, points in sorted(series.items()):
                model, subcore, banks = key
                label = f"{model.title()} · sub-core {'on' if subcore else 'off'} · {banks} banks"
                index = {"runtime": 0, "error": 1, "cycles": 2}[metric]
                ax.plot(x, [points[value][index] for value in x],
                        color=colors[key], marker=".", linewidth=1.6, label=label)
            ax.ticklabel_format(axis="x", style="plain", useOffset=False)
            if len(x) <= 7:
                ax.set_xticks(x)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=9)
        fig.tight_layout(rect=(0.02, 0.18, 0.99, 0.93))
        for extension in ("png", "pdf"):
            fig.savefig(output / f"{device.lower()}-{metric}.{extension}", dpi=180)
        plt.close(fig)
    plotted.add(device)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replays", nargs="+", type=Path, help="directories from replay.sh")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    plotted = set()
    for replay in args.replays:
        plot_device(replay, args.output, plotted)


if __name__ == "__main__":
    main()
