"""Read an orange curve and its shaded band off a rendered figure panel.

The axes are calibrated from the panel's own axis lines and tick marks, so the numbers can be
re-derived from the PNG alone. Values are sampled at the x positions the authors' notebook used.
"""

import argparse
import json
import math
from dataclasses import asdict, dataclass
from enum import StrEnum
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from PIL import Image

DARK_LEVEL = 90
TICK_SEARCH_PX = 14


class CurveColour(StrEnum):
    ORANGE = "orange"
    GRAY = "gray"


@dataclass
class PanelSpec:
    image: Path
    x_min_px: int
    x_max_px: int
    x_ticks: list[float]
    y_ticks: list[float]
    x_log: bool
    grid: list[float]
    colour: CurveColour = CurveColour.ORANGE
    ignore_above: float | None = None


@dataclass
class GridReading:
    x: float
    curve: float | None
    band_low: float | None
    band_high: float | None


def load_rgb(path: Path) -> NDArray[np.int16]:
    with Image.open(path) as image:
        rgb = image.convert("RGB")
        return np.asarray(rgb, dtype=np.int16)


def longest_dark_line(dark: NDArray[np.bool_], axis: int) -> int:
    run_lengths = dark.sum(axis=axis)
    return int(np.argmax(run_lengths))


def group_centres(indices: NDArray[np.intp]) -> list[float]:
    centres: list[float] = []
    group: list[int] = []
    for index in indices.tolist():
        if group and index != group[-1] + 1:
            centres.append(sum(group) / len(group))
            group = []
        group.append(index)
    if group:
        centres.append(sum(group) / len(group))
    return centres


def find_y_ticks(dark: NDArray[np.bool_], axis_col: int, axis_row: int) -> list[float]:
    # Only above the x-axis, so x tick labels below it are not mistaken for y ticks.
    strip = dark[: axis_row + 3, axis_col - TICK_SEARCH_PX : axis_col - 3]
    rows = np.flatnonzero(strip.all(axis=1))
    return group_centres(rows)


def find_x_ticks(dark: NDArray[np.bool_], axis_row: int, axis_col: int) -> list[float]:
    # Only right of the y-axis, so y tick labels level with the x-axis are not counted.
    strip = dark[axis_row + 3 : axis_row + TICK_SEARCH_PX, axis_col:]
    cols = np.flatnonzero(strip.all(axis=0)) + axis_col
    return group_centres(cols)


def linear_map(pixels: list[float], values: list[float]) -> tuple[float, float]:
    slope, intercept = np.polyfit(pixels, values, 1)
    return float(slope), float(intercept)


def orange_masks(rgb: NDArray[np.int16]) -> tuple[NDArray[np.bool_], NDArray[np.bool_]]:
    red = rgb[..., 0]
    green = rgb[..., 1]
    blue = rgb[..., 2]
    # The line colour is #EE7733; the band is the same colour at alpha 0.2 over white.
    strong = (red > 200) & (green > 80) & (green < 170) & (blue < 120)
    light = (red > 235) & (green > 170) & (green < 245) & (blue > 140) & (blue < 235)
    light &= (red - blue) > 15
    return strong, light


def gray_masks(rgb: NDArray[np.int16]) -> tuple[NDArray[np.bool_], NDArray[np.bool_]]:
    spread = rgb.max(axis=2) - rgb.min(axis=2)
    level = rgb.mean(axis=2)
    neutral = spread < 18
    # Mid-gray line ('gray' in matplotlib) and its light alpha band; black dashes are excluded.
    strong = neutral & (level > 95) & (level < 175)
    light = neutral & (level >= 175) & (level < 245)
    return strong, light


def curve_masks(
    rgb: NDArray[np.int16], colour: CurveColour
) -> tuple[NDArray[np.bool_], NDArray[np.bool_]]:
    if colour is CurveColour.GRAY:
        return gray_masks(rgb)
    return orange_masks(rgb)


def topmost_run_centre(rows: NDArray[np.intp]) -> float | None:
    if rows.size == 0:
        return None
    first_run_end = rows[0]
    for row in rows[1:].tolist():
        if row != first_run_end + 1:
            break
        first_run_end = row
    return (rows[0] + first_run_end) / 2


def read_panel(spec: PanelSpec) -> list[GridReading]:
    rgb = load_rgb(spec.image)[:, spec.x_min_px : spec.x_max_px]
    dark = rgb.max(axis=2) < DARK_LEVEL
    axis_col = longest_dark_line(dark, axis=0)
    axis_row = longest_dark_line(dark, axis=1)
    y_tick_px = find_y_ticks(dark, axis_col, axis_row)
    x_tick_px = find_x_ticks(dark, axis_row, axis_col)
    if len(y_tick_px) != len(spec.y_ticks) or len(x_tick_px) != len(spec.x_ticks):
        message = f"tick mismatch: y {y_tick_px} vs {spec.y_ticks}, x {x_tick_px} vs {spec.x_ticks}"
        raise ValueError(message)
    y_slope, y_icept = linear_map(y_tick_px, sorted(spec.y_ticks, reverse=True))
    x_values = [math.log10(v) for v in spec.x_ticks] if spec.x_log else spec.x_ticks
    x_slope, x_icept = linear_map(x_tick_px, x_values)
    strong, light = curve_masks(rgb, spec.colour)
    if spec.ignore_above is not None:
        # Blank out insets drawn above the data region (e.g. the schematic arrows in Fig. 2b).
        cutoff_row = math.ceil((spec.ignore_above - y_icept) / y_slope)
        strong[:cutoff_row] = False
        light[:cutoff_row] = False
    readings: list[GridReading] = []
    for grid_x in spec.grid:
        target = math.log10(grid_x) if spec.x_log else grid_x
        col = round((target - x_icept) / x_slope)
        readings.append(read_column(col, strong, light, axis_row, (y_slope, y_icept), grid_x))
    return readings


def read_column(
    col: int,
    strong: NDArray[np.bool_],
    light: NDArray[np.bool_],
    axis_row: int,
    y_map: tuple[float, float],
    grid_x: float,
) -> GridReading:
    y_slope, y_icept = y_map
    window = slice(col - 1, col + 2)
    strong_rows = np.flatnonzero(strong[:axis_row, window].any(axis=1))
    coloured = (strong | light)[:axis_row, window].any(axis=1)
    centre = topmost_run_centre(strong_rows)
    if centre is None:
        return GridReading(x=grid_x, curve=None, band_low=None, band_high=None)
    top_row, bottom_row = band_extent(coloured, round(centre))
    curve = y_slope * centre + y_icept
    band_high = y_slope * top_row + y_icept
    band_low = y_slope * bottom_row + y_icept
    return GridReading(x=grid_x, curve=curve, band_low=band_low, band_high=band_high)


def band_extent(coloured: NDArray[np.bool_], centre_row: int, max_gap: int = 2) -> tuple[int, int]:
    # Grow from the curve outwards so other orange marks (e.g. the legend line) are ignored.
    top = centre_row
    gap = 0
    while top > 0 and gap <= max_gap:
        top -= 1
        gap = 0 if coloured[top] else gap + 1
    bottom = centre_row
    gap = 0
    while bottom < coloured.size - 1 and gap <= max_gap:
        bottom += 1
        gap = 0 if coloured[bottom] else gap + 1
    return top + max_gap + 1, bottom - max_gap - 1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--x-range", type=int, nargs=2, required=True, metavar=("MIN", "MAX"))
    parser.add_argument("--x-ticks", type=float, nargs="+", required=True)
    parser.add_argument("--y-ticks", type=float, nargs="+", required=True)
    parser.add_argument("--x-log", action="store_true")
    parser.add_argument(
        "--grid",
        required=True,
        help="KIND:START:STOP:N with KIND logspace or linspace, as torch.logspace/linspace",
    )
    parser.add_argument("--colour", type=CurveColour, default=CurveColour.ORANGE)
    parser.add_argument("--ignore-above", type=float, default=None)
    return parser.parse_args()


def notebook_grid(grid: str) -> list[float]:
    kind, start_text, stop_text, count_text = grid.split(":")
    start = float(start_text)
    stop = float(stop_text)
    count = int(count_text)
    steps = [start + (stop - start) * i / (count - 1) for i in range(count)]
    if kind == "logspace":
        return [10**step for step in steps]
    if kind == "linspace":
        return steps
    raise ValueError(f"unknown grid kind {kind!r}")


def main() -> None:
    args = parse_args()
    spec = PanelSpec(
        image=args.image,
        x_min_px=args.x_range[0],
        x_max_px=args.x_range[1],
        x_ticks=args.x_ticks,
        y_ticks=args.y_ticks,
        x_log=args.x_log,
        grid=notebook_grid(args.grid),
        colour=args.colour,
        ignore_above=args.ignore_above,
    )
    readings = read_panel(spec)
    print(json.dumps([asdict(reading) for reading in readings], indent=1))


if __name__ == "__main__":
    main()
