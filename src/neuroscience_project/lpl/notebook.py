"""Small helpers for the notebooks under `notebooks/`: project root, tables and images.

The notebooks only call the package; nothing is computed in their cells. These helpers return
plain strings and PNG bytes, so the package does not depend on IPython.
"""

import io
import os
from collections.abc import Sequence
from pathlib import Path

from matplotlib.figure import Figure
from PIL import Image

from neuroscience_project.lpl.swap_results import Verdict

PROJECT_MARKER = "pyproject.toml"
NOTEBOOK_IMAGE_WIDTH = 1100
NOTEBOOK_FIGURE_DPI = 80
UNDEFINED = "undefined"
SUPPORTED = "supported"
FALSIFIED = "**FALSIFIED**"

Cell = str | float | int
Record = dict[str, str | float]


def find_project_root(start: Path) -> Path:
    """The nearest folder at or above `start` that holds pyproject.toml."""
    resolved = start.resolve()
    for folder in (resolved, *resolved.parents):
        if (folder / PROJECT_MARKER).is_file():
            return folder
    raise FileNotFoundError(f"no {PROJECT_MARKER} at or above {start}")


def enter_project_root() -> Path:
    """Make the project root the working directory, wherever Jupyter was started."""
    root = find_project_root(Path.cwd())
    os.chdir(root)
    return root


def format_cell(value: Cell, digits: int) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, int):
        return str(value)
    if value != value:
        return UNDEFINED
    return f"{value:.{digits}f}"


def markdown_table(header: Sequence[str], rows: Sequence[Sequence[Cell]], digits: int = 3) -> str:
    """A Markdown table; floats get `digits` decimals and NaN is written as undefined."""
    lines = [
        "| " + " | ".join(header) + " |",
        "|" + "---|" * len(header),
    ]
    for row in rows:
        cells = [format_cell(value, digits) for value in row]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def records_table(
    records: Sequence[Record], columns: Sequence[str] | None = None, digits: int = 3
) -> str:
    """Records with the same keys as a Markdown table, optionally a subset of the columns."""
    header = list(columns) if columns is not None else list(records[0])
    rows = [[record[name] for name in header] for record in records]
    return markdown_table(header, rows, digits)


def verdict_table(verdicts: Sequence[Verdict]) -> str:
    """One row per pre-registered criterion: its outcome and the measured values behind it."""
    rows = [
        [verdict.criterion, SUPPORTED if verdict.supported else FALSIFIED, verdict.detail]
        for verdict in verdicts
    ]
    return markdown_table(["criterion", "verdict", "measured"], rows)


def png_for_notebook(path: Path, max_width: int = NOTEBOOK_IMAGE_WIDTH) -> bytes:
    """A recorded PNG scaled down to `max_width`, so notebook outputs stay small."""
    with Image.open(path) as image:
        scale = min(1.0, max_width / image.width)
        size = (round(image.width * scale), round(image.height * scale))
        resized = image.convert("RGB").resize(size, Image.Resampling.LANCZOS)
    buffer = io.BytesIO()
    resized.save(buffer, format="PNG", optimize=True)
    return buffer.getvalue()


def figure_png(figure: Figure, dpi: int = NOTEBOOK_FIGURE_DPI) -> bytes:
    """A figure drawn in the notebook, as PNG bytes for IPython's `Image`."""
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", dpi=dpi, facecolor="white")
    return buffer.getvalue()
