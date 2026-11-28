"""Crop the chosen paper panels from the stored Nature Neuroscience PDF, with their citations."""

import json
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path

PANEL_DPI = 300
PAPER_CITATION = (
    "Halvagal, M. S. & Zenke, F. (2023). The combination of Hebbian and predictive plasticity "
    "learns invariant object representations in deep sensory networks. Nat. Neurosci. 26, "
    "1906-1915. doi:10.1038/s41593-023-01460-y"
)
PAPER_LICENCE = "CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/); cropped, not altered"
SLIDE_CREDIT_PREFIX = "Halvagal & Zenke 2023, Nat. Neurosci."


@dataclass(frozen=True)
class PanelCrop:
    """One crop of the article PDF.

    `box` is (left, top, right, bottom) as fractions of the page width and height, so the
    crop does not depend on the render resolution. `page` is 1-based, as in `pdfinfo`.
    """

    stem: str
    page: int
    box: tuple[float, float, float, float]
    figure_label: str
    slide: str
    message: str

    @property
    def slide_credit(self) -> str:
        """The short credit line to print on the slide under the panel."""
        return f"{SLIDE_CREDIT_PREFIX}, {self.figure_label} (CC BY 4.0)"


PANELS: tuple[PanelCrop, ...] = (
    PanelCrop(
        "paper_fig2abc_single_neuron",
        3,
        (0.19, 0.062, 0.815, 0.186),
        "Fig. 2a-c",
        "8",
        "Single neuron: LPL stays selective to the slow feature at every noise level, Pred. off "
        "and Oja switch to the fast one, Hebb. off collapses.",
    ),
    PanelCrop(
        "paper_edfig9b_cifar10_readout_by_layer",
        25,
        (0.47, 0.056, 0.855, 0.231),
        "Extended Data Fig. 9b",
        "9",
        "CIFAR-10, layer-local: linear readout accuracy at each layer for each learning-rule "
        "variant.",
    ),
    PanelCrop(
        "paper_table1_readout",
        5,
        (0.055, 0.056, 0.5, 0.195),
        "Table 1",
        "9",
        "Linear readout accuracy (%) on STL-10 and CIFAR-10, layer-local and end-to-end.",
    ),
    PanelCrop(
        "paper_edfig9_cifar10_full",
        25,
        (0.155, 0.056, 0.855, 0.4195),
        "Extended Data Fig. 9a-d",
        "15 (and 9 backup)",
        "CIFAR-10: final-layer readout (a), readout by layer (b), dimensionality (c) and mean "
        "activity by layer (d) for each variant; the paper's values to set next to my "
        "collapse diagnostics.",
    ),
    PanelCrop(
        "paper_fig4_swap",
        6,
        (0.13, 0.066, 0.875, 0.4585),
        "Fig. 4a-c",
        "10",
        "Swap experiment: model (top) vs monkey IT data (bottom), after Li & DiCarlo 2008.",
    ),
    PanelCrop(
        "paper_fig6a_stdp",
        8,
        (0.06, 0.065, 0.287, 0.191),
        "Fig. 6a",
        "11",
        "Spiking LPL reproduces an STDP window.",
    ),
    PanelCrop(
        "paper_fig5_snn",
        7,
        (0.06, 0.062, 0.95, 0.452),
        "Fig. 5a-h",
        "11 (backup)",
        "Spiking network with inhibitory plasticity; Hebb. off collapses activity.",
    ),
    PanelCrop(
        "paper_edfig8ab_noise",
        24,
        (0.245, 0.056, 0.775, 0.1865),
        "Extended Data Fig. 8a-b",
        "B1",
        "Single neuron with noisy cluster transitions: selective while crossover p < 0.5.",
    ),
)


def _page_size_points(pdf_path: Path, page: int) -> tuple[float, float]:
    """Read the page size in PostScript points from `pdfinfo`."""
    pdfinfo = subprocess.run(
        ["pdfinfo", "-f", str(page), "-l", str(page), str(pdf_path)],
        check=True,
        capture_output=True,
        text=True,
    )
    for line in pdfinfo.stdout.splitlines():
        if line.startswith(f"Page {page:>4} size:") or line.startswith("Page size:"):
            fields = line.split("size:")[1].split()
            return float(fields[0]), float(fields[2])
    raise ValueError(f"pdfinfo printed no size for page {page} of {pdf_path}")


def crop_pixels(
    box: tuple[float, float, float, float], page_points: tuple[float, float], dpi: int
) -> tuple[int, int, int, int]:
    """Convert a fractional box to pdftoppm's (x, y, width, height) in pixels at `dpi`."""
    page_width_px = page_points[0] / 72 * dpi
    page_height_px = page_points[1] / 72 * dpi
    left, top, right, bottom = box
    x_px = round(left * page_width_px)
    y_px = round(top * page_height_px)
    width_px = round((right - left) * page_width_px)
    height_px = round((bottom - top) * page_height_px)
    return x_px, y_px, width_px, height_px


def render_panel(pdf_path: Path, panel: PanelCrop, out_dir: Path) -> Path:
    """Render one panel to `<out_dir>/<stem>.png`."""
    page_points = _page_size_points(pdf_path, panel.page)
    x_px, y_px, width_px, height_px = crop_pixels(panel.box, page_points, PANEL_DPI)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_base = out_dir / panel.stem
    command = [
        "pdftoppm", "-png", "-singlefile", "-r", str(PANEL_DPI),
        "-f", str(panel.page), "-l", str(panel.page),
        "-x", str(x_px), "-y", str(y_px), "-W", str(width_px), "-H", str(height_px),
        str(pdf_path), str(out_base),
    ]  # fmt: skip
    subprocess.run(command, check=True)
    return out_base.with_suffix(".png")


def write_panel_manifest(panels: tuple[PanelCrop, ...], out_path: Path) -> None:
    """Record every crop with its source page, box, slide and citation."""
    entries = []
    for panel in panels:
        entry = asdict(panel)
        entry["file"] = f"{panel.stem}.png"
        entry["slide_credit"] = panel.slide_credit
        entries.append(entry)
    manifest = {
        "source": PAPER_CITATION,
        "licence": PAPER_LICENCE,
        "dpi": PANEL_DPI,
        "panels": entries,
    }
    out_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
