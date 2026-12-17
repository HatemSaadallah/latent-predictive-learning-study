"""Build every slide asset for card r0019 into presentation/assets/.

Usage: uv run python -m neuroscience_project.slides.build_assets [--pdf PATH] [--out DIR]
"""

import argparse
import hashlib
import logging
from collections.abc import Callable
from pathlib import Path

from neuroscience_project.slides.paper_panels import PANELS, render_panel, write_panel_manifest
from neuroscience_project.slides.schematics_background import (
    draw_slowness,
    draw_swap_protocol,
    draw_ventral_stream,
)
from neuroscience_project.slides.schematics_equations import draw_equations
from neuroscience_project.slides.schematics_lpl import draw_lpl_rule
from neuroscience_project.slides.schematics_network import draw_layer_local, draw_lpl_mapping
from neuroscience_project.slides.schematics_plasticity import draw_hebbian_bcm, draw_ssl_collapse
from neuroscience_project.slides.schematics_talk import (
    draw_methods_pipeline,
    draw_swap_compact,
    draw_why_fail,
)
from neuroscience_project.slides.style import apply_style

log = logging.getLogger(__name__)

DEFAULT_PDF = Path("research/papers/halvagal-zenke-2023-sources/pdf/nature-neuroscience-2023.pdf")
DEFAULT_OUT = Path("presentation/assets")
# SHA-256 recorded in research/papers/halvagal-zenke-2023-sources/MANIFEST.sha256.
MANIFEST_PATH = Path("research/papers/halvagal-zenke-2023-sources/MANIFEST.sha256")
SCHEMATICS_DIR = "schematics"
PAPER_DIR = "paper"


def _draw_lpl_takeaways(out_dir: Path) -> list[Path]:
    return draw_lpl_rule(out_dir, failure_tags=True)


SCHEMATIC_BUILDERS: tuple[Callable[[Path], list[Path]], ...] = (
    draw_ventral_stream,
    draw_slowness,
    draw_swap_protocol,
    draw_hebbian_bcm,
    draw_ssl_collapse,
    draw_lpl_rule,
    draw_lpl_mapping,
    draw_layer_local,
    _draw_lpl_takeaways,
    draw_why_fail,
    draw_methods_pipeline,
    draw_swap_compact,
    draw_equations,
)


def verify_pdf_checksum(pdf_path: Path, manifest_path: Path) -> None:
    """Refuse to crop from a PDF whose SHA-256 differs from the stored manifest."""
    expected: str | None = None
    for line in manifest_path.read_text().splitlines():
        digest, _, name = line.partition("  ")
        if name.endswith(pdf_path.name):
            expected = digest
    if expected is None:
        raise ValueError(f"{pdf_path.name} is not listed in {manifest_path}")
    actual = hashlib.sha256(pdf_path.read_bytes()).hexdigest()
    if actual != expected:
        raise ValueError(f"checksum mismatch for {pdf_path}: {actual} != {expected}")


def build_schematics(out_dir: Path) -> list[Path]:
    apply_style()
    written: list[Path] = []
    for builder in SCHEMATIC_BUILDERS:
        written.extend(builder(out_dir))
    return written


def build_paper_panels(pdf_path: Path, out_dir: Path) -> list[Path]:
    written = [render_panel(pdf_path, panel, out_dir) for panel in PANELS]
    manifest_path = out_dir / "panels.json"
    write_panel_manifest(PANELS, manifest_path)
    written.append(manifest_path)
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", type=Path, default=DEFAULT_PDF)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    # \mathcal falls back to STIX glyphs; matplotlib logs that once per glyph.
    logging.getLogger("matplotlib.mathtext").setLevel(logging.ERROR)
    verify_pdf_checksum(args.pdf, MANIFEST_PATH)
    schematic_paths = build_schematics(args.out / SCHEMATICS_DIR)
    panel_paths = build_paper_panels(args.pdf, args.out / PAPER_DIR)
    for path in [*schematic_paths, *panel_paths]:
        print(path)
    log.info("wrote %d files", len(schematic_paths) + len(panel_paths))


if __name__ == "__main__":
    main()
