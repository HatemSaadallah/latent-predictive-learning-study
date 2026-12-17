from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from matplotlib import image as mpimg

from neuroscience_project.slides.build_assets import DEFAULT_PDF, MANIFEST_PATH, verify_pdf_checksum
from neuroscience_project.slides.paper_panels import PANELS, PanelCrop, crop_pixels, render_panel
from neuroscience_project.slides.schematics_equations import EQUATIONS, Equation, draw_equation
from neuroscience_project.slides.schematics_lpl import draw_lpl_rule
from neuroscience_project.slides.schematics_talk import (
    draw_methods_pipeline,
    draw_swap_compact,
    draw_why_fail,
)
from neuroscience_project.slides.style import apply_style

INK_THRESHOLD = 200 / 255
EDGE_PIXELS = 4
# The crop pads 0.06 in at 200 dpi (12 px); allow for antialiasing.
EQUATION_MAX_MARGIN = 30
needs_paper_pdf = pytest.mark.skipif(not DEFAULT_PDF.exists(), reason="paper PDF not downloaded")


def test_crop_pixels_scales_page_fractions_to_the_render_dpi() -> None:
    x_px, y_px, width_px, height_px = crop_pixels((0.5, 0.25, 1.0, 0.75), (72.0, 144.0), 100)
    assert (x_px, y_px, width_px, height_px) == (50, 50, 50, 100)


def test_every_panel_box_is_ordered_and_inside_the_page() -> None:
    for panel in PANELS:
        left, top, right, bottom = panel.box
        assert 0 <= left < right <= 1, panel.stem
        assert 0 <= top < bottom <= 1, panel.stem


def test_every_panel_credit_names_the_figure_and_licence() -> None:
    for panel in PANELS:
        assert panel.figure_label in panel.slide_credit
        assert "CC BY 4.0" in panel.slide_credit


def test_panel_stems_are_unique() -> None:
    stems = [panel.stem for panel in PANELS]
    assert len(stems) == len(set(stems))


def test_checksum_check_rejects_a_changed_pdf(tmp_path: Path) -> None:
    pdf_path = tmp_path / "paper.pdf"
    pdf_path.write_bytes(b"not the paper")
    manifest_path = tmp_path / "MANIFEST.sha256"
    manifest_path.write_text(f"{'0' * 64}  some/dir/{pdf_path.name}\n")
    with pytest.raises(ValueError, match="checksum mismatch"):
        verify_pdf_checksum(pdf_path, manifest_path)


def test_lpl_rule_schematic_is_written_as_svg_and_png(tmp_path: Path) -> None:
    apply_style()
    written = draw_lpl_rule(tmp_path)
    assert sorted(path.suffix for path in written) == [".png", ".svg"]
    assert all(path.stat().st_size > 0 for path in written)


@pytest.mark.parametrize("draw", [draw_why_fail, draw_methods_pipeline, draw_swap_compact])
def test_talk_schematic_is_written_as_svg_and_png(
    draw: Callable[[Path], list[Path]], tmp_path: Path
) -> None:
    apply_style()
    written = draw(tmp_path)
    assert sorted(path.suffix for path in written) == [".png", ".svg"]


@pytest.mark.parametrize("equation", EQUATIONS, ids=lambda equation: equation.stem)
def test_equation_image_is_cropped_to_its_ink(equation: Equation, tmp_path: Path) -> None:
    apply_style()
    png = next(path for path in draw_equation(equation, tmp_path) if path.suffix == ".png")
    pixels = mpimg.imread(png)[..., :3]
    # Cropped: no column of the image is entirely blank margin more than the padding wide.
    ink_columns = np.flatnonzero((pixels < INK_THRESHOLD).any(axis=(0, 2)))
    assert ink_columns[0] < EQUATION_MAX_MARGIN
    assert pixels.shape[1] - ink_columns[-1] < EQUATION_MAX_MARGIN


@needs_paper_pdf
def test_stored_paper_pdf_matches_its_checksum() -> None:
    verify_pdf_checksum(DEFAULT_PDF, MANIFEST_PATH)


@needs_paper_pdf
@pytest.mark.parametrize("panel", PANELS, ids=[panel.stem for panel in PANELS])
def test_panel_crop_does_not_cut_through_ink(panel: PanelCrop, tmp_path: Path) -> None:
    png_path = render_panel(DEFAULT_PDF, panel, tmp_path)
    grey = np.asarray(mpimg.imread(png_path))[..., :3].mean(axis=-1)
    inked = grey < INK_THRESHOLD
    edges = {
        "top": inked[:EDGE_PIXELS].any(),
        "bottom": inked[-EDGE_PIXELS:].any(),
        "left": inked[:, :EDGE_PIXELS].any(),
        "right": inked[:, -EDGE_PIXELS:].any(),
    }
    assert not any(edges.values()), f"{panel.stem} has ink on its edge: {edges}"
