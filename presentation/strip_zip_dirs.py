"""Rewrite a .pptx without its folder entries (pptxgenjs writes them; cloud viewers choke)."""

import sys
import zipfile
from pathlib import Path

deck = Path(sys.argv[1])
staged = deck.with_suffix(".tmp")
with zipfile.ZipFile(deck) as source, zipfile.ZipFile(staged, "w", zipfile.ZIP_DEFLATED) as target:
    for item in source.infolist():
        if not item.filename.endswith("/"):
            target.writestr(item, source.read(item.filename))
staged.replace(deck)
