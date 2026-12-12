import os
import sys
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

CJK_FONT_CANDIDATES = [
    "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/google-noto-cjk/NotoSansCJK-Regular.ttc",
    "C:/Windows/Fonts/malgun.ttf",
]


@pytest.fixture(scope="session")
def qapp():
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    yield app


@pytest.fixture(scope="session")
def cjk_font_path():
    for p in CJK_FONT_CANDIDATES:
        if Path(p).exists():
            return p
    pytest.skip("no CJK font available to render test images")


def render_chat(lines, font_path, size=18, width=560, line_h=30):
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont

    font = ImageFont.truetype(font_path, size)
    img = Image.new("RGB", (width, line_h * len(lines) + 12), (20, 22, 28))
    d = ImageDraw.Draw(img)
    for i, line in enumerate(lines):
        d.text((8, 6 + line_h * i), line, font=font, fill=(235, 235, 210))
    return np.asarray(img)
