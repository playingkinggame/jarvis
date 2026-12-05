"""The screenshot: main display only, shrunk and JPEG-encoded in memory (never written to disk)."""
from __future__ import annotations

import io

from .core import Shot

MAX_SIDE = 1568      # Gemini reads this size well; bigger only costs time
QUALITY = 80


def is_blank(image) -> bool:
    """True when the picture is (nearly) one flat dark colour: a black screenshot, not a real desktop."""
    from PIL import ImageStat

    tiny = image.convert("L").resize((48, 27))
    stat = ImageStat.Stat(tiny)
    return stat.mean[0] < 14 and stat.stddev[0] < 3


def encode(image, max_side: int = MAX_SIDE, quality: int = QUALITY) -> Shot:
    """A PIL image -> Shot.  ``width``/``height`` stay the real screen size: boxes come back as fractions."""
    width, height = image.size
    blank = is_blank(image)
    img = image.convert("RGB")
    longest = max(width, height)
    if longest > max_side:
        scale = max_side / longest
        img = img.resize((max(1, round(width * scale)), max(1, round(height * scale))))
    buffer = io.BytesIO()
    img.save(buffer, format="JPEG", quality=quality, optimize=True)
    return Shot(buffer.getvalue(), width, height, blank)


class ScreenGrabber:
    """Grabs the primary monitor (the one the overlay covers)."""

    def capture(self) -> Shot:
        from PIL import ImageGrab   # imported late: only a running guide needs it

        return encode(ImageGrab.grab())
