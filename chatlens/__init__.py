"""ChatLens: OCR + translate a screen region (game chat)."""

__version__ = "0.1.0"

import os as _os

# Worker threads of the OpenMP runtimes used by CTranslate2/OpenCV busy-wait for new work by
# default, which shows up as constant CPU use. ChatLens works in short bursts, so let them sleep.
# Set before those libraries load; the user's own environment wins.
_os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
_os.environ.setdefault("KMP_BLOCKTIME", "0")
