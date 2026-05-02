import logging
from pathlib import Path
from typing import Iterator

from .config import IMAGE_EXTENSIONS

logger = logging.getLogger(__name__)


def scan_images(root_dir: Path) -> Iterator[Path]:
    """Recursively scan for image files in directory.

    Args:
        root_dir: Root directory to scan

    Yields:
        Absolute paths to image files
    """
    root_dir = Path(root_dir)

    if not root_dir.is_dir():
        logger.warning(f"Directory does not exist: {root_dir}")
        return

    for item in root_dir.rglob("*"):
        if item.is_file() and item.suffix.lower() in IMAGE_EXTENSIONS:
            yield item
