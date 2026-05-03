import logging
from pathlib import Path

from .config import DEFAULT_PREFIX, DEFAULT_SUFFIX

logger = logging.getLogger(__name__)


def caption_exists(
    image_path: Path,
    prefix: str = DEFAULT_PREFIX,
    suffix: str = DEFAULT_SUFFIX,
) -> bool:
    """Check if a caption file already exists for the given image.

    Args:
        image_path: Path to image file
        prefix: String to prepend to filename
        suffix: String to append to filename

    Returns:
        True if caption file exists
    """
    output_path = _generate_caption_path(image_path, prefix, suffix)
    return output_path.exists()


def write_caption(
    image_path: Path,
    tags: list[str],
    prefix: str = DEFAULT_PREFIX,
    suffix: str = DEFAULT_SUFFIX,
    add_parent_name: bool = False,
) -> None:
    """Write tags to caption file.

    Args:
        image_path: Path to original image file
        tags: List of tags to write
        prefix: String to prepend to filename (default: ".tag/")
        suffix: String to append to filename (default: ".txt")
        add_parent_name: Add parent directory name to tags (default: False)

    Raises:
        OSError: If directory creation or file write fails
    """
    output_path = _generate_caption_path(image_path, prefix, suffix)
    output_dir = output_path.parent

    output_dir.mkdir(parents=True, exist_ok=True)

    if add_parent_name:
        parent_name = _extract_parent_name(image_path)
        tags = [parent_name] + tags

    content = ", ".join(tags)

    try:
        output_path.write_text(content, encoding="utf-8")
        logger.debug(f"Wrote caption to {output_path}")
    except Exception as e:
        logger.error(f"Failed to write caption to {output_path}: {e}")
        raise


def _generate_caption_path(image_path: Path, prefix: str, suffix: str) -> Path:
    """Generate output caption file path.

    Args:
        image_path: Path to image file
        prefix: String to prepend to filename (e.g., ".tag/")
        suffix: String to append to filename (e.g., ".txt")

    Returns:
        Path to output caption file
    """
    image_path = Path(image_path)
    image_dir = image_path.parent
    output_filename = prefix + image_path.name + suffix
    return image_dir / output_filename


def _extract_parent_name(image_path: Path) -> str:
    """Extract parent directory name from image path.

    Args:
        image_path: Path to image file

    Returns:
        Parent directory name
    """
    return Path(image_path).parent.name
