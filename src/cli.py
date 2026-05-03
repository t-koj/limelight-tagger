import argparse
import logging
import sys
from pathlib import Path

from tqdm import tqdm

from .caption import caption_exists, write_caption
from .config import DEFAULT_BATCH_SIZE, DEFAULT_PREFIX, DEFAULT_SUFFIX
from .model.manager import ModelManager
from .model.tagger import ImageTagger
from .scanner import scan_images

logger = logging.getLogger(__name__)


def main(argv: list[str] | None = None) -> int:
    """Main CLI entry point.

    Args:
        argv: Command line arguments (default: sys.argv[1:])

    Returns:
        Exit code (0 for success, 1 for input error, 2 for model error)
    """
    args = _parse_args(argv)
    _setup_logging(args.debug)

    try:
        _validate_args(args)
    except ValueError as e:
        logger.error(f"Invalid input: {e}")
        return 1

    try:
        return _run_pipeline(args)
    except RuntimeError as e:
        if "model" in str(e).lower():
            logger.error(f"Model error: {e}")
            return 2
        raise


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Infer and save tags for image files using WD EVA02-large-tagger-v3",
    )
    parser.add_argument("input_dir", type=str, help="Directory containing images")
    parser.add_argument(
        "--prefix",
        type=str,
        default=DEFAULT_PREFIX,
        help=f"Caption filename prefix (default: {DEFAULT_PREFIX})",
    )
    parser.add_argument(
        "--suffix",
        type=str,
        default=DEFAULT_SUFFIX,
        help=f"Caption filename extension (default: {DEFAULT_SUFFIX})",
    )
    parser.add_argument(
        "--add-parent-name",
        action="store_true",
        help="Add parent directory name as a tag",
    )
    parser.add_argument(
        "--update",
        action="store_true",
        help="Process all images including those with existing captions",
    )
    parser.add_argument(
        "--batch",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help=f"Batch size for inference (default: {DEFAULT_BATCH_SIZE})",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable debug logging",
    )

    return parser.parse_args(argv)


def _iter_batches(items: list, size: int):
    """Yield successive batches from list."""
    for i in range(0, len(items), size):
        yield items[i : i + size]


def _setup_logging(debug: bool = False) -> None:
    """Configure logging."""
    level = logging.DEBUG if debug else logging.INFO
    logging.basicConfig(
        level=level,
        format="[%(levelname)s] [%(name)s] %(message)s",
        stream=sys.stderr,
    )


def _validate_args(args: argparse.Namespace) -> None:
    """Validate command line arguments."""
    input_dir = Path(args.input_dir)
    if not input_dir.exists():
        raise ValueError(f"Input directory does not exist: {input_dir}")
    if not input_dir.is_dir():
        raise ValueError(f"Input path is not a directory: {input_dir}")


def _run_pipeline(args: argparse.Namespace) -> int:
    """Run the main processing pipeline."""
    input_dir = Path(args.input_dir)

    logger.info(f"Initializing model...")
    model_manager = ModelManager()
    model_manager.ensure_model_loaded()

    tagger = ImageTagger(
        model_path=model_manager.get_model_path(),
        tags_path=model_manager.get_tags_path(),
    )

    logger.info(f"Scanning images in {input_dir}...")
    image_paths = sorted(scan_images(input_dir))

    if not image_paths:
        logger.info("No images found.")
        return 0

    logger.info(f"Found {len(image_paths)} image(s). Processing...")

    images_to_process = []
    skipped_before = 0

    for image_path in image_paths:
        if not args.update and caption_exists(image_path, args.prefix, args.suffix):
            skipped_before += 1
            logger.debug(f"Skipped (caption exists): {image_path}")
        else:
            images_to_process.append(image_path)

    if not images_to_process:
        logger.info(f"Completed: 0 processed, {skipped_before} skipped, 0 failed")
        return 0

    processed = 0
    failed = 0

    with tqdm(total=len(images_to_process), desc="Processing images") as progress:
        for batch in _iter_batches(images_to_process, args.batch):
            try:
                tags_list = tagger.tag_images(batch)
                for image_path, tags in zip(batch, tags_list):
                    try:
                        write_caption(
                            image_path=image_path,
                            tags=tags,
                            prefix=args.prefix,
                            suffix=args.suffix,
                            add_parent_name=args.add_parent_name,
                        )
                        processed += 1
                    except Exception as e:
                        logger.warning(f"Skipped {image_path}: {e}")
                        failed += 1
            except Exception as e:
                for image_path in batch:
                    logger.warning(f"Skipped {image_path}: {e}")
                failed += len(batch)
            finally:
                progress.update(len(batch))

    logger.info(
        f"Completed: {processed} processed, {skipped_before} skipped, {failed} failed"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
