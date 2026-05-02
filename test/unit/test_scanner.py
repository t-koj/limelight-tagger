import sys
import tempfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from scanner import scan_images


class TestScanImages:
    def test_scan_empty_directory(self):
        """Empty directory yields no images."""
        with tempfile.TemporaryDirectory() as tmpdir:
            images = list(scan_images(tmpdir))
            assert images == []

    def test_scan_single_image(self):
        """Single image in directory is found."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmppath = Path(tmpdir)
            image_path = tmppath / "test.jpg"
            image_path.touch()

            images = list(scan_images(tmppath))
            assert len(images) == 1
            assert images[0].name == "test.jpg"

    def test_scan_multiple_images_different_formats(self):
        """Multiple image formats are found."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmppath = Path(tmpdir)
            image_path1 = tmppath / "test.jpg"
            image_path2 = tmppath / "test.png"
            image_path3 = tmppath / "test.webp"
            image_path1.touch()
            image_path2.touch()
            image_path3.touch()

            images = list(scan_images(tmppath))
            assert len(images) == 3

    def test_scan_ignores_non_image_files(self):
        """Non-image files are skipped."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmppath = Path(tmpdir)
            image_path = tmppath / "test.jpg"
            text_path = tmppath / "readme.txt"
            image_path.touch()
            text_path.touch()

            images = list(scan_images(tmppath))
            assert len(images) == 1
            assert images[0].name == "test.jpg"

    def test_scan_recursive_subdirectories(self):
        """Images in subdirectories are found."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmppath = Path(tmpdir)
            subdir = tmppath / "subdir"
            subdir.mkdir()

            image_path1 = tmppath / "test1.jpg"
            image_path2 = subdir / "test2.png"
            image_path1.touch()
            image_path2.touch()

            images = list(scan_images(tmppath))
            assert len(images) == 2

    def test_scan_nested_subdirectories(self):
        """Deeply nested images are found."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmppath = Path(tmpdir)
            deep_dir = tmppath / "a" / "b" / "c"
            deep_dir.mkdir(parents=True)

            image_path = deep_dir / "test.jpg"
            image_path.touch()

            images = list(scan_images(tmppath))
            assert len(images) == 1

    def test_scan_case_insensitive_extensions(self):
        """File extensions are case-insensitive."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmppath = Path(tmpdir)
            image_path1 = tmppath / "test.JPG"
            image_path2 = tmppath / "test.Png"
            image_path1.touch()
            image_path2.touch()

            images = list(scan_images(tmppath))
            assert len(images) == 2

    def test_scan_nonexistent_directory_returns_empty(self):
        """Scanning nonexistent directory returns empty."""
        images = list(scan_images("/nonexistent/path"))
        assert images == []
