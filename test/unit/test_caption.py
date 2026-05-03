import tempfile
from pathlib import Path

import pytest

from src.caption import (
    _extract_parent_name,
    _generate_caption_path,
    caption_exists,
    write_caption,
)


class TestCaptionExists:
    def test_caption_does_not_exist(self):
        """caption_exists returns False when caption file does not exist."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmppath = Path(tmpdir)
            image_path = tmppath / "image.jpg"
            image_path.touch()

            assert caption_exists(image_path, prefix=".tag/", suffix=".txt") is False

    def test_caption_exists(self):
        """caption_exists returns True when caption file exists."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmppath = Path(tmpdir)
            image_path = tmppath / "image.jpg"
            image_path.touch()

            caption_path = tmppath / ".tag" / "image.jpg.txt"
            caption_path.parent.mkdir(parents=True)
            caption_path.write_text("test caption")

            assert caption_exists(image_path, prefix=".tag/", suffix=".txt") is True

    def test_caption_exists_with_custom_prefix_and_suffix(self):
        """caption_exists respects custom prefix and suffix."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmppath = Path(tmpdir)
            image_path = tmppath / "image.jpg"
            image_path.touch()

            caption_path = tmppath / "captions" / "image.jpg.caption"
            caption_path.parent.mkdir(parents=True)
            caption_path.write_text("custom caption")

            assert caption_exists(image_path, prefix="captions/", suffix=".caption") is True

    def test_caption_exists_empty_prefix(self):
        """caption_exists works with empty prefix."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmppath = Path(tmpdir)
            image_path = tmppath / "image.jpg"
            image_path.touch()

            caption_path = tmppath / "image.jpg.txt"
            caption_path.write_text("caption in same dir")

            assert caption_exists(image_path, prefix="", suffix=".txt") is True


class TestGenerateCaptionPath:
    def test_default_prefix_and_suffix(self):
        """Default prefix and suffix generate correct path."""
        image_path = Path("/path/to/image.jpg")
        output_path = _generate_caption_path(image_path, ".tag/", ".txt")

        assert output_path == Path("/path/to/.tag/image.jpg.txt")

    def test_custom_prefix_and_suffix(self):
        """Custom prefix and suffix work correctly."""
        image_path = Path("/path/to/image.jpg")
        output_path = _generate_caption_path(image_path, "captions/", ".caption")

        assert output_path == Path("/path/to/captions/image.jpg.caption")

    def test_prefix_without_slash(self):
        """Prefix without slash is handled correctly."""
        image_path = Path("/path/to/image.jpg")
        output_path = _generate_caption_path(image_path, "captions", ".txt")

        assert output_path == Path("/path/to/captionsimage.jpg.txt")

    def test_empty_prefix(self):
        """Empty prefix puts file in same directory."""
        image_path = Path("/path/to/image.jpg")
        output_path = _generate_caption_path(image_path, "", ".txt")

        assert output_path == Path("/path/to/image.jpg.txt")

    def test_with_multiple_extensions(self):
        """Files with multiple extensions are handled."""
        image_path = Path("/path/to/image.tar.jpg")
        output_path = _generate_caption_path(image_path, ".tag/", ".txt")

        assert output_path == Path("/path/to/.tag/image.tar.jpg.txt")


class TestExtractParentName:
    def test_extract_single_level_parent(self):
        """Extract parent directory name from single level."""
        image_path = Path("/path/to/category/image.jpg")
        parent_name = _extract_parent_name(image_path)

        assert parent_name == "category"

    def test_extract_deep_parent(self):
        """Extract immediate parent name from deep path."""
        image_path = Path("/a/b/c/d/image.jpg")
        parent_name = _extract_parent_name(image_path)

        assert parent_name == "d"

    def test_extract_special_characters(self):
        """Parent names with special characters are extracted."""
        image_path = Path("/path/to/cat_with-special.chars/image.jpg")
        parent_name = _extract_parent_name(image_path)

        assert parent_name == "cat_with-special.chars"


class TestWriteCaption:
    def test_write_simple_caption(self):
        """Simple caption is written correctly."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmppath = Path(tmpdir)
            image_path = tmppath / "image.jpg"
            image_path.touch()

            tags = ["tag1", "tag2", "tag3"]
            write_caption(image_path, tags, prefix=".tag/", suffix=".txt")

            caption_path = tmppath / ".tag" / "image.jpg.txt"
            assert caption_path.exists()
            assert caption_path.read_text() == "tag1, tag2, tag3"

    def test_write_caption_creates_directory(self):
        """Missing directories are created."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmppath = Path(tmpdir)
            image_path = tmppath / "image.jpg"
            image_path.touch()

            tags = ["tag1"]
            write_caption(image_path, tags, prefix="deep/nested/path/", suffix=".txt")

            caption_path = tmppath / "deep" / "nested" / "path" / "image.jpg.txt"
            assert caption_path.exists()

    def test_write_caption_with_parent_name(self):
        """Parent directory name is added to tags when flag set."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmppath = Path(tmpdir)
            category_dir = tmppath / "category1"
            category_dir.mkdir()
            image_path = category_dir / "image.jpg"
            image_path.touch()

            tags = ["tag1", "tag2"]
            write_caption(image_path, tags, prefix="", suffix=".txt", add_parent_name=True)

            caption_path = category_dir / "image.jpg.txt"
            assert caption_path.exists()
            assert caption_path.read_text() == "category1, tag1, tag2"

    def test_write_caption_without_parent_name(self):
        """Parent directory name is not added when flag is false."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmppath = Path(tmpdir)
            category_dir = tmppath / "category1"
            category_dir.mkdir()
            image_path = category_dir / "image.jpg"
            image_path.touch()

            tags = ["tag1", "tag2"]
            write_caption(image_path, tags, prefix="", suffix=".txt", add_parent_name=False)

            caption_path = category_dir / "image.jpg.txt"
            assert caption_path.read_text() == "tag1, tag2"

    def test_write_caption_overwrites_existing(self):
        """Existing caption files are overwritten."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmppath = Path(tmpdir)
            image_path = tmppath / "image.jpg"
            image_path.touch()

            caption_path = tmppath / "image.jpg.txt"
            caption_path.write_text("old content")

            tags = ["new", "tags"]
            write_caption(image_path, tags, prefix="", suffix=".txt")

            assert caption_path.read_text() == "new, tags"

    def test_write_caption_empty_tags(self):
        """Empty tag list produces empty caption file."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmppath = Path(tmpdir)
            image_path = tmppath / "image.jpg"
            image_path.touch()

            tags = []
            write_caption(image_path, tags, prefix="", suffix=".txt")

            caption_path = tmppath / "image.jpg.txt"
            assert caption_path.read_text() == ""

    def test_write_caption_with_unicode_tags(self):
        """Unicode tags are written correctly."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmppath = Path(tmpdir)
            image_path = tmppath / "image.jpg"
            image_path.touch()

            tags = ["日本語", "中文", "한글"]
            write_caption(image_path, tags, prefix="", suffix=".txt")

            caption_path = tmppath / "image.jpg.txt"
            assert caption_path.read_text() == "日本語, 中文, 한글"
