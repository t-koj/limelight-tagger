import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from config import (
    DEFAULT_PREFIX,
    DEFAULT_SUFFIX,
    IMAGE_EXTENSIONS,
    IMAGE_SIZE,
    MODEL_FILE,
    MODEL_REPO_ID,
    TAG_CONFIDENCE_THRESHOLD,
    TAGS_FILE,
)


class TestConfig:
    def test_model_repo_id_is_set(self):
        """Model repo ID is configured."""
        assert MODEL_REPO_ID == "SmilingWolf/wd-eva02-large-tagger-v3"

    def test_model_file_name(self):
        """Model file name is correct."""
        assert MODEL_FILE == "model.safetensors"

    def test_tags_file_name(self):
        """Tags file name is correct."""
        assert TAGS_FILE == "selected_tags.csv"

    def test_tag_confidence_threshold(self):
        """Tag confidence threshold is set."""
        assert TAG_CONFIDENCE_THRESHOLD == 0.35
        assert isinstance(TAG_CONFIDENCE_THRESHOLD, float)

    def test_image_size(self):
        """Image size for model is correct."""
        assert IMAGE_SIZE == 448
        assert isinstance(IMAGE_SIZE, int)

    def test_image_extensions(self):
        """Supported image extensions are defined."""
        assert IMAGE_EXTENSIONS == {".jpg", ".jpeg", ".png", ".webp", ".gif"}
        assert isinstance(IMAGE_EXTENSIONS, set)

    def test_default_prefix(self):
        """Default output prefix is set."""
        assert DEFAULT_PREFIX == ".tag/"
        assert isinstance(DEFAULT_PREFIX, str)

    def test_default_suffix(self):
        """Default output suffix is set."""
        assert DEFAULT_SUFFIX == ".txt"
        assert isinstance(DEFAULT_SUFFIX, str)
