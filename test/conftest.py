import sys
import tempfile
from pathlib import Path

import pytest
from PIL import Image

# Add project root to path so src can be imported as a package
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))


@pytest.fixture
def temp_image_dir():
    """Create temporary directory with sample images."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmppath = Path(tmpdir)

        # Create sample images
        for i in range(3):
            img = Image.new("RGB", (100, 100), color=(73, 109, 137))
            img.save(tmppath / f"image{i}.jpg")

        yield tmppath


@pytest.fixture
def temp_nested_image_dir():
    """Create temporary directory with nested image structure."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmppath = Path(tmpdir)

        # Create nested directories with images
        for category in ["category1", "category2"]:
            category_dir = tmppath / category
            category_dir.mkdir()
            for i in range(2):
                img = Image.new("RGB", (100, 100), color=(73, 109, 137))
                img.save(category_dir / f"image{i}.jpg")

        yield tmppath
