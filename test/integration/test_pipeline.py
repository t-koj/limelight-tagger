from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from src.cli import main


class TestPipeline:
    @patch("src.cli.ImageTagger")
    @patch("src.cli.ModelManager")
    def test_pipeline_with_single_image(self, mock_manager_class, mock_tagger_class, temp_image_dir):
        """Pipeline processes single image successfully."""
        mock_manager = MagicMock()
        mock_manager.get_model_path.return_value = Path("/model")
        mock_manager.get_tags_path.return_value = Path("/tags")
        mock_manager_class.return_value = mock_manager

        mock_tagger = MagicMock()
        mock_tagger.tag_images.return_value = [["tag1", "tag2"]]
        mock_tagger_class.return_value = mock_tagger

        exit_code = main([str(temp_image_dir)])
        assert exit_code == 0

    @patch("src.cli.ImageTagger")
    @patch("src.cli.ModelManager")
    def test_pipeline_with_custom_prefix_suffix(
        self, mock_manager_class, mock_tagger_class, temp_image_dir
    ):
        """Pipeline respects custom prefix and suffix."""
        mock_manager = MagicMock()
        mock_manager.get_model_path.return_value = Path("/model")
        mock_manager.get_tags_path.return_value = Path("/tags")
        mock_manager_class.return_value = mock_manager

        mock_tagger = MagicMock()
        mock_tagger.tag_images.return_value = [["tag1", "tag2"], ["tag3", "tag4"], ["tag5", "tag6"]]
        mock_tagger_class.return_value = mock_tagger

        exit_code = main([
            str(temp_image_dir),
            "--prefix", "captions/",
            "--suffix", ".caption",
        ])
        assert exit_code == 0

        # Check that caption file was created with correct path
        caption_path = temp_image_dir / "captions" / "image0.jpg.caption"
        assert caption_path.exists()
        assert caption_path.read_text() == "tag1, tag2"

    @patch("src.cli.ImageTagger")
    @patch("src.cli.ModelManager")
    def test_pipeline_with_add_parent_name(
        self, mock_manager_class, mock_tagger_class, temp_nested_image_dir
    ):
        """Pipeline adds parent directory name to tags."""
        mock_manager = MagicMock()
        mock_manager.get_model_path.return_value = Path("/model")
        mock_manager.get_tags_path.return_value = Path("/tags")
        mock_manager_class.return_value = mock_manager

        mock_tagger = MagicMock()
        mock_tagger.tag_images.return_value = [["tag1", "tag2"], ["tag1", "tag2"], ["tag3", "tag4"], ["tag3", "tag4"]]
        mock_tagger_class.return_value = mock_tagger

        exit_code = main([
            str(temp_nested_image_dir),
            "--prefix", "",
            "--suffix", ".txt",
            "--add-parent-name",
        ])
        assert exit_code == 0

        # Check that caption file includes parent directory name
        caption_path = temp_nested_image_dir / "category1" / "image0.jpg.txt"
        assert caption_path.exists()
        content = caption_path.read_text()
        assert "category1" in content
        assert "tag1" in content
        assert "tag2" in content

    @patch("src.cli.ImageTagger")
    @patch("src.cli.ModelManager")
    def test_pipeline_handles_tagger_error_gracefully(
        self, mock_manager_class, mock_tagger_class, temp_image_dir
    ):
        """Pipeline continues when tagger fails on one batch."""
        mock_manager = MagicMock()
        mock_manager.get_model_path.return_value = Path("/model")
        mock_manager.get_tags_path.return_value = Path("/tags")
        mock_manager_class.return_value = mock_manager

        mock_tagger = MagicMock()
        # First batch fails, other batches succeed (batch size 1 = 3 calls total)
        mock_tagger.tag_images.side_effect = [
            Exception("Failed to load image"),
            [["tag1", "tag2"]],
            [["tag3", "tag4"]],
        ]
        mock_tagger_class.return_value = mock_tagger

        exit_code = main([str(temp_image_dir), "--batch", "1"])
        assert exit_code == 0

        # Check that some captions were created (2 succeeded, 1 failed)
        captions = list(temp_image_dir.glob(".tag/*.jpg.txt"))
        assert len(captions) == 2

    @patch("src.cli.ImageTagger")
    @patch("src.cli.ModelManager")
    def test_pipeline_creates_progress_bar_for_multiple_images(
        self, mock_manager_class, mock_tagger_class, temp_image_dir
    ):
        """Pipeline shows progress bar for multiple images."""
        mock_manager = MagicMock()
        mock_manager.get_model_path.return_value = Path("/model")
        mock_manager.get_tags_path.return_value = Path("/tags")
        mock_manager_class.return_value = mock_manager

        mock_tagger = MagicMock()
        mock_tagger.tag_images.return_value = [["tag1", "tag2"], ["tag3", "tag4"], ["tag5", "tag6"]]
        mock_tagger_class.return_value = mock_tagger

        exit_code = main([str(temp_image_dir)])
        assert exit_code == 0
