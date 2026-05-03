import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from src.config import MODEL_FILE, TAGS_FILE
from src.model.manager import ModelManager


class TestModelManager:
    def test_init_creates_data_dir_path(self):
        """ModelManager initialization sets data directory."""
        manager = ModelManager()
        assert manager.data_dir is not None
        assert isinstance(manager.data_dir, Path)

    def test_get_model_path(self):
        """get_model_path returns correct path."""
        manager = ModelManager()
        model_path = manager.get_model_path()
        assert model_path.name == MODEL_FILE

    def test_get_tags_path(self):
        """get_tags_path returns correct path."""
        manager = ModelManager()
        tags_path = manager.get_tags_path()
        assert tags_path.name == TAGS_FILE

    @patch("src.model.manager.hf_hub_download")
    def test_ensure_model_loaded_with_cache(self, mock_download):
        """ensure_model_loaded skips download if cache exists."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmppath = Path(tmpdir)
            manager = ModelManager()
            manager.data_dir = tmppath

            model_path = tmppath / MODEL_FILE
            tags_path = tmppath / TAGS_FILE
            model_path.touch()
            tags_path.touch()

            manager.ensure_model_loaded()

            mock_download.assert_not_called()

    @patch("src.model.manager.hf_hub_download")
    @patch("src.model.manager.shutil.copy")
    def test_ensure_model_loaded_downloads_missing_files(self, mock_copy, mock_download):
        """ensure_model_loaded downloads if files missing."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmppath = Path(tmpdir)
            manager = ModelManager()
            manager.data_dir = tmppath

            # Mock hf_hub_download to return a fake path
            mock_download.return_value = "/fake/downloaded/path"

            manager.ensure_model_loaded()

            assert mock_download.call_count == 2
            assert mock_copy.call_count == 2

    @patch("src.model.manager.hf_hub_download")
    def test_ensure_model_loaded_raises_on_download_failure(self, mock_download):
        """ensure_model_loaded raises RuntimeError on download failure."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmppath = Path(tmpdir)
            manager = ModelManager()
            manager.data_dir = tmppath

            mock_download.side_effect = Exception("Network error")

            with pytest.raises(RuntimeError, match="Model download failed"):
                manager.ensure_model_loaded()

    def test_data_dir_respects_platform(self):
        """Data directory follows platform conventions."""
        manager = ModelManager()
        data_dir_str = str(manager.data_dir)
        assert "jp.kvi.app.lltag" in data_dir_str
