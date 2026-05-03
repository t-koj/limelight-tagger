import logging
import shutil
from pathlib import Path

import platformdirs
from huggingface_hub import hf_hub_download

from ..config import MODEL_FILE, MODEL_REPO_ID, TAGS_FILE

logger = logging.getLogger(__name__)


class ModelManager:
    """Manage model download and caching."""

    def __init__(self):
        self.data_dir = Path(platformdirs.user_data_dir("jp.kvi.app.lltag"))

    def ensure_model_loaded(self) -> None:
        """Ensure model and tags files exist. Download if missing."""
        model_path = self.get_model_path()
        tags_path = self.get_tags_path()

        if model_path.exists() and tags_path.exists():
            logger.info(f"Model found in cache: {self.data_dir}")
            return

        self._download_files()

    def get_model_path(self) -> Path:
        """Get path to model.safetensors."""
        return self.data_dir / MODEL_FILE

    def get_tags_path(self) -> Path:
        """Get path to selected_tags.csv."""
        return self.data_dir / TAGS_FILE

    def _download_files(self) -> None:
        """Download model and tags from HuggingFace."""
        logger.info(f"Downloading model from {MODEL_REPO_ID}...")

        self.data_dir.mkdir(parents=True, exist_ok=True)

        try:
            logger.info(f"Downloading {MODEL_FILE}...")
            downloaded_model_path = hf_hub_download(
                repo_id=MODEL_REPO_ID,
                filename=MODEL_FILE,
            )
            model_path = self.data_dir / MODEL_FILE
            shutil.copy(downloaded_model_path, model_path)
            logger.info(f"Downloaded model to {model_path}")

            logger.info(f"Downloading {TAGS_FILE}...")
            downloaded_tags_path = hf_hub_download(
                repo_id=MODEL_REPO_ID,
                filename=TAGS_FILE,
            )
            tags_path = self.data_dir / TAGS_FILE
            shutil.copy(downloaded_tags_path, tags_path)
            logger.info(f"Downloaded tags to {tags_path}")

        except Exception as e:
            logger.error(f"Failed to download model: {e}")
            raise RuntimeError(f"Model download failed: {e}") from e
