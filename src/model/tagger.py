import csv
import logging
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from safetensors.torch import load_file
from timm.models import create_model

from ..config import IMAGE_SIZE, TAG_CONFIDENCE_THRESHOLD

logger = logging.getLogger(__name__)


class ImageTagger:
    """Image tagging using PyTorch and WD EVA02-large model."""

    def __init__(self, model_path: Path, tags_path: Path, device: str | None = None):
        """Initialize tagger with model and tags.

        Args:
            model_path: Path to model.safetensors
            tags_path: Path to selected_tags.csv
            device: "cuda", "mps", "cpu", or None (auto-detect)
        """
        if device is None:
            if torch.cuda.is_available():
                device = "cuda"
            elif torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
        self.device = device
        logger.info(f"Using device: {self.device}")

        self.model = self._load_model(model_path)
        self.tags = self._load_tags(tags_path)

    def tag_image(self, image_path: Path) -> list[str]:
        """Infer tags for a single image.

        Args:
            image_path: Path to image file

        Returns:
            List of tags sorted by confidence (descending)

        Raises:
            FileNotFoundError: If image file not found
            ValueError: If image format invalid
        """
        try:
            image = Image.open(image_path).convert("RGB")
        except Exception as e:
            logger.warning(f"Failed to load image {image_path}: {e}")
            raise FileNotFoundError(f"Cannot load image: {image_path}") from e

        tensor = self._preprocess_image(image).unsqueeze(0)

        with torch.no_grad():
            self.model.eval()
            try:
                output = self.model(tensor)
            except RuntimeError as e:
                if "out of memory" in str(e).lower():
                    logger.warning("GPU out of memory, falling back to CPU")
                    self.device = "cpu"
                    self.model.to(self.device)
                    tensor = tensor.to(self.device)
                    output = self.model(tensor)
                else:
                    raise

        return self._extract_tags(output[0])

    def tag_images(self, image_paths: list[Path]) -> list[list[str]]:
        """Infer tags for multiple images (batch processing).

        Args:
            image_paths: List of image file paths

        Returns:
            List of tag lists, one per image
        """
        images = []
        for image_path in image_paths:
            try:
                images.append(Image.open(image_path).convert("RGB"))
            except Exception as e:
                logger.warning(f"Failed to load image {image_path}: {e}")
                raise FileNotFoundError(f"Cannot load image: {image_path}") from e

        batch = torch.stack([self._preprocess_image(img) for img in images]).to(self.device)

        with torch.no_grad():
            self.model.eval()
            try:
                output = self.model(batch)
            except RuntimeError as e:
                if "out of memory" in str(e).lower():
                    logger.warning("GPU out of memory, falling back to CPU")
                    self.device = "cpu"
                    self.model.to(self.device)
                    batch = batch.to(self.device)
                    output = self.model(batch)
                else:
                    raise

        return [self._extract_tags(output[i]) for i in range(len(image_paths))]

    def _load_model(self, model_path: Path) -> torch.nn.Module:
        """Load model from safetensors file."""
        logger.info(f"Loading model from {model_path}")
        state_dict = load_file(model_path)

        # Get output dimension from state_dict (head.weight shape)
        if "head.weight" in state_dict:
            num_classes = state_dict["head.weight"].shape[0]
        else:
            num_classes = 10861  # Default for WD EVA02-large-tagger-v3

        model = create_model(
            "eva02_large_patch14_448.mim_in22k_ft_in1k",
            pretrained=False,
            num_classes=num_classes,
        )
        model.load_state_dict(state_dict)
        model = model.to(self.device)
        model.eval()
        logger.info("Model loaded successfully")
        return model

    def _load_tags(self, tags_path: Path) -> list[str]:
        """Load tag names from CSV file."""
        logger.info(f"Loading tags from {tags_path}")
        tags = []
        with open(tags_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if row:
                    tags.append(row["name"])
        logger.info(f"Loaded {len(tags)} tags")
        return tags

    def _preprocess_image(self, image: Image.Image) -> torch.Tensor:
        """Preprocess image to tensor [C, H, W]."""
        image = image.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.LANCZOS)
        tensor = torch.from_numpy(np.array(image)).float()
        tensor = tensor.permute(2, 0, 1) / 255.0

        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        tensor = (tensor - mean) / std

        return tensor

    def _extract_tags(self, scores: torch.Tensor) -> list[str]:
        """Extract tags from model output scores."""
        sigmoid_scores = torch.sigmoid(scores)
        above_threshold = sigmoid_scores >= TAG_CONFIDENCE_THRESHOLD

        indices = torch.where(above_threshold)[0]
        filtered_scores = sigmoid_scores[indices]

        sorted_indices = torch.argsort(filtered_scores, descending=True)
        tag_indices = indices[sorted_indices]

        tags = [self.tags[int(idx)] for idx in tag_indices if 0 <= int(idx) < len(self.tags)]
        return tags
