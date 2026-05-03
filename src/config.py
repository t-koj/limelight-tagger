from pathlib import Path

APP_NAME = "lltag"
MODEL_REPO_ID = "SmilingWolf/wd-eva02-large-tagger-v3"
MODEL_FILE = "model.safetensors"
TAGS_FILE = "selected_tags.csv"

TAG_CONFIDENCE_THRESHOLD = 0.35
IMAGE_SIZE = 448

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".gif"}

DEFAULT_PREFIX = ".tag/"
DEFAULT_SUFFIX = ".txt"
DEFAULT_BATCH_SIZE = 8
