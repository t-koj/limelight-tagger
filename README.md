# LimeLight Tagger

Infer and save tags for image files using WD EVA02-large-tagger-v3 model.

## Installation

```bash
# Clone repository
git clone <repository-url>
cd limelight-tagger

# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install in development mode
pip install -e .

# Install with development dependencies
pip install -e ".[dev]"
```

## Usage

### Basic Usage

```bash
limelight-tagger /path/to/images
```

This will:
1. Scan all images in `/path/to/images` (recursively)
2. Infer tags using the WD EVA02-large-tagger-v3 model
3. Save tags to caption files in `.tag/` subdirectories

### Advanced Options

```bash
limelight-tagger /path/to/images \
  --prefix "captions/" \      # Custom output directory
  --suffix ".caption" \        # Custom file extension
  --add-parent-name            # Add parent directory name to tags
  --debug                      # Enable debug logging
```

**Arguments:**

- `input_dir` (required): Directory containing images
- `--prefix` (optional, default: `.tag/`): Output directory prefix
- `--suffix` (optional, default: `.txt`): Output file extension
- `--add-parent-name` (optional): Add parent directory name as first tag
- `--debug` (optional): Enable debug logging

### Examples

**Example 1: Default behavior**
```bash
limelight-tagger /path/to/images
```
Creates: `/path/to/images/.tag/image.txt`

**Example 2: Custom prefix and suffix**
```bash
limelight-tagger /path/to/images --prefix "tags/" --suffix ".tags"
```
Creates: `/path/to/images/tags/image.tags`

**Example 3: Add parent directory as tag**
```bash
limelight-tagger /path/to/images --add-parent-name
```
If structure is:
```
images/
  category1/
    image1.jpg
```
Output: `images/category1/.tag/image1.txt` with content: `category1, tag1, tag2, ...`

## Output Format

Tags are written as comma-separated values, one per line:
```
tag1, tag2, tag3, tag4
```

Tags are sorted by confidence (highest first) and only tags with confidence ≥ 0.35 are included.

## Model Management

The model is automatically downloaded on first run and cached in the OS-standard data directory:

- **macOS**: `~/Library/Application Support/limelight-tagger`
- **Linux**: `~/.local/share/limelight-tagger`
- **Windows**: `%APPDATA%\limelight-tagger`

Model files:
- `model.safetensors` (~1.1 GB)
- `selected_tags.csv` (~100 KB)

## GPU Support

The tool automatically detects and uses GPU if available:

- **With GPU (CUDA)**: ~1-3 seconds per image
- **CPU only**: ~5-30 seconds per image

To force CPU usage, set environment variable:
```bash
CUDA_VISIBLE_DEVICES="" limelight-tagger /path/to/images
```

## Development

### Running Tests

```bash
# Unit tests
pytest test/unit/ -v

# Integration tests
pytest test/integration/ -v

# All tests
pytest test/ -v

# With coverage
pytest test/ --cov=src/limelight_tagger --cov-report=html
```

### Code Quality

```bash
# Lint code
ruff check src/ test/

# Type checking
mypy src/ test/

# Format code
ruff format src/ test/
```

## Architecture

See [docs/design.md](docs/design.md) for detailed architecture and design documentation.

## License

MIT License - See LICENSE file for details

## Acknowledgments

- Model: [WD EVA02-large-tagger-v3](https://huggingface.co/SmilingWolf/wd-eva02-large-tagger-v3) by SmilingWolf
- Built with [PyTorch](https://pytorch.org/) and [timm](https://github.com/huggingface/pytorch-image-models)
