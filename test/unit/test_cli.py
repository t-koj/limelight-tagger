import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from src.cli import _parse_args, _validate_args, main


class TestParseArgs:
    def test_parse_minimal_args(self):
        """Parse minimal required arguments."""
        args = _parse_args(["/path/to/images"])
        assert args.input_dir == "/path/to/images"
        assert args.prefix == ".tag/"
        assert args.suffix == ".txt"
        assert args.add_parent_name is False
        assert args.debug is False

    def test_parse_all_args(self):
        """Parse all command line arguments."""
        args = _parse_args([
            "/path/to/images",
            "--prefix", "captions/",
            "--suffix", ".caption",
            "--add-parent-name",
            "--debug",
        ])
        assert args.input_dir == "/path/to/images"
        assert args.prefix == "captions/"
        assert args.suffix == ".caption"
        assert args.add_parent_name is True
        assert args.debug is True

    def test_parse_custom_prefix_only(self):
        """Parse with custom prefix."""
        args = _parse_args([
            "/path/to/images",
            "--prefix", "my_captions/",
        ])
        assert args.prefix == "my_captions/"

    def test_parse_custom_suffix_only(self):
        """Parse with custom suffix."""
        args = _parse_args([
            "/path/to/images",
            "--suffix", ".json",
        ])
        assert args.suffix == ".json"

    def test_parse_update_flag(self):
        """Parse --update flag."""
        args = _parse_args([
            "/path/to/images",
            "--update",
        ])
        assert args.update is True

    def test_parse_update_flag_default(self):
        """--update flag defaults to False."""
        args = _parse_args(["/path/to/images"])
        assert args.update is False

    def test_parse_batch_flag(self):
        """Parse --batch flag."""
        args = _parse_args([
            "/path/to/images",
            "--batch", "16",
        ])
        assert args.batch == 16

    def test_parse_batch_flag_default(self):
        """--batch flag defaults to 8."""
        args = _parse_args(["/path/to/images"])
        assert args.batch == 8


class TestValidateArgs:
    def test_validate_valid_directory(self):
        """Validation passes for valid directory."""
        with tempfile.TemporaryDirectory() as tmpdir:
            args = _parse_args([tmpdir])
            _validate_args(args)

    def test_validate_nonexistent_directory(self):
        """Validation fails for nonexistent directory."""
        args = _parse_args(["/nonexistent/path"])
        with pytest.raises(ValueError, match="does not exist"):
            _validate_args(args)

    def test_validate_file_instead_of_directory(self):
        """Validation fails if input is a file, not directory."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmppath = Path(tmpdir)
            file_path = tmppath / "file.txt"
            file_path.touch()

            args = _parse_args([str(file_path)])
            with pytest.raises(ValueError, match="not a directory"):
                _validate_args(args)


class TestMain:
    def test_main_with_nonexistent_input_returns_1(self):
        """main returns exit code 1 for nonexistent input."""
        exit_code = main(["/nonexistent/path"])
        assert exit_code == 1

    @patch("src.cli.ModelManager")
    def test_main_with_model_error_returns_2(self, mock_manager_class):
        """main returns exit code 2 on model initialization error."""
        with tempfile.TemporaryDirectory() as tmpdir:
            mock_manager = MagicMock()
            mock_manager.ensure_model_loaded.side_effect = RuntimeError("Model download failed")
            mock_manager_class.return_value = mock_manager

            exit_code = main([tmpdir])
            assert exit_code == 2

    @patch("src.cli.scan_images")
    @patch("src.cli.ImageTagger")
    @patch("src.cli.ModelManager")
    def test_main_empty_directory_returns_0(self, mock_manager_class, mock_tagger_class, mock_scan):
        """main returns 0 for empty directory."""
        with tempfile.TemporaryDirectory() as tmpdir:
            mock_manager = MagicMock()
            mock_manager.get_model_path.return_value = Path("/model")
            mock_manager.get_tags_path.return_value = Path("/tags")
            mock_manager_class.return_value = mock_manager

            mock_scan.return_value = []

            exit_code = main([tmpdir])
            assert exit_code == 0

    def test_main_no_args_shows_help(self, capsys):
        """main with no args shows help."""
        with pytest.raises(SystemExit):
            main([])

    @patch("src.cli.write_caption")
    @patch("src.cli.ImageTagger")
    @patch("src.cli.scan_images")
    @patch("src.cli.ModelManager")
    def test_main_skips_existing_captions(
        self, mock_manager_class, mock_scan, mock_tagger_class, mock_write
    ):
        """main skips images with existing captions."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmppath = Path(tmpdir)

            # Create image and caption file
            image_dir = tmppath / "images"
            image_dir.mkdir()
            image_path = image_dir / "image.jpg"
            image_path.touch()

            caption_dir = image_dir / ".tag"
            caption_dir.mkdir()
            caption_file = caption_dir / "image.jpg.txt"
            caption_file.write_text("existing caption")

            mock_manager = MagicMock()
            mock_manager.get_model_path.return_value = Path("/model")
            mock_manager.get_tags_path.return_value = Path("/tags")
            mock_manager_class.return_value = mock_manager

            mock_scan.return_value = [image_path]
            mock_tagger = MagicMock()
            mock_tagger.tag_images.return_value = [["new", "tags"]]
            mock_tagger_class.return_value = mock_tagger

            exit_code = main([str(image_dir)])

            # Should not call write_caption when caption exists and --update not set
            assert exit_code == 0
            mock_write.assert_not_called()

    @patch("src.cli.write_caption")
    @patch("src.cli.ImageTagger")
    @patch("src.cli.scan_images")
    @patch("src.cli.ModelManager")
    def test_main_processes_with_update_flag(
        self, mock_manager_class, mock_scan, mock_tagger_class, mock_write
    ):
        """main processes all images when --update flag is set."""
        with tempfile.TemporaryDirectory() as tmpdir:
            tmppath = Path(tmpdir)

            # Create image and caption file
            image_dir = tmppath / "images"
            image_dir.mkdir()
            image_path = image_dir / "image.jpg"
            image_path.touch()

            caption_dir = image_dir / ".tag"
            caption_dir.mkdir()
            caption_file = caption_dir / "image.txt"
            caption_file.write_text("existing caption")

            mock_manager = MagicMock()
            mock_manager.get_model_path.return_value = Path("/model")
            mock_manager.get_tags_path.return_value = Path("/tags")
            mock_manager_class.return_value = mock_manager

            mock_scan.return_value = [image_path]
            mock_tagger = MagicMock()
            mock_tagger.tag_images.return_value = [["new", "tags"]]
            mock_tagger_class.return_value = mock_tagger

            exit_code = main([str(image_dir), "--update"])

            # Should call write_caption even when caption exists with --update
            assert exit_code == 0
            mock_write.assert_called_once()
