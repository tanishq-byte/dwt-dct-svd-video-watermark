from __future__ import annotations

import json
from importlib.metadata import version

import cv2
import numpy as np
import pytest

from video_watermark.cli import main


def test_cli_version_matches_package_metadata(capsys):
    expected_version = version("dwt-dct-svd-video-watermark")

    with pytest.raises(SystemExit) as exc_info:
        main(["--version"])

    assert exc_info.value.code == 0
    assert capsys.readouterr().out.strip() == (
        f"video-watermark {expected_version}"
    )


def _write_demo_video(path: str) -> None:
    writer = cv2.VideoWriter(
        path, cv2.VideoWriter_fourcc(*"mp4v"), 30, (1280, 720)
    )
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    frame[:, :, 0] = np.linspace(20, 220, 1280, dtype=np.uint8)
    frame[:, :, 1] = 110
    frame[:, :, 2] = 170
    for _ in range(4):
        writer.write(frame)
    writer.release()


def test_cli_can_embed_then_extract_in_separate_calls(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.chdir(tmp_path)
    _write_demo_video("input.mp4")

    assert (
        main(
            [
                "embed",
                "input.mp4",
                "marked.mp4",
                "--qr-text",
                "CLI Integration Demo",
                "--embed-ratio",
                "1.0",
                "--session",
                "demo.wmsession",
                "--key",
                "demo.wmkey",
                "--watermark-out",
                "watermark.png",
            ]
        )
        == 0
    )
    capsys.readouterr()
    assert (
        main(
            [
                "extract",
                "marked.mp4",
                "--session",
                "demo.wmsession",
                "--key",
                "demo.wmkey",
                "--output",
                "extracted.png",
            ]
        )
        == 0
    )
    result = json.loads(capsys.readouterr().out)
    assert result["nc"] >= 0.8
    assert result["qr_decoded"] == "CLI Integration Demo"
