"""Command-line interface for embedding and extracting video watermarks."""

from __future__ import annotations

import argparse
import contextlib
import io
import json
from importlib.metadata import version
from pathlib import Path

import cv2
import numpy as np
import qrcode
from PIL import Image

from .final_watermark import FinalVideoWatermark, calc_nc
from .session import load_session, save_session


def generate_qr(text: str, size: int = 128) -> np.ndarray:
    qr = qrcode.QRCode(
        version=2,
        error_correction=qrcode.constants.ERROR_CORRECT_H,
        box_size=10,
        border=2,
    )
    qr.add_data(text)
    qr.make(fit=True)
    image = qr.make_image(fill_color="black", back_color="white")
    image = image.convert("L").resize((size, size), Image.Resampling.NEAREST)
    return np.asarray(image)


def _embed(args: argparse.Namespace) -> int:
    watermark = generate_qr(args.qr_text, args.qr_size)
    watermark_path = Path(args.watermark_out)
    watermark_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(watermark).save(watermark_path)

    system = FinalVideoWatermark(
        alpha=args.alpha, block_size=args.block_size, k=4
    )
    log = io.StringIO()
    with contextlib.redirect_stdout(log):
        embedded = system.embed_video(
            args.input,
            args.output,
            watermark,
            embed_ratio=args.embed_ratio,
        )
    save_session(
        system,
        args.session,
        args.key,
        overwrite_key=args.overwrite_key,
    )
    print(
        json.dumps(
            {
                "embedded_frames": embedded,
                "output_video": str(Path(args.output).resolve()),
                "session": str(Path(args.session).resolve()),
                "key": str(Path(args.key).resolve()),
                "watermark": str(watermark_path.resolve()),
                "log": [line for line in log.getvalue().splitlines() if line],
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


def _extract(args: argparse.Namespace) -> int:
    system = load_session(args.session, args.key)
    log = io.StringIO()
    with contextlib.redirect_stdout(log):
        extracted = system.extract_video(args.input)
    if extracted is None:
        raise RuntimeError("No watermark could be extracted from the input video.")

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(extracted).save(output_path)

    result: dict[str, object] = {
        "output_image": str(output_path.resolve()),
        "shape": list(extracted.shape),
        "log": [line for line in log.getvalue().splitlines() if line],
    }
    if getattr(system, "original_watermark", None) is not None:
        result["nc"] = round(
            float(calc_nc(system.original_watermark, extracted)), 4
        )

    decoded, points, _ = cv2.QRCodeDetector().detectAndDecode(extracted)
    result["qr_detected"] = points is not None
    result["qr_decoded"] = decoded
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="video-watermark",
        description="DWT-DCT-SVD non-blind video watermark prototype",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {version('dwt-dct-svd-video-watermark')}",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    embed = subparsers.add_parser("embed", help="Embed a QR watermark")
    embed.add_argument("input", help="Input video path")
    embed.add_argument("output", help="Output watermarked video path")
    embed.add_argument("--qr-text", default="Open Source Watermark Demo")
    embed.add_argument("--qr-size", type=int, default=128)
    embed.add_argument("--alpha", type=float, default=0.1)
    embed.add_argument("--block-size", type=int, default=4)
    embed.add_argument("--embed-ratio", type=float, default=0.25)
    embed.add_argument("--session", required=True, help="Encrypted session output")
    embed.add_argument("--key", required=True, help="Fernet key file")
    embed.add_argument("--overwrite-key", action="store_true")
    embed.add_argument("--watermark-out", default="output/watermark.png")
    embed.set_defaults(func=_embed)

    extract = subparsers.add_parser("extract", help="Extract a QR watermark")
    extract.add_argument("input", help="Watermarked or attacked video path")
    extract.add_argument("--session", required=True, help="Encrypted session file")
    extract.add_argument("--key", required=True, help="Fernet key file")
    extract.add_argument("--output", default="output/extracted_watermark.png")
    extract.set_defaults(func=_extract)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
