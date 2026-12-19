#!/usr/bin/env python3
"""Assemble ordered full-slide PNG previews into a rasterized PDF."""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--expected-count", required=True, type=int)
    parser.add_argument("slides", nargs="+", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if len(args.slides) != args.expected_count:
        raise ValueError(
            f"Expected {args.expected_count} slide PNGs, received {len(args.slides)}"
        )

    pages: list[Image.Image] = []
    expected_size: tuple[int, int] | None = None
    try:
        for slide_path in args.slides:
            if not slide_path.is_file():
                raise FileNotFoundError(f"Missing slide PNG: {slide_path}")
            with Image.open(slide_path) as source:
                source.load()
                page = source.convert("RGB")
            if expected_size is None:
                expected_size = page.size
                if expected_size != (1280, 720):
                    raise ValueError(
                        f"Expected 1280x720 slide PNGs, received {expected_size[0]}x{expected_size[1]}"
                    )
            elif page.size != expected_size:
                raise ValueError(
                    f"Slide PNG size {page.size} differs from the first page {expected_size}"
                )
            pages.append(page)

        args.output.parent.mkdir(parents=True, exist_ok=True)
        pages[0].save(
            args.output,
            format="PDF",
            save_all=True,
            append_images=pages[1:],
            resolution=96.0,
            title="Qwen3-1.7B Quantization Pilot Meeting",
        )
        if not args.output.is_file() or args.output.stat().st_size == 0:
            raise RuntimeError(f"Pillow did not create a nonempty PDF: {args.output}")
    finally:
        for page in pages:
            page.close()


if __name__ == "__main__":
    main()
