"""Render one R3 prediction as a native-size diagnostic overlay."""

from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

from .inference import INPUT_SIZE


def save_overlay(image: Path, states: dict, output: Path) -> None:
    """Write a PNG without altering the input or the prediction coordinates."""
    if output.suffix.lower() != ".png":
        raise ValueError("An overlay must have a .png filename")
    if image.resolve() == output.resolve():
        raise ValueError("Select an output different from the RGB input")
    with Image.open(image) as source:
        shown = ImageOps.exif_transpose(source).convert("RGB")
    graph = states["border_junction_grouped"]["graph"]
    vertices = [
        (x * shown.width / INPUT_SIZE, y * shown.height / INPUT_SIZE)
        for x, y in graph["vertices"]
    ]
    draw = ImageDraw.Draw(shown)
    segments = [
        (vertices[start], vertices[finish]) for start, finish in graph["edges"]
    ]
    line_width = max(2, round(shown.width / 450))
    for colour, width in (("#20272e", line_width + 3), ("#c7a6ff", line_width)):
        for segment in segments:
            draw.line(segment, fill=colour, width=width)
    output.parent.mkdir(parents=True, exist_ok=True)
    shown.save(output)
