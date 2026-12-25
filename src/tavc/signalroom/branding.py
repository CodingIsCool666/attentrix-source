"""Deterministic ATTENTRIX brand-asset rendering."""

from __future__ import annotations

from pathlib import Path

from PIL import Image


DEFAULT_PADDING_FRACTION = 1 / 16
RUNTIME_LOGO_PATH = Path(__file__).resolve().parent / "static" / "attentrix-logo.png"


def render_attentrix_logo(
    source: str | Path,
    *,
    size: int,
    padding_fraction: float = DEFAULT_PADDING_FRACTION,
) -> Image.Image:
    """Render the canonical transparent logo on a square RGBA canvas."""

    if size <= 0:
        raise ValueError("Logo size must be positive.")
    if not 0 <= padding_fraction < 0.5:
        raise ValueError("Logo padding must be between 0 and 0.5.")

    with Image.open(source) as opened:
        image = opened.convert("RGBA")
    bounds = image.getbbox()
    if bounds is None:
        raise ValueError("The ATTENTRIX logo contains no visible pixels.")

    cropped = image.crop(bounds)
    available = max(1, round(size * (1 - (2 * padding_fraction))))
    cropped.thumbnail((available, available), Image.Resampling.LANCZOS)
    canvas = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    offset = ((size - cropped.width) // 2, (size - cropped.height) // 2)
    canvas.alpha_composite(cropped, offset)
    return canvas


def save_attentrix_png(
    source: str | Path,
    destination: str | Path,
    *,
    size: int,
) -> Path:
    """Write a normalized transparent PNG for one product surface."""

    output = Path(destination)
    output.parent.mkdir(parents=True, exist_ok=True)
    render_attentrix_logo(source, size=size).save(
        output,
        format="PNG",
        optimize=True,
    )
    return output


def save_attentrix_ico(
    source: str | Path,
    destination: str | Path,
) -> Path:
    """Write a multi-resolution Windows icon from the canonical logo."""

    output = Path(destination)
    output.parent.mkdir(parents=True, exist_ok=True)
    render_attentrix_logo(source, size=256).save(
        output,
        format="ICO",
        sizes=((16, 16), (32, 32), (48, 48), (256, 256)),
    )
    return output


def load_runtime_logo(*, size: int = 128) -> Image.Image:
    """Load the packaged logo for the ATTENTRIX desktop tray."""

    if not RUNTIME_LOGO_PATH.is_file():
        raise FileNotFoundError(f"Missing packaged ATTENTRIX logo: {RUNTIME_LOGO_PATH}")
    return render_attentrix_logo(RUNTIME_LOGO_PATH, size=size)
