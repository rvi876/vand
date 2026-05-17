"""Image loading and masking for Kaputt retail track.

Defect detectors care only about the item, so we use the Kaputt segmentation
mask to black out the tray + edge pixels before sending to the VLM. Resize the
long edge to ``target_size`` to cap upload bytes.

Preprocessing knobs we may add later:
  * Edge / Sobel overlay
  * CLAHE / contrast stretch
  * Multi-rotation augmentation at call time
  * Side-by-side composites (ref|query|edges)

All such functions should accept and return a PIL ``Image.Image`` so they can
be chained.
"""

from __future__ import annotations

from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ITEM_MASK_VALUE = 2  # Kaputt2 masks: 0=edge, 1=tray, 2=item

# Composite layout constants — tuned for Gemini's ~3072px input edge.
_COMPOSITE_PANEL_PX = 640
_COMPOSITE_GAP_PX = 12
_COMPOSITE_LABEL_H = 40
_COMPOSITE_BG = (32, 32, 32)
_COMPOSITE_LABEL_FG_REF = (210, 210, 210)
_COMPOSITE_LABEL_FG_QUERY = (240, 90, 90)
_COMPOSITE_FONT_CANDIDATES = (
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/Library/Fonts/Arial.ttf",
)


def _derive_crop_mask(
    mask_full: np.ndarray, crop_w: int, crop_h: int
) -> np.ndarray:
    ys, xs = np.where(mask_full == ITEM_MASK_VALUE)
    if ys.size == 0:
        # Item not found in mask — fall back to a full pass-through mask so
        # we don't silently black-out the whole crop.
        return np.full((crop_h, crop_w), ITEM_MASK_VALUE, dtype=mask_full.dtype)
    cy = (ys.min() + ys.max()) // 2
    cx = (xs.min() + xs.max()) // 2
    half_h = crop_h // 2
    half_w = crop_w // 2
    h, w = mask_full.shape
    ymin, ymax = max(0, cy - half_h), min(h, cy + half_h)
    xmin, xmax = max(0, cx - half_w), min(w, cx + half_w)
    region = mask_full[ymin:ymax, xmin:xmax]
    return np.array(
        Image.fromarray(region, mode="L").resize((crop_w, crop_h), Image.NEAREST)
    )


def masked_crop(
    crop_path: Path, mask_path: Path | None, target_size: int = 1024
) -> Image.Image:
    """Load a crop, optionally apply the item-only mask, resize long edge to target_size.

    Mask is best-effort: if ``mask_path`` is None or missing on disk, we return
    the crop without any masking (just RGB + resize). This is fine for an
    initial baseline; download the mask tarballs later for a ~1-2 AP lift.
    """
    crop = Image.open(crop_path).convert("RGB")
    out = crop
    if mask_path is not None and Path(mask_path).exists():
        mask_full = np.array(Image.open(mask_path))
        crop_w, crop_h = crop.size
        mask = _derive_crop_mask(mask_full, crop_w, crop_h)
        crop_arr = np.array(crop)
        if mask.shape != crop_arr.shape[:2]:
            mask = np.array(
                Image.fromarray(mask, mode="L").resize(
                    (crop_w, crop_h), Image.NEAREST
                )
            )
        binary = (mask == ITEM_MASK_VALUE)[..., None]
        out = Image.fromarray((crop_arr * binary).astype("uint8"))

    long_edge = max(out.size)
    if long_edge > target_size:
        scale = target_size / long_edge
        new_size = (int(out.size[0] * scale), int(out.size[1] * scale))
        out = out.resize(new_size, Image.LANCZOS)
    return out


def to_jpeg_bytes(img: Image.Image, quality: int = 90) -> bytes:
    """Encode PIL image as JPEG bytes for inline VLM upload."""
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def enhance_image(
    img: Image.Image,
    *,
    clahe: bool = True,
    gray_world: bool = True,
    clip_limit: float = 2.0,
    tile_grid: int = 8,
) -> Image.Image:
    """Apply gray-world WB then CLAHE on the L channel. Returns RGB PIL.

    CRITICAL: apply the same enhance params to BOTH ref and query so any
    surfaced contrast bumps the comparison cleanly. CLAHE alone is the
    documented universal-booster for defect work; gray-world WB stabilizes
    color casts between ref and query for items shot under different lights.

    Pure no-op if both flags are False — used so callers can plumb a single
    enhance() through their pipeline and toggle behavior at the call site.
    """
    if not (clahe or gray_world):
        return img

    arr = np.array(img.convert("RGB"))  # (H, W, 3) uint8 RGB

    if gray_world:
        means = arr.reshape(-1, 3).mean(axis=0)
        if means.min() > 1e-6:
            target = float(means.mean())
            scale = target / means
            arr = np.clip(arr.astype(np.float32) * scale, 0, 255).astype(np.uint8)

    if clahe:
        import cv2  # local import — heavy dep, only loaded when enhance is on

        lab = cv2.cvtColor(arr, cv2.COLOR_RGB2LAB)
        L, A, B = cv2.split(lab)
        op = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_grid, tile_grid))
        L = op.apply(L)
        lab = cv2.merge((L, A, B))
        arr = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)

    return Image.fromarray(arr)


def _fit_to_box(img: Image.Image, max_w: int, max_h: int) -> Image.Image:
    """Resize preserving aspect ratio so the result fits inside (max_w, max_h)."""
    w, h = img.size
    if w == 0 or h == 0:
        return img
    scale = min(max_w / w, max_h / h)
    if scale >= 1.0:
        return img
    return img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)


def _load_font(size: int) -> ImageFont.ImageFont:
    for path in _COMPOSITE_FONT_CANDIDATES:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                continue
    return ImageFont.load_default()


def build_composite(
    refs: list[Image.Image],
    query: Image.Image,
    panel_px: int = _COMPOSITE_PANEL_PX,
    gap_px: int = _COMPOSITE_GAP_PX,
    label_h: int = _COMPOSITE_LABEL_H,
) -> Image.Image:
    """Stitch [REF 1, REF 2, ..., QUERY] into a single labeled horizontal strip.

    Why: VLMs make sharper defect-vs-pose distinctions when refs and the query
    are in one image with explicit panel labels, vs reasoning across multiple
    separately-uploaded images. The QUERY label is rendered in red so the
    model can disambiguate at a glance.
    """
    panels = list(refs) + [query]
    labels = [f"REFERENCE {i + 1}" for i in range(len(refs))] + ["QUERY"]
    n = len(panels)

    total_w = n * panel_px + (n - 1) * gap_px
    total_h = panel_px + label_h
    canvas = Image.new("RGB", (total_w, total_h), _COMPOSITE_BG)
    draw = ImageDraw.Draw(canvas)
    font = _load_font(28)

    for i, (img, lbl) in enumerate(zip(panels, labels)):
        img_fit = _fit_to_box(img.convert("RGB"), panel_px, panel_px)
        x_panel = i * (panel_px + gap_px)
        x_img = x_panel + (panel_px - img_fit.width) // 2
        y_img = label_h + (panel_px - img_fit.height) // 2
        canvas.paste(img_fit, (x_img, y_img))

        color = _COMPOSITE_LABEL_FG_QUERY if lbl == "QUERY" else _COMPOSITE_LABEL_FG_REF
        bbox = draw.textbbox((0, 0), lbl, font=font)
        tw = bbox[2] - bbox[0]
        draw.text((x_panel + (panel_px - tw) // 2, 6), lbl, fill=color, font=font)

    return canvas
