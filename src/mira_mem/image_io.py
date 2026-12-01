"""Full-frame working images; dataset files and pixel-coordinate provenance stay intact."""
from PIL import Image

MAX_IMAGE_SIDE = 2048


def model_image(opened):
    image = opened.convert("RGB")
    image.thumbnail((MAX_IMAGE_SIDE, MAX_IMAGE_SIDE), Image.Resampling.LANCZOS)
    return image


def restore_mask(mask, original_size):
    """SAM works on reduced pixels; persisted masks/boxes use source-file coordinates."""
    import numpy as np
    if mask.shape != (original_size[1], original_size[0]):
        mask = np.asarray(Image.fromarray(mask.astype(np.uint8)).resize(
            original_size, Image.Resampling.NEAREST)) > 0
    return mask
