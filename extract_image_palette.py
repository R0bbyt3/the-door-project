from dataclasses import dataclass
import numpy as np
from PIL import Image

from sklearn.cluster import MiniBatchKMeans
from skimage.color import rgb2lab, lab2rgb, deltaE_ciede2000

@dataclass(frozen=True)
class PaletteColor:
    """Single palette entry (color + its relative presence)."""
    hex: str
    rgb: tuple[int, int, int]
    weight: float  # 0..1

def _rgb_to_hex(rgb: tuple[int, int, int]) -> str:
    return "#{:02X}{:02X}{:02X}".format(*rgb)

def _to_lab(pixels_rgb_u8: np.ndarray) -> np.ndarray:
    """
    Convert an (N, 3) uint8 RGB array into an (N, 3) float Lab array.
    """
    # skimage expects RGB in [0, 1], so convert from uint8 (0..255) to float32 (0..1).
    rgb01 = pixels_rgb_u8.reshape(-1, 1, 3).astype(np.float32) / 255.0

    # rgb2lab expects an "image-like" array (H, W, 3). We pass (N, 1, 3) and then flatten back to (N, 3).
    return rgb2lab(rgb01).reshape(-1, 3)

def _centers_lab_to_palette(centers_lab: np.ndarray, weights: np.ndarray) -> list[PaletteColor]:
    """
    Convert Lab centers into RGB/HEX PaletteColor list.
    """
    centers_rgb = lab2rgb(centers_lab.reshape(1, -1, 3)).reshape(-1, 3)
    centers_rgb = np.clip(np.round(centers_rgb * 255), 0, 255).astype(int)

    palette: list[PaletteColor] = []
    for rgb, w in zip(centers_rgb, weights):
        rgb_t = (int(rgb[0]), int(rgb[1]), int(rgb[2]))
        palette.append(PaletteColor(hex=_rgb_to_hex(rgb_t), rgb=rgb_t, weight=float(w)))
    return palette


def extract_palette_from_image(
    image: Image.Image, # PIL image
    *,
    k: int = 3, # Number of clusters (how many representative colors to extract)
    sample_pixels: int = 50_000, # How many pixels are sampled for fitting (training) the K-Means model
    random_state: int = 0, # Seed for reproducible sampling and K-Means initialization
    batch_size: int = 4096, # MiniBatchKMeans batch size (bigger = faster, but more memory)
    n_init: int | str = "auto", # Number of restarts; keeps the best run (more = more stable, slower); auto recommended
    init: str = "k-means++",  # Initialization strategy: "k-means++", "random", or an array of initial centers; k-means++ recommended
    max_iter: int = 100,  # Maximum update iterations (may stop earlier if converged)
) -> list[PaletteColor]:
    """
    This module uses K-Means algorithm with CIELAB to return a palette of the most representative colors of a given image
    """
    # K needs to be at least 1
    if k < 1:
        raise ValueError("k must be >= 1")

    # Convert to RGB (it probably already is, but this guarantees 3 channels).
    # img is a PIL.Image object.
    img = image.convert("RGB")

    # Use NumPy to convert the PIL image into a NumPy array of shape (H, W, 3).
    # [y, x] is the pixel position, and each pixel is an RGB vector: [r, g, b].
    # Each channel is stored as an unsigned 8-bit integer (0–255).
    rgb_u8 = np.asarray(img, dtype=np.uint8)

    # Reshape the array from (H, W, 3) into (N, 3), where N = H * W.
    # Now each row pixels[n] is one pixel: [r, g, b].
    pixels = rgb_u8.reshape(-1, 3)

    # If the image has more pixels than the maximum allowed for training,
    # randomly sample pixels to speed up K-Means training (results stay close in practice).
    if len(pixels) > sample_pixels:

        # RNG with a fixed seed for reproducibility (same sample every run).
        rng = np.random.default_rng(random_state)

        # Randomly pick 'sample_pixels' unique indices from [0, len(pixels)).
        idx = rng.choice(len(pixels), size=sample_pixels, replace=False)

        # Select only the sampled pixels (shape becomes [sample_pixels, 3]).
        train_pixels = pixels[idx]
    else:
        train_pixels = pixels # The image has less pixels than the maximum

    # Convert RGB pixels to CIELAB before clustering.
    # K-Means groups points by Euclidean distance; in CIELAB, distances correlate better with human perceived color differences than in raw RGB.
    train_lab = _to_lab(train_pixels)
    all_lab = _to_lab(pixels)

    # Create K-Means instance (parameters and model definitions) ;; uses mini batch kmeans for improved performance
    model = MiniBatchKMeans(
        n_clusters=k,
        random_state=random_state,
        n_init=n_init,
        init=init,
        batch_size=batch_size,
        max_iter=max_iter,
    )

    # Train the model on the sampled pixels (train_lab, shape: [N, 3] in CIELAB).
    # This step finds k cluster centers in Lab space and stores them in model.cluster_centers_.
    model.fit(train_lab)

    # Assign EVERY pixel in the original image (all_lab, shape: [M, 3]) to its nearest center.
    # Labels is a 1D array of length M where each value is an integer between 0 and k-1 (cluster index)
    labels = model.predict(all_lab)
    
    # Count how many pixels were assigned to each cluster index.
    # counts[i] = number of pixels whose label == i.
    counts = np.bincount(labels, minlength=k).astype(np.float64)

    # Convert counts into relative frequency (percentage of the image).
    # weights[i] is the fraction of pixels belonging to cluster i (sums to 1.0).
    weights = counts / counts.sum()

    # Variable with the centroids in LAB format
    centers = model.cluster_centers_

    # Uses a numpy function to sort itens by descending weight (frequency).
    order = np.argsort(-weights)
    
    # Sort itens by frequency order
    centers = centers[order]
    weights = weights[order]

    # Converts to the type palette colors and return
    return _centers_lab_to_palette(centers, weights)
