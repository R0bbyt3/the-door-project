import numpy as np
from skimage.color import deltaE_ciede2000

def create_color_distance_matrix(lab_colors: np.ndarray) -> np.ndarray:
    """
    Builds an NxN DeltaE CIEDE2000 distance matrix from a palette list.

    Matrix index i/j corresponds directly to palette[i]/palette[j].
    """

    # Create a (NxN) array where each item is the DeltaE (human percieve color distance) between two items.
    distances = deltaE_ciede2000(lab_colors[:, None, :], lab_colors[None, :, :]).astype(np.float64, copy=False)

    # Make sure that every (i,i) item has 0 distance (just in case of any noise)
    np.fill_diagonal(distances, 0.0)

    return distances
