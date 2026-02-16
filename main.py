from PIL import Image 
from pathlib import Path
import numpy as np
from sklearn.manifold import MDS
from skimage.color import rgb2lab

from extract_palette_from_image import extract_palette_from_image, PaletteColor
from filter_palette_by_luminance import filter_palette_by_luminance
from create_color_distance_matrix import (
    create_color_distance_matrix,
)
from equalize_lab_luminance import equalize_lab_luminance


def get_images_from_folder(
    folder_path: str | Path,
    extensions: tuple[str, ...] = (".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"),
) -> list[Path]:
    """ 
    Returns a list of all path for images in a folder
    """
    folder = Path(folder_path)
    allowed = {ext.lower() for ext in extensions}

    return sorted(
        p for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in allowed
    )


def colorize_terminal_line(text: str, rgb: tuple[int, int, int]) -> str:
    """
    Paints an entire terminal line with a given RGB color (ANSI truecolor).
    """

    r, g, b = rgb
    return f"\033[38;2;{r};{g};{b}m{text}\033[0m"

def palette_to_lab(palette: list[PaletteColor]) -> np.ndarray:
    """
    Converts a PaletteColor list into an (N, 3) CIELAB array.
    """
    if not palette:
        return np.empty((0, 3), dtype=np.float64)

    # Make a (N, 3) array with numpy where each item is the rgb from "PalleteColor"
    rgb_u8 = np.array([color.rgb for color in palette], dtype=np.uint8)

    # Converts to normalized float 32 (0-1), because rgb2lab expects in this format
    rgb01 = rgb_u8.astype(np.float32) / 255.0

    # Converts from normalized rgb to LAB with skimage function, also (N, 3)
    return rgb2lab(rgb01.reshape(-1, 1, 3)).reshape(-1, 3).astype(np.float64, copy=False)

if __name__ == "__main__":

    # CONFIG PARAMETERS
    INPUT_FOLDER = "./test-images"  # Place where all the images are
    MAX_IMAGE_SIZE_SIDE = 1000  # Maximum allowed size (px) for the longest image side. Images larger than this will be resized.
    K_MEANS_K = 3 # K used in K-MEANS (recommended -> 3)
    MAX_LUMINANCE = 0.85 
    MIN_LUMINANCE = 0.15

    # Gets all images from the images folder 
    image_list = get_images_from_folder(INPUT_FOLDER)
    
    if not image_list:
        print(f"No image in folder: {INPUT_FOLDER}")
        exit(1)

    # Store the highest-weight palette color from each image.
    dominant_palette_colors: list[PaletteColor] = []
    selected_image_paths: list[Path] = []

    for img_path in image_list:

        # Open the PIL image
        img = Image.open(img_path)

        # Resize image if needed 
        img.thumbnail((MAX_IMAGE_SIZE_SIDE, MAX_IMAGE_SIZE_SIDE), resample=Image.Resampling.LANCZOS, reducing_gap=3.0)
        
        # Extract color palette from the image
        palette = extract_palette_from_image(img, k=K_MEANS_K)
        
        # Filter palette by luminance
        palette = filter_palette_by_luminance(palette, MIN_LUMINANCE, MAX_LUMINANCE)
        
        # DEBUG - Display K-Means results
        print(f"\nImage: {img_path.name}")
        for i, color in enumerate(palette, 1):
            line = f"  Color {i}: {color.hex} (weight: {color.weight:.2%})"
            print(colorize_terminal_line(line, color.rgb))

        # In case all colors are excluded
        if not palette:
            print("  No colors left after luminance filtering. Skipping this image.")
            continue

        # Select the color with the highest relative presence in this image.
        dominant_color = max(palette, key=lambda color: color.weight)
        dominant_palette_colors.append(dominant_color)
        selected_image_paths.append(img_path)

        # DEBUG - Display the color selected to represent the image
        selected_line = (
            f"  Selected dominant color for matrix: {dominant_color.hex} "
            f"(weight: {dominant_color.weight:.2%})"
        )
        print(colorize_terminal_line(selected_line, dominant_color.rgb))

    if not dominant_palette_colors:
        print("\nNo dominant colors were collected. Matrix cannot be created.")
        exit(1)

    # Converts a list of palette color to a list of LAB colors (where each is one image representation)
    dominant_palette_lab = palette_to_lab(dominant_palette_colors)

    # Convert the L* of a list of LAB colors in a single number (all equals, ignore luminance in other calc)
    lab_equalized_colors = equalize_lab_luminance(dominant_palette_lab)

    # Creates a NxN matrix of the distance between all images (use representative-color) in CIELAB DELTA E 2000
    distance_matrix_equalized = create_color_distance_matrix(lab_equalized_colors)

    # DEBUG - Shows a cut of the original distance matrix generated
    print("\nDistance matrix with L* equalized | showing 10x10 cut, .1 precision: ")
    with np.printoptions(precision=1, suppress=True):
        print(distance_matrix_equalized[:10, :10])

    # Uses Multidimensional Scaling to transform the distance matrix in a cartesian plan where each image has a correspondent [x,y]
    mds_solver = MDS(
        n_components=2,          
        dissimilarity="precomputed",
        random_state=0,         
        n_init=3,                
        max_iter=200
    )

    # Get the coords
    mds_coords = mds_solver.fit_transform(distance_matrix_equalized)

    # DEBUG - Shows a cut of the original coords generated
    print("\nMDS coordinates with L* equalized | showing 10x2 cut, .3 precision:")
    with np.printoptions(precision=3, suppress=True):
        print(mds_coords[:10, :2])

