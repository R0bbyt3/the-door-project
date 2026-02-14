from PIL import Image 
from pathlib import Path
from extract_image_palette import extract_palette_from_image, PaletteColor


def filter_palette_by_luminance(
    palette: list[PaletteColor],
    min_luminance: float = 0.0,
    max_luminance: float = 1.0,
) -> list[PaletteColor]:
    """
    Filters palette colors by luminance range and renormalizes weights.
    """
    
    # List for approved colors
    filtered = []
    
    # For each existing color
    for color in palette:
        r, g, b = color.rgb
        luminance = 0.2126 * (r / 255) + 0.7152 * (g / 255) + 0.0722 * (b / 255)
        
        if min_luminance <= luminance <= max_luminance:
            filtered.append(color)
    
    # Renormalize weights
    if filtered:
        total_weight = sum(c.weight for c in filtered)
        if total_weight > 0:
            filtered = [
                PaletteColor(hex=c.hex, rgb=c.rgb, weight=c.weight / total_weight)
                for c in filtered
            ]
    
    return filtered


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

    for img_path in image_list:

        # Open the PIL image
        img = Image.open(img_path)

        # Resize image if needed 
        img.thumbnail((MAX_IMAGE_SIZE_SIDE, MAX_IMAGE_SIZE_SIDE), resample=Image.Resampling.LANCZOS, reducing_gap=3.0)
        
        # Extract color palette from the image
        palette = extract_palette_from_image(img, k=3)
        
        # Filter palette by luminance
        palette = filter_palette_by_luminance(palette, MIN_LUMINANCE, MAX_LUMINANCE)
        
        # Display results
        print(f"\nImage: {img_path.name}")
        for i, color in enumerate(palette, 1):
            line = f"  Color {i}: {color.hex} (weight: {color.weight:.2%})"
            print(colorize_terminal_line(line, color.rgb))

