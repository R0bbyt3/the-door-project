from extract_palette_from_image import PaletteColor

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

        # Approximates perceived brightness by computing Rec.709 luma from normalized sRGB (no linearization)
        luminance = 0.2126 * (r / 255) + 0.7152 * (g / 255) + 0.0722 * (b / 255)

        # Verifies if color is in the desired range
        if min_luminance <= luminance <= max_luminance:
            filtered.append(color)
    
    # Renormalize weights 
    if filtered:
        # Compute total weight of all colors
        total_weight = sum(color.weight for color in filtered)

        # Normalize weights to sum to 1 (only if total is valid)
        if total_weight > 0:
            filtered = [
                PaletteColor(
                    hex=color.hex,
                    rgb=color.rgb,
                    weight=color.weight / total_weight  # normalized weight
                )
                for color in filtered
            ]

    
    return filtered
