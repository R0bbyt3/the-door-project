import numpy as np

def equalize_lab_luminance(
    lab_colors: np.ndarray,
    *,
    target_l: float | None = None,
) -> tuple[np.ndarray, float]:
    """
    Return a LAB copy where all colors share the same CIELAB L* value.
    """

    # Luminance target
    if target_l is None:
        # Get the mean as the value
        target_l = float(np.mean(lab_colors[:, 0]))

    # Ensure that the value don't cross L* pratical limit
    target_l = float(np.clip(target_l, 0.0, 100.0))

    # Clone the original array
    adjusted_lab = lab_colors.copy()

    # Change the numbers
    adjusted_lab[:, 0] = target_l

    print(f"\n All colors normalized to L*={target_l:.2f}).")
    
    return adjusted_lab