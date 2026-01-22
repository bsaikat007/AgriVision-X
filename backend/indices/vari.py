import numpy as np

def compute_vari(image: np.ndarray) -> np.ndarray:
    """
    Visible Atmospherically Resistant Index (VARI).
    Formula: (G - R) / (G + R - B)
    Robust against illumination variation and atmospheric haze.
    """
    R = image[..., 0].astype(float)
    G = image[..., 1].astype(float)
    B = image[..., 2].astype(float)
    
    numerator = G - R
    denominator = G + R - B
    
    # Avoid division by zero
    vari = np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator != 0)
    return vari
