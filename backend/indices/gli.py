import numpy as np

def compute_gli(image: np.ndarray) -> np.ndarray:
    """
    Green Leaf Index (GLI).
    Formula: (2*G - R - B) / (2*G + R + B)
    Distinguishes living green vegetation from soil and residue.
    """
    R = image[..., 0].astype(float)
    G = image[..., 1].astype(float)
    B = image[..., 2].astype(float)
    
    numerator = 2 * G - R - B
    denominator = 2 * G + R + B
    
    # Avoid division by zero
    gli = np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator != 0)
    return gli
