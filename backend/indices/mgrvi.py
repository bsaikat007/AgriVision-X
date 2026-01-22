import numpy as np

def compute_mgrvi(image: np.ndarray) -> np.ndarray:
    """
    Modified Green Red Vegetation Index (MGRVI).
    Formula: (G^2 - R^2) / (G^2 + R^2)
    Enhanced sensitivity to vegetation dominance over soil.
    """
    R = image[..., 0].astype(float)
    G = image[..., 1].astype(float)
    
    numerator = np.square(G) - np.square(R)
    denominator = np.square(G) + np.square(R)
    
    # Avoid division by zero
    mgrvi = np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator != 0)
    return mgrvi
