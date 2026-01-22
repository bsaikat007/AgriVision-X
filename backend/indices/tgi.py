import numpy as np

def compute_tgi(image: np.ndarray) -> np.ndarray:
    """
    Triangular Greenness Index (TGI).
    Formula: -0.5 * (190 * (R - G) - 120 * (R - B))
    Approximates chlorophyll concentration using RGB geometry.
    Note: Wave-lengths (λ) used are R=670nm, G=550nm, B=480nm.
    """
    R = image[..., 0].astype(float)
    G = image[..., 1].astype(float)
    B = image[..., 2].astype(float)
    
    # Formula based on triangular area
    tgi = -0.5 * (190 * (R - G) - 120 * (R - B))
    
    # Normalize result (optional/recommended for visualization)
    return tgi
