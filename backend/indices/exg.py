import numpy as np

def compute_exg(image: np.ndarray) -> np.ndarray:
    """
    Excess Green (ExG).
    Formula: 2*G - R - B
    Biomass proxy and ground cover estimation.
    """
    # Normalized RGB
    R_norm, G_norm, B_norm = normalize_rgb(image)
    
    exg = 2 * G_norm - R_norm - B_norm
    return exg

def compute_exgr(image: np.ndarray) -> np.ndarray:
    """
    Excess Green Minus Red (ExGR).
    Formula: ExG - (1.4*R - G)
    Effective for canopy segmentation.
    """
    R_norm, G_norm, B_norm = normalize_rgb(image)
    exg = 2 * G_norm - R_norm - B_norm
    
    exgr = exg - (1.4 * R_norm - G_norm)
    return exgr

def normalize_rgb(image: np.ndarray):
    """
    Helper to normalize RGB channels.
    """
    img_sum = image.sum(axis=-1).astype(float)
    # Avoid division by zero
    img_sum[img_sum == 0] = 1.0
    
    R_norm = image[..., 0] / img_sum
    G_norm = image[..., 1] / img_sum
    B_norm = image[..., 2] / img_sum
    
    return R_norm, G_norm, B_norm
