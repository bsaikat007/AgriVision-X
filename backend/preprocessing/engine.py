import cv2
import numpy as np

def preprocess_image(image_path: str) -> np.ndarray:
    """
    Load and preprocess RGB image.
    """
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError("Could not read image.")
    
    # Convert BGR (OpenCV default) to RGB
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    # Color Balance / Normalization
    image = normalize_color(image)
    
    # Shadow Suppression
    image = suppress_shadows(image)
    
    # Adaptive Histogram Equalization
    image = apply_clahe(image)
    
    return image

def normalize_color(image: np.ndarray) -> np.ndarray:
    """
    Simple white balance / color normalization.
    """
    result = image.astype(float)
    for i in range(3):
        avg = np.mean(result[..., i])
        if avg != 0:
            result[..., i] = result[..., i] * (128.0 / avg)
    
    return np.clip(result, 0, 255).astype(np.uint8)

def apply_clahe(image: np.ndarray) -> np.ndarray:
    """
    Adaptive histogram equalization for contrast enhancement.
    """
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    lab[..., 0] = clahe.apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)

def suppress_shadows(image: np.ndarray) -> np.ndarray:
    """
    Suppresses shadows by boosting brightness in dark regions in LAB space.
    """
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    
    # Simple shadow mask based on L channel threshold
    shadow_mask = cv2.threshold(l, 50, 255, cv2.THRESH_BINARY_INV)[1]
    
    # Dilate mask to smooth transitions
    kernel = np.ones((5, 5), np.uint8)
    shadow_mask = cv2.dilate(shadow_mask, kernel, iterations=1)
    
    # Boost L channel in shadow areas
    l = l.astype(float)
    l[shadow_mask > 0] *= 1.4 # Boost by 40%
    l = np.clip(l, 0, 255).astype(np.uint8)
    
    lab = cv2.merge((l, a, b))
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
