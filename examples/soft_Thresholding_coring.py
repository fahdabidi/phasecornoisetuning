import numpy as np
import cv2

# Assume 'tau' is our learned noise spread (e.g., 12.0) from the Calibration Phase
tau = 12.0 

def apply_adaptive_coring(frame_tile, tau):
    # 1. Fast approximation of local energy (Difference of Gaussians)
    blur_small = cv2.GaussianBlur(frame_tile, (3, 3), 0)
    blur_large = cv2.GaussianBlur(frame_tile, (7, 7), 0)
    
    # Absolute difference represents the signal energy
    energy = cv2.absdiff(blur_small, blur_large).astype(np.float32)
    
    # 2. Create a smooth blending mask instead of a hard binarized threshold
    # Pixels with energy below tau get driven toward 0. 
    # Pixels above tau approach 1.0.
    mask = np.clip((energy - tau) / (energy + 1e-5), 0.0, 1.0)
    
    # 3. Apply the mask to the original tile
    # Uninteresting areas multiply by 0 (black). Features multiply by ~1 (preserved).
    filtered_tile = frame_tile.astype(np.float32) * mask
    
    return filtered_tile