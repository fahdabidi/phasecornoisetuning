### **Noise Prefilter**

We are implementing a noise-reducing pre-filter which has lifecycle across two explicit states:

1. **Calibration State:** 
Capture frames using a "fixed" camera view with no movement to determine the noise in the environment


The Spatial Step (Finding Where the Noise Is)
To find the flat, boring areas, we need to look at the average of all the frames. We take stack of 30 initial calibration frames (tile_volume).

We squash them down into a single 2D image by averaging them (mean_frame = np.mean(tile_volume, axis=0)).

We pass that single averaged image into isolate_pure_noise_regions to calculate the spatial variance and generate the true_flat_mask.

Next we cancluate the tau for noise suppression

### FLOW
# 1. 'tile_volume' is our multiple initial frames (Shape: 30, Y, X)
# We average them into a SINGLE frame (Shape: Y, X)
mean_tile = np.mean(tile_volume, axis=0)

# 2. We pass that SINGLE frame into the function to get the spatial mask
true_flat_mask = isolate_pure_noise_regions(mean_tile, window_size=7)

# 3. We calculate the temporal spread across the MULTIPLE frames
temporal_spread = np.ptp(tile_volume, axis=0)

# 4. We apply the single-frame mask to the multi-frame spread to find tau
background_noise_spread = temporal_spread[true_flat_mask]
tau = np.percentile(background_noise_spread, 95)


import numpy as np
import cv2

def isolate_pure_noise_regions(mean_frame, window_size=5):
    """
    Calculates a dense spatial variance map to find the 'most boring' 
    (pure noise) patches of the image, ignoring both edges and soft textures.
    """
    # 1. Convert frame to 32-bit float to prevent overflow during squaring
    img_f = mean_frame.astype(np.float32)
    
    # 2. Calculate the square of the image: X^2
    img_sq = img_f ** 2
    
    # 3. Calculate the mean of the image: E[X]
    mean_img = cv2.blur(img_f, (window_size, window_size))
    
    # 4. Calculate the mean of the squares: E[X^2]
    mean_sq = cv2.blur(img_sq, (window_size, window_size))
    
    # 5. Apply the variance identity: Var(X) = E[X^2] - (E[X])^2
    # Use np.maximum to prevent floating point inaccuracies from creating tiny negative numbers
    variance_map = np.maximum(mean_sq - (mean_img ** 2), 0.0)
    
    # 6. Isolate the TRUE flat regions
    # We only want the bottom 5% of spatial variance (the most featureless patches)
    # This guarantees we avoid edges AND soft textures.
    pure_noise_threshold = np.percentile(variance_map, 5)
    
    # Create a boolean mask where True = Pure Noise Patch
    pure_noise_mask = variance_map <= pure_noise_threshold
    
    return pure_noise_mask




The output is   
2. **Active State:** 
We then use phasecorrelate during the Active state to capture the pose across two incomming frames. But for each frame we apply a vectorized suppression step before sending it to phase correlation:

def apply_adaptive_coring(frame, tau):
    # 1. Fast approximation of local energy (Difference of Gaussians)
    blur_small = cv2.GaussianBlur(frame, (3, 3), 0)
    blur_large = cv2.GaussianBlur(frame, (7, 7), 0)
    
    # Absolute difference represents the signal energy
    energy = cv2.absdiff(blur_small, blur_large).astype(np.float32)
    
    # 2. Create a smooth blending mask instead of a hard binarized threshold
    # Pixels with energy below tau get driven toward 0. 
    # Pixels above tau approach 1.0.
    mask = np.clip((energy - tau) / (energy + 1e-5), 0.0, 1.0)
    
    # 3. Apply the mask to the each frame
    # Uninteresting areas multiply by 0 (black). Features multiply by ~1 (preserved).
    filtered_frame = frame.astype(np.float32) * mask
    
    return filtered_frame

We can perform this for each frame, and then perform phasecorrelate on the two frames to determine the pose