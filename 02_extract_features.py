import numpy as np
from skimage.feature import hog
import time

def extract_hog_features(X_raw):
    print("Extracting HOG features... (This might take a few minutes)")
    start_time = time.time()
    
    hog_features = []
    # Loop through each flattened image, reshape to 48x48, and apply HOG
    for i in range(X_raw.shape[0]):
        img = X_raw[i].reshape(48, 48)
        
        # Calculate HOG
        fd = hog(img, orientations=8, pixels_per_cell=(8, 8),
                 cells_per_block=(2, 2), visualize=False)
        
        hog_features.append(fd)
        
        if (i+1) % 5000 == 0:
            print(f"Processed {i+1} images...")

    print(f"Finished in {round(time.time() - start_time, 2)} seconds.")
    return np.array(hog_features)

if __name__ == "__main__":
    X_raw = np.load("data/X_raw.npy")
    
    # For testing your pipeline quickly, you might want to slice the data
    # e.g., X_raw = X_raw[:5000] 
    
    X_hog = extract_hog_features(X_raw)
    np.save("data/X_features.npy", X_hog)
    print(f"Feature extraction complete. Shape: {X_hog.shape}")