import pandas as pd
import numpy as np
import os

def load_fer_data(csv_path):
    print("Loading dataset...")
    df = pd.read_csv(csv_path)
    
    # The pixels are space-separated strings. We need to convert them to numpy arrays.
    print("Converting pixels to arrays...")
    df['pixels'] = df['pixels'].apply(lambda pixel_str: np.fromstring(pixel_str, sep=' '))
    
    # FER2013 images are 48x48
    X = np.vstack(df['pixels'].values)
    y = df['emotion'].values
    usage = df['Usage'].values
    
    print(f"Total images loaded: {X.shape[0]}")
    return X, y, usage

if __name__ == "__main__":
    csv_file = "data/fer2013.csv"
    X, y, usage = load_fer_data(csv_file)
    
    # Save the parsed numpy arrays so you don't have to re-parse the CSV every time
    np.save("data/X_raw.npy", X)
    np.save("data/y_raw.npy", y)
    np.save("data/usage.npy", usage)
    print("Raw data saved to /data folder.")