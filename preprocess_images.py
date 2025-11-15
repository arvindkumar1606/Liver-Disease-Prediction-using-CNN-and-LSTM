import os
from PIL import Image
import numpy as np
from tensorflow.keras.preprocessing import image

# Image target size used in training and inference
IMG_SIZE = (224, 224)

def load_images(dataset_path, convert_to_rgb=True, normalize=True, verbose=True):
    X, y, class_names = [], [], []

    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"Dataset folder not found: {dataset_path}")

    classes = sorted([d for d in os.listdir(dataset_path) if os.path.isdir(os.path.join(dataset_path, d))])
    if verbose:
        print(f"Found classes: {classes}")

    for idx, cls in enumerate(classes):
        class_names.append(cls)
        img_folder = os.path.join(dataset_path, cls, "image")
        if not os.path.exists(img_folder):
            if verbose:
                print(f"Warning: Folder not found for class '{cls}': {img_folder}. Skipping.")
            continue

        loaded_count = 0
        for fname in os.listdir(img_folder):
            file_path = os.path.join(img_folder, fname)
            if not os.path.isfile(file_path):
                continue
            ext = os.path.splitext(fname)[1].lower()
            if ext not in ('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'):
                continue

            try:
                img = Image.open(file_path)
                if convert_to_rgb:
                    img = img.convert("RGB")
                img = img.resize(IMG_SIZE, resample=Image.BILINEAR)  # use bilinear resampling for quality
                arr = np.array(img, dtype=np.float32)
                if normalize:
                    arr /= 255.0
                X.append(arr)
                y.append(idx)
                loaded_count += 1
            except Exception as e:
                print(f"Failed to load image {file_path}: {e}")

        if loaded_count == 0 and verbose:
            print(f"Warning: No images loaded for class '{cls}'.")

    X = np.array(X)
    y = np.array(y)
    if verbose:
        print(f"Total images loaded: {X.shape[0]}")

    return X, y, class_names

def preprocess_image(img_path, target_size=IMG_SIZE):
    # Load image using keras utilities for consistency
    img = image.load_img(img_path, target_size=target_size)
    img_array = image.img_to_array(img).astype(np.float32)
    img_array /= 255.0  # normalize exactly as training

    # Expand dims to have shape (1, height, width, channel)
    img_array = np.expand_dims(img_array, axis=0)

    return img_array
