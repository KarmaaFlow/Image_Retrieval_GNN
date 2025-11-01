import numpy as np
import json
import os
from PIL import Image
import matplotlib.pyplot as plt

FEATURES_DIR = "features"

def verify_alignment(sample_count=5):
    # Load all necessary files
    features = np.load(os.path.join(FEATURES_DIR, "caltech_features.npy"))
    labels = np.load(os.path.join(FEATURES_DIR, "labels.npy"))
    image_paths = np.load(os.path.join(FEATURES_DIR, "image_paths.npy"), allow_pickle=True)

    with open(os.path.join(FEATURES_DIR, "class_mapping.json"), "r") as f:
        class_mapping = json.load(f)
    inv_class_mapping = {v: k for k, v in class_mapping.items()}

    # Verify basic stats
    print(f"Total features: {features.shape}")
    print(f"Total labels: {len(labels)}")
    print(f"Total image paths: {len(image_paths)}")

    # Check all arrays are aligned
    assert len(features) == len(labels) == len(image_paths), "❌ Mismatch between data lengths!"
    print("✅ All files are aligned in length.")

    # Pick random samples to visually confirm alignment
    indices = np.random.choice(len(labels), sample_count, replace=False)
    for idx in indices:
        img_path = image_paths[idx]
        label = labels[idx]
        class_name = inv_class_mapping[label]

        print(f"\n🖼 Image path: {img_path}")
        print(f"➡ Label: {label} ({class_name})")

        # Try opening and displaying image
        try:
            img = Image.open(img_path)
            plt.imshow(img)
            plt.title(f"Label: {class_name}")
            plt.axis("off")
            plt.show()
        except Exception as e:
            print(f"⚠️ Could not open image {img_path}: {e}")

if __name__ == "__main__":
    verify_alignment()
