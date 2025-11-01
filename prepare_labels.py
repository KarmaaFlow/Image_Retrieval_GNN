import os
import numpy as np
import json

# -----------------------------
# CONFIG
# -----------------------------
DATASET_DIR = "data/caltech-101"   # Path to your dataset
FEATURES_DIR = "features"          # Where features & paths are stored

# -----------------------------
# MAIN FUNCTION
# -----------------------------
def generate_labels():
    # Load image paths from your saved .npy
    image_paths_path = os.path.join(FEATURES_DIR, "image_paths.npy")

    if not os.path.exists(image_paths_path):
        raise FileNotFoundError(f"{image_paths_path} not found. Run feature_extraction.py first.")

    image_paths = np.load(image_paths_path, allow_pickle=True)

    # Extract class names from the folder structure
    class_names = sorted(list({os.path.basename(os.path.dirname(path)) for path in image_paths}))
    class_to_idx = {cls_name: idx for idx, cls_name in enumerate(class_names)}

    # Generate numeric labels for each image path
    labels = np.array([class_to_idx[os.path.basename(os.path.dirname(path))] for path in image_paths])

    # Save the labels
    labels_path = os.path.join(FEATURES_DIR, "labels.npy")
    np.save(labels_path, labels)
    print(f"[✅] Saved labels to {labels_path}")

    # Save class mapping as JSON for easy reference
    class_map_path = os.path.join(FEATURES_DIR, "class_mapping.json")
    with open(class_map_path, "w") as f:
        json.dump(class_to_idx, f, indent=4)
    print(f"[✅] Saved class mapping to {class_map_path}")

    print(f"[ℹ️] Total classes: {len(class_names)}")
    print(f"[ℹ️] Example mapping: {list(class_to_idx.items())[:5]}")

# -----------------------------
# ENTRY POINT
# -----------------------------
if __name__ == "__main__":
    generate_labels()
