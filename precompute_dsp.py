"""
Precompute DSP features for all images in the KTH-TIPS2 dataset.
Saves to a JSON file that the dataset loader can read instead of
recomputing features every epoch.

Usage:
    python precompute_dsp.py --data_root ./KTH-TIPS2-b
    # Creates dsp_features.json in the current directory
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from extract_features import extract_all_features


def main():
    parser = argparse.ArgumentParser(description="Precompute DSP features")
    parser.add_argument("--data_root", type=str, required=True)
    parser.add_argument("--img_size", type=int, default=200)
    parser.add_argument("--output", type=str, default="dsp_features.json")
    args = parser.parse_args()

    root = Path(args.data_root)
    extensions = {".png", ".jpg", ".jpeg"}

    # find all images
    all_images = sorted([p for p in root.rglob("*") if p.suffix.lower() in extensions])
    print(f"Found {len(all_images)} images")

    features = {}
    start = time.time()

    for i, path in enumerate(all_images):
        img = Image.open(path)
        img = ImageOps.grayscale(img)
        if img.size != (args.img_size, args.img_size):
            img = img.resize((args.img_size, args.img_size), Image.BILINEAR)
        img_np = np.array(img, dtype=np.float32)

        feat = extract_all_features(img_np)
        # store with path relative to data_root as key
        rel_path = str(path.relative_to(root))
        features[rel_path] = feat.tolist()

        if (i + 1) % 100 == 0:
            elapsed = time.time() - start
            rate = (i + 1) / elapsed
            remaining = (len(all_images) - i - 1) / rate
            print(
                f"  {i + 1}/{len(all_images)}  ({rate:.1f} img/s, ~{remaining:.0f}s remaining)"
            )

    elapsed = time.time() - start
    print(f"\nDone: {len(features)} images in {elapsed:.1f}s")

    with open(args.output, "w") as f:
        json.dump(features, f)
    print(f"Saved to {args.output}")


if __name__ == "__main__":
    main()
