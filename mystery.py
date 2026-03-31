from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageOps

from main import (
    compute_region_energies,
    fft_image,
    plot_energies,
    process_image,
)


def plot_spectrum_masks(
    image_np, magnitude_spectrum, file_name, low_bound=15, mid_bound=60
):
    plt.figure(figsize=(10, 5))

    plt.subplot(121)
    plt.imshow(image_np, cmap="magma")
    plt.title("Original Image")
    plt.axis("off")

    plt.subplot(122)
    plt.imshow(magnitude_spectrum, cmap="magma")

    # define center of image
    h, w = magnitude_spectrum.shape
    cx, cy = w // 2, h // 2

    # low bound
    circ_low = plt.Circle(
        (cx, cy),
        low_bound,
        color="cyan",
        fill=False,
        linewidth=2,
        label="Low-Mid Boundary",
    )
    # mid boundary circle
    circ_mid = plt.Circle(
        (cx, cy),
        mid_bound,
        color="lime",
        fill=False,
        linewidth=2,
        label="Mid-High Boundary",
    )

    ax = plt.gca()
    ax.add_patch(circ_low)
    ax.add_patch(circ_mid)

    plt.title("Magnitude Spectrum w/ FFT Regions Overlay")
    plt.legend()
    # plt.axis("off")
    plt.suptitle(file_name)
    plt.savefig(f"./plots/{file_name}_spectrum.png", dpi=300)
    plt.show()


def main():
    file_names = []
    # set path for processed imgs
    path_variable = Path("./mystery_textures")
    output_dir = Path("./mystery_textures_processed")
    output_dir.mkdir(exist_ok=True)

    # iterate through texture folder and resize / grayscale them
    for file in path_variable.glob("*.jpg"):
        processed_img = process_image(file)
        save_path = output_dir / file.name

        processed_img.save(save_path)
        print(f"Saved: {save_path}")

    for file in output_dir.glob("*.jpg"):
        with Image.open(file) as img:
            image_np = np.array(img)

        result = fft_image(image_np)  # compute magnitude spectrum and fshift
        magnitude_spectrum = result[0]

        # plots (image vs magnitude spectrum)
        file_name = Path(file).stem
        file_names.append(file_name)

        plot_spectrum_masks(image_np, magnitude_spectrum, file_name)


if __name__ == "__main__":
    main()
