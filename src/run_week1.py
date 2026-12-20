import os
import sys
import cv2
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(__file__))
import config
from segmentation import extract_mask

VALID_EXT = (".jpg", ".jpeg", ".png", ".webp")


def main():
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    files = sorted(f for f in os.listdir(config.DATA_DIR) if f.lower().endswith(VALID_EXT))

    for name in files:
        path = os.path.join(config.DATA_DIR, name)
        is_drawing = "cizim" in name.lower()
        img, mask, steps = extract_mask(path, is_drawing=is_drawing, return_steps=True)
        if img is None:
            print("Okunamadi:", name)
            continue

        fig, axes = plt.subplots(2, 3, figsize=(14, 6))
        axes = axes.ravel()

        axes[0].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        axes[0].set_title("Orijinal")

        for i, (title, im) in enumerate(list(steps.items())[:4], start=1):
            axes[i].imshow(im, cmap="gray")
            axes[i].set_title(title)

        overlay = img.copy()
        edge = cv2.subtract(mask, cv2.erode(mask, np.ones((3, 3), np.uint8)))
        overlay[edge > 0] = (0, 255, 0)
        axes[5].imshow(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB))
        axes[5].set_title("Nihai Maske Sınırı")

        for ax in axes:
            ax.axis("off")

        plt.suptitle(name)
        plt.tight_layout()
        base = os.path.splitext(name)[0]
        plt.savefig(os.path.join(config.OUTPUT_DIR, f"{base}_adimlar.png"), dpi=120)
        plt.close()

        cv2.imwrite(os.path.join(config.OUTPUT_DIR, f"{base}_maske.png"), mask)
        print(f"{name}: maske doluluk orani = {(mask > 0).mean():.2%}")


if __name__ == "__main__":
    main()
