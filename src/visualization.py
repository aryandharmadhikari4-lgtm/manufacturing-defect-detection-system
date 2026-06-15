import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


class ResultVisualizer:

    def __init__(self):

        pass

    def create_overlay(
        self,
        original_image,
        heatmap
    ):

        heatmap_uint8 = np.uint8(
            heatmap * 255
        )

        colored_heatmap = cv2.applyColorMap(
            heatmap_uint8,
            cv2.COLORMAP_JET
        )

        overlay = cv2.addWeighted(
            original_image,
            0.7,
            colored_heatmap,
            0.3,
            0
        )

        return colored_heatmap, overlay

    def save_result(
        self,
        original_image,
        heatmap,
        label,
        score,
        save_path
    ):

        colored_heatmap, overlay = (
            self.create_overlay(
                original_image,
                heatmap
            )
        )

        fig, ax = plt.subplots(
            1,
            3,
            figsize=(15,5)
        )

        ax[0].imshow(
            cv2.cvtColor(
                original_image,
                cv2.COLOR_BGR2RGB
            )
        )

        ax[0].set_title(
            "Original"
        )

        ax[1].imshow(
            heatmap,
            cmap="jet"
        )

        ax[1].set_title(
            "Heatmap"
        )

        ax[2].imshow(
            cv2.cvtColor(
                overlay,
                cv2.COLOR_BGR2RGB
            )
        )

        ax[2].set_title(
            f"{label}\nScore={score:.2f}"
        )

        for a in ax:
            a.axis("off")

        plt.tight_layout()

        plt.savefig(
            save_path,
            bbox_inches="tight"
        )

        plt.close()