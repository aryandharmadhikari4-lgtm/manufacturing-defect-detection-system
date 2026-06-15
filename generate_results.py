from pathlib import Path

import cv2
import numpy as np

from PIL import Image

from torchvision import transforms

from src.inference import PatchCoreInference
from src.visualization import ResultVisualizer
PROJECT_ROOT = Path(__file__).resolve().parent

TEST_FOLDER = Path(
    r"D:\Defect Detection Dataset\screw\test"
)

OUTPUT_FOLDER = (
    PROJECT_ROOT /
    "outputs" /
    "results"
)

OUTPUT_FOLDER.mkdir(
    parents=True,
    exist_ok=True
)
transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485,0.456,0.406],
        std=[0.229,0.224,0.225]
    )
])
detector = PatchCoreInference(
    PROJECT_ROOT /
    "models" /
    "memory_bank.npy",
    index_batch_size=25_000,
    max_index_vectors=None
)

visualizer = ResultVisualizer()
for defect_type in TEST_FOLDER.iterdir():

    if not defect_type.is_dir():
        continue

    count = 0

    for image_file in defect_type.glob(
        "*.png"
    ):

        image = Image.open(
            image_file
        ).convert("RGB")

        tensor = transform(
            image
        ).unsqueeze(0)

        result = detector.predict(
            tensor
        )

        original = cv2.imread(
            str(image_file)
        )

        original = cv2.resize(
            original,
            (224,224)
        )

        save_path = (
            OUTPUT_FOLDER /
            f"{image_file.stem}_result.png"
        )

        visualizer.save_result(
            original,
            result["heatmap"],
            result["label"],
            result["score"],
            save_path
        )

        count += 1

        if count >= 5:
            break
