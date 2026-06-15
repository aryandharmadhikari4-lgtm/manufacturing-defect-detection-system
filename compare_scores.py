from pathlib import Path

from PIL import Image
from torchvision import transforms

from src.inference import PatchCoreInference

# --------------------------
# Load Model
# --------------------------

detector = PatchCoreInference(
    "models/memory_bank.npy",
    index_batch_size=25_000,
    max_index_vectors=None
)

# --------------------------
# Transform
# --------------------------

transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485,0.456,0.406],
        std=[0.229,0.224,0.225]
    )
])

# --------------------------
# Images to Test
# --------------------------

images = [

    r"D:\Defect Detection Dataset\screw\test\good\001.png",

    r"D:\Defect Detection Dataset\screw\test\scratch_head\001.png",

    r"D:\Defect Detection Dataset\screw\test\thread_side\001.png",

    r"D:\Defect Detection Dataset\screw\test\manipulated_front\001.png"

]

# --------------------------
# Run Predictions
# --------------------------

for image_path in images:

    image = Image.open(
        image_path
    ).convert("RGB")

    image_tensor = transform(
        image
    ).unsqueeze(0)

    result = detector.predict(
        image_tensor
    )

    print("\n---------------------")
    print(Path(image_path).parent.name)
    print(Path(image_path).name)
    print(
        f"Score: {result['score']:.4f}"
    )
    print(
        f"Prediction: {result['label']}"
    )
