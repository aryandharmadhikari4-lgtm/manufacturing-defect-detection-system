import sys
from pathlib import Path

from PIL import Image
from torchvision import transforms

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if __package__ is None:
    sys.path.append(str(PROJECT_ROOT))

from src.inference import PatchCoreInference

transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485,0.456,0.406],
        std=[0.229,0.224,0.225]
    )
])

image_path = Path("D:/Defect Detection Dataset/screw/test/good/001.png")
memory_bank_path = PROJECT_ROOT / "models" / "memory_bank.npy"

if not image_path.exists():
    raise FileNotFoundError(f"Missing test image: {image_path}")

if not memory_bank_path.exists():
    raise FileNotFoundError(f"Missing memory bank: {memory_bank_path}")

image = Image.open(image_path).convert("RGB")

image_tensor = transform(image)

image_tensor = image_tensor.unsqueeze(0)

detector = PatchCoreInference(
    memory_bank_path
)

result = detector.predict(
    image_tensor
)

print(
    "Prediction:",
    result["label"]
)

print(
    "Anomaly Score:",
    result["score"]
)
