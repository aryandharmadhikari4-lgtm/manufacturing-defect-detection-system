import argparse
from pathlib import Path

from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from src.memory_bank import MemoryBank


class ImageDataset(Dataset):

    def __init__(self, image_dir, transform):
        self.image_paths = sorted(
            path for path in Path(image_dir).iterdir()
            if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
        )
        self.transform = transform

        if not self.image_paths:
            raise FileNotFoundError(f"No images found in {image_dir}")

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, index):
        image = Image.open(self.image_paths[index]).convert("RGB")
        return self.transform(image)


def main():
    parser = argparse.ArgumentParser(
        description="Build and save the PatchCore memory bank."
    )
    parser.add_argument(
        "--image-dir",
        default="D:/Defect Detection Dataset/screw/train/good",
        help="Folder containing normal/good training images."
    )
    parser.add_argument(
        "--output",
        default="models/memory_bank.npy",
        help="Where to save the generated memory bank."
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
        help="Number of images processed at once."
    )
    parser.add_argument(
        "--max-patches",
        type=int,
        default=None,
        help="Maximum number of patch embeddings to keep in the memory bank."
    )
    parser.add_argument(
        "--random-seed",
        type=int,
        default=42,
        help="Random seed used when sampling patch embeddings."
    )
    args = parser.parse_args()

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    dataset = ImageDataset(args.image_dir, transform)
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False
    )

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    memory_bank = MemoryBank(
        max_patches=args.max_patches,
        random_seed=args.random_seed
    )
    memory_bank.build(dataloader)
    memory_bank.save(output_path)


if __name__ == "__main__":
    main()
