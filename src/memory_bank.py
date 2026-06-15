import numpy as np
import torch
from tqdm import tqdm

try:
    from .feature_extractor import FeatureExtractor
except ImportError:
    from feature_extractor import FeatureExtractor


class MemoryBank:

    def __init__(self, max_patches=None, random_seed=42):

        self.memory_bank = []
        self.max_patches = max_patches
        self.random_seed = random_seed

        self.feature_extractor = FeatureExtractor()

        self.device = torch.device(
            "cuda" if torch.cuda.is_available()
            else "cpu"
        )

        self.feature_extractor.to(self.device)

    def add_features(self, patch_embeddings):

        self.memory_bank.append(
            patch_embeddings
        )

    def build(self, dataloader):

        print("Building Memory Bank...")

        self.feature_extractor.eval()

        with torch.no_grad():

            for images in tqdm(dataloader):

                images = images.to(self.device)

                patches = self.feature_extractor.extract_patch_embeddings(
                    images
                )

                self.add_features(
                    patches
                )

        self.memory_bank = np.concatenate(
            self.memory_bank,
            axis=0
        )
        self.memory_bank = self._sample_memory_bank(self.memory_bank)

        print(
            "Memory Bank Shape:",
            self.memory_bank.shape
        )

        return self.memory_bank

    def save(self, path):

        np.save(path, self.memory_bank)

        print(f"Saved Memory Bank to {path}")

    def load(self, path):

        self.memory_bank = np.load(path)

        print(
            "Loaded Memory Bank:",
            self.memory_bank.shape
        )

        return self.memory_bank

    def _sample_memory_bank(self, memory_bank):
        if (
            self.max_patches is None
            or self.max_patches <= 0
            or memory_bank.shape[0] <= self.max_patches
        ):
            return memory_bank

        rng = np.random.default_rng(self.random_seed)
        indices = rng.choice(
            memory_bank.shape[0],
            size=self.max_patches,
            replace=False
        )
        indices.sort()

        print(
            "Sampled Memory Bank:",
            f"{memory_bank.shape[0]} -> {self.max_patches} patches"
        )

        return memory_bank[indices]
