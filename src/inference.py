import cv2
import faiss
import numpy as np
import torch

from src.feature_extractor import FeatureExtractor


class PatchCoreInference:

    def __init__(
        self,
        memory_bank_path,
        index_batch_size=25_000,
        max_index_vectors=None,
        random_seed=42,
        normal_threshold=2.63,
        unknown_threshold=3.35
    ):
        self.index_batch_size = index_batch_size
        self.max_index_vectors = max_index_vectors
        self.random_seed = random_seed
        self.normal_threshold = normal_threshold
        self.unknown_threshold = unknown_threshold

        self.device = torch.device(
            "cuda" if torch.cuda.is_available()
            else "cpu"
        )

        print(f"Using device: {self.device}")

        self.feature_extractor = FeatureExtractor()
        self.feature_extractor.to(self.device)
        self.feature_extractor.eval()

        memory_bank = np.load(
            memory_bank_path,
            mmap_mode="r"
        )

        print(
            f"Memory Bank Loaded: {memory_bank.shape}"
        )

        if (
            self.max_index_vectors is not None
            and self.max_index_vectors > 0
            and memory_bank.shape[0] > self.max_index_vectors
        ):
            rng = np.random.default_rng(self.random_seed)
            indices = rng.choice(
                memory_bank.shape[0],
                size=self.max_index_vectors,
                replace=False
            )
            indices.sort()
            memory_bank = memory_bank[indices]
            print(
                "Sampled Memory Bank:",
                f"{indices.size} vectors"
            )

        self.build_faiss_index(
            memory_bank
        )

    def build_faiss_index(
        self,
        memory_bank
    ):

        if memory_bank.ndim != 2:
            raise ValueError(
                "Memory bank must be a 2D array of patch embeddings; "
                f"got shape {memory_bank.shape}"
            )

        feature_dim = memory_bank.shape[1]

        self.index = faiss.IndexFlatL2(
            feature_dim
        )

        for start in range(
            0,
            memory_bank.shape[0],
            self.index_batch_size
        ):
            end = min(
                start + self.index_batch_size,
                memory_bank.shape[0]
            )

            batch = np.array(
                memory_bank[start:end],
                dtype=np.float32,
                copy=True,
                order="C"
            )

            self.index.add(
                batch
            )

        print(
            f"FAISS Index Created with {self.index.ntotal} vectors"
        )

    def extract_features(
        self,
        image_tensor
    ):

        image_tensor = image_tensor.to(
            self.device
        )

        with torch.no_grad():

            patches = (
                self.feature_extractor
                .extract_patch_embeddings(
                    image_tensor
                )
            )

        print(
            f"Patch Embeddings Shape: {patches.shape}"
        )

        return patches.astype(
            np.float32
        )

    def compute_patch_distances(
        self,
        patch_embeddings
    ):

        distances, _ = self.index.search(
            patch_embeddings,
            1
        )

        # FAISS returns squared L2 distance
        distances = np.sqrt(
            np.maximum(
                distances,
                0
            )
        )

        distances = distances.squeeze()

        print(
            f"Distance Min: {distances.min():.4f}"
        )

        print(
            f"Distance Max: {distances.max():.4f}"
        )

        print(
            f"Distance Mean: {distances.mean():.4f}"
        )

        return distances

    def anomaly_score(
        self,
        patch_distances
    ):

        k = min(
            20,
            len(patch_distances)
        )

        topk = np.sort(
            patch_distances
        )[-k:]

        score = np.mean(
            topk
        )

        return float(score)

    def classify_score(
        self,
        score,
        normal_threshold=None,
        unknown_threshold=None
    ):
        normal_threshold = (
            self.normal_threshold
            if normal_threshold is None
            else normal_threshold
        )
        unknown_threshold = (
            self.unknown_threshold
            if unknown_threshold is None
            else unknown_threshold
        )

        if score <= normal_threshold:
            return "NORMAL", (0, 255, 0)
        if score <= unknown_threshold:
            return "DEFECTIVE", (0, 0, 255)
        return "UNKNOWN OBJECT", (0, 165, 255)

    def generate_heatmap(
        self,
        patch_distances
    ):

        num_patches = len(
            patch_distances
        )

        grid_size = int(
            np.sqrt(num_patches)
        )

        heatmap = patch_distances.reshape(
            grid_size,
            grid_size
        )

        heatmap = cv2.resize(
            heatmap,
            (224, 224),
            interpolation=cv2.INTER_CUBIC
        )

        heatmap = cv2.GaussianBlur(
            heatmap,
            (21, 21),
            0
        )

        heatmap = (
            heatmap - np.min(heatmap)
        ) / (
            np.max(heatmap)
            - np.min(heatmap)
            + 1e-8
        )

        # Remove weak activations
        heatmap[
            heatmap < 0.6
        ] = 0

        return heatmap

    def overlay_heatmap(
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
            0.85,
            colored_heatmap,
            0.15,
            0
        )

        return overlay

    def predict(
        self,
        image_tensor,
        threshold=None,
        unknown_threshold=None
    ):

        patch_embeddings = (
            self.extract_features(
                image_tensor
            )
        )

        patch_distances = (
            self.compute_patch_distances(
                patch_embeddings
            )
        )

        score = self.anomaly_score(
            patch_distances
        )

        heatmap = self.generate_heatmap(
            patch_distances
        )

        label, label_color = self.classify_score(
            score,
            normal_threshold=threshold,
            unknown_threshold=unknown_threshold
        )

        print(
            f"Final Score: {score:.4f}"
        )

        return {
            "score": score,
            "label": label,
            "label_color": label_color,
            "heatmap": heatmap,
            "patch_distances": patch_distances
        }
