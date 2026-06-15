import os
from pathlib import Path

import numpy as np
from PIL import Image
from torchvision import transforms


class PatchCoreEvaluator:

    def __init__(self, detector):

        self.detector = detector

        self.scores = []
        self.labels = []

        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

    def process_image(
        self,
        image_path,
        label
    ):

        image = Image.open(
            image_path
        ).convert("RGB")

        tensor = self.transform(
            image
        )

        tensor = tensor.unsqueeze(0)

        result = self.detector.predict(
            tensor
        )

        self.scores.append(
            result["score"]
        )

        self.labels.append(
            label
        )

    def evaluate_dataset(
        self,
        test_folder
    ):

        test_folder = Path(
            test_folder
        )

        print(
            f"Evaluating: {test_folder}"
        )

        for defect_type in os.listdir(
            test_folder
        ):

            defect_path = (
                test_folder /
                defect_type
            )

            if not defect_path.is_dir():
                continue

            if defect_type == "good":
                label = 0
            else:
                label = 1

            print(
                f"Processing {defect_type}"
            )

            for image_file in defect_path.glob(
                "*.png"
            ):

                self.process_image(
                    image_file,
                    label
                )

        return (
            np.array(self.labels),
            np.array(self.scores)
        )

    def get_threshold(
        self,
        percentile=95
    ):

        normal_scores = []

        for score, label in zip(
            self.scores,
            self.labels
        ):

            if label == 0:
                normal_scores.append(
                    score
                )

        threshold = np.percentile(
            normal_scores,
            percentile
        )

        return threshold

    def _confusion_matrix(self, y_true, y_pred):
        tp = int(np.sum((y_true == 1) & (y_pred == 1)))
        tn = int(np.sum((y_true == 0) & (y_pred == 0)))
        fp = int(np.sum((y_true == 0) & (y_pred == 1)))
        fn = int(np.sum((y_true == 1) & (y_pred == 0)))

        return np.array([[tn, fp], [fn, tp]])

    def _precision(self, y_true, y_pred):
        tp = np.sum((y_true == 1) & (y_pred == 1))
        fp = np.sum((y_true == 0) & (y_pred == 1))
        return float(tp / (tp + fp)) if (tp + fp) else 0.0

    def _recall(self, y_true, y_pred):
        tp = np.sum((y_true == 1) & (y_pred == 1))
        fn = np.sum((y_true == 1) & (y_pred == 0))
        return float(tp / (tp + fn)) if (tp + fn) else 0.0

    def _f1(self, precision, recall):
        return float((2 * precision * recall) / (precision + recall)) if (precision + recall) else 0.0

    def _roc_auc(self, y_true, y_scores):
        y_true = np.asarray(y_true).astype(int)
        y_scores = np.asarray(y_scores).astype(float)

        pos = np.sum(y_true == 1)
        neg = np.sum(y_true == 0)
        if pos == 0 or neg == 0:
            return 0.0

        order = np.argsort(y_scores)
        sorted_scores = y_scores[order]
        sorted_true = y_true[order]

        ranks = np.empty(len(sorted_scores), dtype=float)
        i = 0
        while i < len(sorted_scores):
            j = i
            while j + 1 < len(sorted_scores) and sorted_scores[j + 1] == sorted_scores[i]:
                j += 1
            avg_rank = (i + j + 2) / 2.0
            ranks[i:j + 1] = avg_rank
            i = j + 1

        sum_pos_ranks = np.sum(ranks[sorted_true == 1])
        auc = (sum_pos_ranks - pos * (pos + 1) / 2.0) / (pos * neg)
        return float(auc)

    def compute_metrics(self):

        y_true = np.array(
            self.labels
        )

        y_scores = np.array(
            self.scores
        )

        threshold = self.get_threshold()

        y_pred = (
            y_scores > threshold
        ).astype(int)

        precision = self._precision(
            y_true,
            y_pred
        )

        recall = self._recall(
            y_true,
            y_pred
        )

        metrics = {

            "Threshold":
            threshold,

            "AUROC":
            self._roc_auc(
                y_true,
                y_scores
            ),

            "Precision":
            precision,

            "Recall":
            recall,

            "F1":
            self._f1(
                precision,
                recall
            ),

            "ConfusionMatrix":
            self._confusion_matrix(
                y_true,
                y_pred
            )
        }

        return metrics
