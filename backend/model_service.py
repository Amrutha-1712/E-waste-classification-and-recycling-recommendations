from __future__ import annotations

import json
from pathlib import Path
from threading import Lock
from typing import Any

import numpy as np
from PIL import Image, ImageOps

from .component_info import COMPONENT_INFO


ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "best_ewaste_model.keras"
CLASS_INDICES_PATH = ARTIFACTS_DIR / "class_indices.json"
THRESHOLD_PATH = ARTIFACTS_DIR / "rejection_threshold.json"
UNKNOWN_LABEL = "Unknown or Unrecognized Component"
EXPECTED_MODEL_NAME = "EfficientNetV2S_ewaste"
IMAGE_SIZE = 384
REJECTION_SCORE_VERSION = "confidence_margin_v1"

_lock = Lock()
_classifier: "Classifier | None" = None


class ModelUnavailableError(RuntimeError):
    pass


def prediction_quality(scores: Any) -> np.ndarray:
    probabilities = np.asarray(scores)
    if (
        probabilities.ndim != 2
        or probabilities.shape[1] < 2
        or not np.isfinite(probabilities).all()
    ):
        raise ValueError(
            "Prediction scores must be a finite matrix with at least two classes."
        )
    top_two = np.partition(probabilities, -2, axis=1)[:, -2:]
    confidence = top_two.max(axis=1)
    margin = top_two[:, 1] - top_two[:, 0]
    return (confidence + margin) / 2.0


class Classifier:
    def __init__(
        self, model: Any, class_names: list[str], rejection_threshold: float
    ) -> None:
        self.model = model
        self.class_names = class_names
        self.rejection_threshold = rejection_threshold

    def predict(self, image: Image.Image) -> dict[str, Any]:
        import tensorflow as tf

        oriented = ImageOps.exif_transpose(image).convert("RGB")
        resized = tf.image.resize_with_pad(
            np.asarray(oriented, dtype=np.float32), IMAGE_SIZE, IMAGE_SIZE
        ).numpy()
        prediction_batch = np.stack(
            (resized, np.flip(resized, axis=1)), axis=0
        )
        predictions = np.asarray(
            self.model.predict(prediction_batch, verbose=0)
        )
        if predictions.shape != (2, len(self.class_names)):
            raise ModelUnavailableError(
                "The model output does not match its class mapping."
            )
        scores = predictions.mean(axis=0)

        index = int(np.argmax(scores))
        confidence = float(scores[index])
        quality = float(prediction_quality(scores[np.newaxis, :])[0])
        is_known = quality >= self.rejection_threshold
        return {
            "component": self.class_names[index] if is_known else UNKNOWN_LABEL,
            "predicted_component": self.class_names[index],
            "confidence": confidence,
            "decision_score": quality,
            "classification_status": "classified" if is_known else "unknown",
            "recommendation": None,
        }


def get_classifier() -> Classifier:
    global _classifier
    if _classifier is not None:
        return _classifier

    with _lock:
        if _classifier is not None:
            return _classifier

        missing = [
            path.name for path in (MODEL_PATH, CLASS_INDICES_PATH, THRESHOLD_PATH)
            if not path.is_file()
        ]
        if missing:
            raise ModelUnavailableError(
                "A trained model is not available. Missing artifacts: "
                + ", ".join(missing)
                + ". Run the documented training command first."
            )

        try:
            import tensorflow as tf

            model = tf.keras.models.load_model(MODEL_PATH, compile=False)
            class_indices = json.loads(
                CLASS_INDICES_PATH.read_text(encoding="utf-8")
            )
            threshold_data = json.loads(THRESHOLD_PATH.read_text(encoding="utf-8"))
            threshold = float(threshold_data["threshold"])
        except (OSError, ValueError, KeyError, TypeError) as error:
            raise ModelUnavailableError(
                "The saved model artifacts could not be loaded."
            ) from error

        if (
            not isinstance(class_indices, dict)
            or not class_indices
            or set(class_indices) != {str(index) for index in range(len(class_indices))}
            or not all(isinstance(name, str) for name in class_indices.values())
            or not 0.0 <= threshold <= 1.0
        ):
            raise ModelUnavailableError("The saved class mapping or threshold is invalid.")

        class_names = [
            class_indices[str(index)] for index in range(len(class_indices))
        ]
        if (
            len(class_names) != len(COMPONENT_INFO)
            or set(class_names) != set(COMPONENT_INFO)
        ):
            raise ModelUnavailableError(
                "The saved class mapping does not match the 11 supported components. "
                "Retrain the model to generate compatible artifacts."
            )
        output_shape = getattr(model, "output_shape", None)
        if (
            not isinstance(output_shape, tuple)
            or not output_shape
            or output_shape[-1] != len(class_names)
        ):
            raise ModelUnavailableError(
                "The saved model output does not match its class mapping. "
                "Retrain the model to generate compatible artifacts."
            )
        if getattr(model, "name", None) != EXPECTED_MODEL_NAME:
            raise ModelUnavailableError(
                "The saved model is not the required EfficientNetV2S classifier. "
                "Retrain the model to generate compatible artifacts."
            )
        if threshold_data.get("score_version") != REJECTION_SCORE_VERSION:
            raise ModelUnavailableError(
                "The saved rejection threshold uses an outdated scoring method. "
                "Retrain the model to generate compatible artifacts."
            )
        _classifier = Classifier(model, class_names, threshold)
        return _classifier
