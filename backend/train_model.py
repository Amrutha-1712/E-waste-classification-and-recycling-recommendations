from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps

from .component_info import COMPONENT_INFO
from .dataset_tools import (
    ARTIFACTS_DIR,
    DATASET_ROOT,
    IMAGE_EXTENSIONS,
    PROJECT_ROOT,
    build_split_manifest,
    resolve_split_root,
    save_split_manifest,
)
from .model_service import REJECTION_SCORE_VERSION, prediction_quality

IMAGE_SIZE = 384
ARCHITECTURES = ("EfficientNetV2S",)


def _tensorflow():
    try:
        import tensorflow as tf
    except ImportError as error:
        raise RuntimeError(
            "TensorFlow is required. Install project requirements before training."
        ) from error
    return tf


def _validate_class_names(class_names: list[str]) -> None:
    if (
        len(class_names) != len(COMPONENT_INFO)
        or set(class_names) != set(COMPONENT_INFO)
    ):
        raise RuntimeError(
            "Dataset classes do not match the 11 supported components. "
            f"Expected {sorted(COMPONENT_INFO)}, found {sorted(class_names)}."
        )


def build_classifier(architecture: str, class_count: int, learning_rate: float = 1e-3):
    tf = _tensorflow()
    if architecture != "EfficientNetV2S":
        raise ValueError(f"Unsupported architecture: {architecture}")
    backbone = tf.keras.applications.EfficientNetV2S(
        include_top=False,
        weights="imagenet",
        input_shape=(IMAGE_SIZE, IMAGE_SIZE, 3),
    )

    backbone.trainable = False
    inputs = tf.keras.Input(shape=(IMAGE_SIZE, IMAGE_SIZE, 3))
    augmented = tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal"),
            tf.keras.layers.RandomRotation(0.06),
            tf.keras.layers.RandomZoom(0.1),
            tf.keras.layers.RandomContrast(0.1),
        ],
        name="train_only_augmentation",
    )(inputs)
    prepared = tf.keras.applications.efficientnet_v2.preprocess_input(augmented)

    features = backbone(prepared, training=False)
    features = tf.keras.layers.GlobalAveragePooling2D()(features)
    features = tf.keras.layers.Dropout(0.3)(features)
    outputs = tf.keras.layers.Dense(
        class_count,
        activation="softmax",
        kernel_regularizer=tf.keras.regularizers.l2(1e-4),
    )(features)
    model = tf.keras.Model(inputs, outputs, name=f"{architecture}_ewaste")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model, backbone


def _dataset_from_records(records: list[dict[str, Any]], batch_size: int, training: bool):
    tf = _tensorflow()
    paths = []
    for record in records:
        path = Path(record["path"])
        paths.append(str(path if path.is_absolute() else PROJECT_ROOT / path))
    labels = [record["label"] for record in records]
    dataset = tf.data.Dataset.from_tensor_slices((paths, labels))

    def load_image(path, label):
        def decode_oriented_image(path_value):
            image_path = path_value.decode("utf-8")
            with Image.open(image_path) as source:
                return np.asarray(
                    ImageOps.exif_transpose(source).convert("RGB"), dtype=np.uint8
                )

        image = tf.numpy_function(decode_oriented_image, [path], tf.uint8)
        image.set_shape((None, None, 3))
        image = tf.image.resize_with_pad(image, IMAGE_SIZE, IMAGE_SIZE)
        return tf.cast(image, tf.float32), label

    dataset = dataset.map(load_image, num_parallel_calls=tf.data.AUTOTUNE)
    if training:
        dataset = dataset.shuffle(
            min(len(records), 4096), reshuffle_each_iteration=True
        )
    return dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)


def _predict_mirrored_average(model: Any, images: Any) -> np.ndarray:
    image_batch = np.asarray(images)
    mirrored_batch = np.flip(image_batch, axis=2)
    predictions = np.asarray(
        model.predict(np.concatenate((image_batch, mirrored_batch)), verbose=0)
    )
    batch_size = len(image_batch)
    if predictions.ndim != 2 or len(predictions) != batch_size * 2:
        raise ValueError("Model predictions do not match the original/mirrored image batch.")
    return (predictions[:batch_size] + predictions[batch_size:]) / 2.0


def _select_rejection_threshold(
    scores: np.ndarray,
    y_true: list[int],
    target_accuracy: float = 1.0,
    minimum_coverage: float = 0.5,
) -> tuple[float, float, int, bool]:
    probabilities = np.asarray(scores)
    labels = np.asarray(y_true, dtype=int)
    if (
        probabilities.ndim != 2
        or probabilities.shape[0] != len(labels)
        or probabilities.shape[0] == 0
        or not np.isfinite(probabilities).all()
    ):
        raise ValueError("Validation scores must be a non-empty finite matrix matching labels.")
    if (
        not 0.0 <= target_accuracy <= 1.0
        or not 0.0 < minimum_coverage <= 1.0
    ):
        raise ValueError("Accuracy and coverage targets must be between 0 and 1.")

    predictions = probabilities.argmax(axis=1)
    confidences = prediction_quality(probabilities)
    minimum_count = math.ceil(len(labels) * minimum_coverage)
    thresholds = sorted({0.0, *confidences.tolist()}, reverse=True)
    candidates: list[tuple[float, float, int]] = []
    for threshold in thresholds:
        accepted = confidences >= threshold
        accepted_count = int(accepted.sum())
        if accepted_count < minimum_count:
            continue
        accuracy = float(np.mean(predictions[accepted] == labels[accepted]))
        candidates.append((threshold, accuracy, accepted_count))

    target_candidates = [
        candidate for candidate in candidates if candidate[1] >= target_accuracy
    ]
    if target_candidates:
        threshold = min(
            target_candidates, key=lambda candidate: candidate[0]
        )[0]
    else:
        threshold = max(
            candidates, key=lambda candidate: (candidate[1], candidate[2])
        )[0]

    accepted = confidences >= threshold
    accepted_count = int(accepted.sum())
    accuracy = float(np.mean(predictions[accepted] == labels[accepted]))
    return threshold, accuracy, accepted_count, accuracy >= target_accuracy


def _evaluate(
    model: Any,
    training_data,
    validation_data,
    class_names: list[str],
    output_dir: Path,
    architecture: str,
) -> dict[str, Any]:
    from sklearn.metrics import classification_report, confusion_matrix

    y_true: list[int] = []
    probabilities: list[np.ndarray] = []
    for images, labels in validation_data:
        probabilities.extend(_predict_mirrored_average(model, images))
        y_true.extend(np.asarray(labels, dtype=int).tolist())

    scores = np.asarray(probabilities)
    predicted = scores.argmax(axis=1)
    report = classification_report(
        y_true,
        predicted,
        labels=list(range(len(class_names))),
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    training_metrics = model.evaluate(training_data, verbose=0, return_dict=True)

    threshold, accepted_accuracy, accepted_count, target_met = (
        _select_rejection_threshold(scores, y_true)
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    matrix = confusion_matrix(
        y_true, predicted, labels=list(range(len(class_names)))
    )
    np.savetxt(output_dir / f"{architecture}_confusion_matrix.csv", matrix, fmt="%d", delimiter=",")
    metrics = {
        "architecture": architecture,
        "training_accuracy": float(training_metrics["accuracy"]),
        "validation_accuracy": float(np.mean(predicted == np.asarray(y_true))),
        "validation_macro_f1": float(report["macro avg"]["f1-score"]),
        "validation_accepted_accuracy": accepted_accuracy,
        "validation_coverage": accepted_count / len(y_true),
        "rejection_target_accuracy": 1.0,
        "rejection_minimum_coverage": 0.5,
        "rejection_target_met": target_met,
        "per_class": {
            name: report[name] for name in class_names
        },
        "classification_report": report,
        "confusion_matrix": matrix.tolist(),
        "rejection_threshold": threshold,
        "threshold_selection": (
            "Selected on validation data using top-class confidence and the gap to "
            "the runner-up class; it is not an out-of-distribution guarantee."
        ),
        "held_out_test_status": "not_used_for_threshold_or_model_selection",
    }
    (output_dir / f"{architecture}_validation_report.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    (output_dir / "rejection_threshold.json").write_text(
        json.dumps(
            {
                "threshold": threshold,
                "score_version": REJECTION_SCORE_VERSION,
                "selection": metrics["threshold_selection"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    try:
        import matplotlib.pyplot as plt

        figure, axis = plt.subplots(figsize=(13, 11))
        image = axis.imshow(matrix, cmap="Greens")
        figure.colorbar(image, ax=axis)
        axis.set(
            xticks=range(len(class_names)),
            yticks=range(len(class_names)),
            xticklabels=class_names,
            yticklabels=class_names,
            xlabel="Predicted",
            ylabel="Actual",
            title=f"{architecture} validation confusion matrix",
        )
        plt.setp(axis.get_xticklabels(), rotation=90, ha="right")
        figure.tight_layout()
        figure.savefig(output_dir / f"{architecture}_confusion_matrix.png", dpi=150)
        plt.close(figure)
    except ImportError as error:
        raise RuntimeError("Matplotlib is required to save the confusion-matrix plot.") from error
    return metrics


def _validation_macro_f1_callback(validation_data, class_count: int):
    tf = _tensorflow()
    from sklearn.metrics import f1_score

    class ValidationMacroF1(tf.keras.callbacks.Callback):
        best_score = 0.0

        def on_epoch_end(self, _epoch, logs=None):
            _ = _epoch
            y_true: list[int] = []
            y_pred: list[int] = []
            for images, labels in validation_data:
                scores = _predict_mirrored_average(self.model, images)
                y_true.extend(np.asarray(labels, dtype=int).tolist())
                y_pred.extend(scores.argmax(axis=1).tolist())
            score = float(
                f1_score(
                    y_true,
                    y_pred,
                    labels=list(range(class_count)),
                    average="macro",
                    zero_division=0,
                )
            )
            self.best_score = max(self.best_score, score)
            if logs is not None:
                logs["val_macro_f1"] = score

    return ValidationMacroF1()


def _evaluate_held_out_test(
    model: Any,
    test_data,
    class_names: list[str],
    rejection_threshold: float,
    output_dir: Path,
    architecture: str,
) -> dict[str, Any]:
    from sklearn.metrics import classification_report, confusion_matrix

    y_true: list[int] = []
    probabilities: list[np.ndarray] = []
    for images, labels in test_data:
        probabilities.extend(_predict_mirrored_average(model, images))
        y_true.extend(np.asarray(labels, dtype=int).tolist())

    scores = np.asarray(probabilities)
    labels = np.asarray(y_true)
    predicted = scores.argmax(axis=1)
    decision_scores = prediction_quality(scores)
    accepted = decision_scores >= rejection_threshold
    report = classification_report(
        y_true,
        predicted,
        labels=list(range(len(class_names))),
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(
        y_true, predicted, labels=list(range(len(class_names)))
    )
    accepted_accuracy = (
        float(np.mean(predicted[accepted] == labels[accepted]))
        if accepted.any()
        else None
    )
    result = {
        "status": "evaluated_held_out_test",
        "architecture": architecture,
        "images_tested": len(y_true),
        "top1_accuracy": float(np.mean(predicted == labels)),
        "macro_f1": float(report["macro avg"]["f1-score"]),
        "accepted_accuracy": accepted_accuracy,
        "coverage": float(np.mean(accepted)),
        "rejected_images": int((~accepted).sum()),
        "rejection_threshold_from_validation": rejection_threshold,
        "per_class": {name: report[name] for name in class_names},
        "classification_report": report,
        "confusion_matrix": matrix.tolist(),
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / f"{architecture}_held_out_test_report.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    np.savetxt(
        output_dir / f"{architecture}_held_out_test_confusion_matrix.csv",
        matrix,
        fmt="%d",
        delimiter=",",
    )
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(13, 11))
    image = axis.imshow(matrix, cmap="Greens")
    figure.colorbar(image, ax=axis)
    axis.set(
        xticks=range(len(class_names)),
        yticks=range(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        xlabel="Predicted",
        ylabel="Actual",
        title=f"{architecture} held-out test confusion matrix",
    )
    plt.setp(axis.get_xticklabels(), rotation=90, ha="right")
    figure.tight_layout()
    figure.savefig(
        output_dir / f"{architecture}_held_out_test_confusion_matrix.png", dpi=150
    )
    plt.close(figure)
    return result


def run_benchmark(
    architecture: str,
    batch_size: int = 8,
    steps: int = 3,
    dataset_root: Path = DATASET_ROOT,
    train_fraction: float = 0.8,
) -> dict[str, Any]:
    tf = _tensorflow()
    class_count = len(COMPONENT_INFO)
    model, _ = build_classifier(architecture, class_count=class_count)
    images = tf.random.uniform(
        (batch_size, IMAGE_SIZE, IMAGE_SIZE, 3), minval=0, maxval=255
    )
    labels = tf.random.uniform(
        (batch_size,), minval=0, maxval=class_count, dtype=tf.int32
    )
    model.train_on_batch(images, labels)
    model.predict(images, verbose=0)
    started = time.perf_counter()
    for _ in range(steps):
        model.train_on_batch(images, labels)
    elapsed = time.perf_counter() - started
    seconds_per_batch = elapsed / steps
    inference_started = time.perf_counter()
    for _ in range(steps):
        model.predict(images, verbose=0)
    inference_seconds = (time.perf_counter() - inference_started) / steps
    raw_root = resolve_split_root(dataset_root, "Raw Data")
    raw_image_count = sum(
        1
        for path in raw_root.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    train_images = round(raw_image_count * train_fraction)
    estimated_epoch_seconds = seconds_per_batch * math.ceil(train_images / batch_size)
    return {
        "architecture": architecture,
        "tensorflow_version": tf.__version__,
        "devices": [device.name for device in tf.config.list_physical_devices()],
        "batch_size": batch_size,
        "measured_steps": steps,
        "seconds_per_batch": seconds_per_batch,
        "images_per_second": batch_size / seconds_per_batch,
        "inference_seconds_per_image": inference_seconds / batch_size,
        "inference_images_per_second": batch_size / inference_seconds,
        "estimated_seconds_per_epoch": estimated_epoch_seconds,
        "estimate_scope": "model-only synthetic batches; excludes image loading and validation",
    }


def train_architecture(
    architecture: str,
    manifest: dict[str, Any],
    output_dir: Path,
    batch_size: int,
    head_epochs: int,
    fine_tune_epochs: int,
    early_stopping_patience: int = 8,
) -> dict[str, Any]:
    tf = _tensorflow()
    _validate_class_names(manifest["class_names"])
    train_data = _dataset_from_records(manifest["train"], batch_size, True)
    validation_data = _dataset_from_records(manifest["validation"], batch_size, False)
    model, backbone = build_classifier(architecture, len(manifest["class_names"]))
    model_path = output_dir / f"{architecture}.keras"
    macro_f1_callback = _validation_macro_f1_callback(
        validation_data, len(manifest["class_names"])
    )
    checkpoint = tf.keras.callbacks.ModelCheckpoint(
        model_path,
        monitor="val_macro_f1",
        save_best_only=True,
        mode="max",
    )
    early_stop = tf.keras.callbacks.EarlyStopping(
        monitor="val_macro_f1",
        mode="max",
        patience=early_stopping_patience,
        min_delta=0.001,
        restore_best_weights=True,
    )
    reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss", factor=0.25, patience=2, min_lr=1e-6
    )
    model.fit(
        train_data,
        validation_data=validation_data,
        epochs=head_epochs,
        callbacks=[macro_f1_callback, checkpoint, early_stop, reduce_lr],
    )
    initial_best = macro_f1_callback.best_score

    backbone.trainable = True
    for layer in backbone.layers[:-30]:
        layer.trainable = False
    for layer in backbone.layers:
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False
    fine_tune_checkpoint = tf.keras.callbacks.ModelCheckpoint(
        model_path,
        monitor="val_macro_f1",
        save_best_only=True,
        mode="max",
        initial_value_threshold=initial_best,
    )
    fine_tune_macro_f1_callback = _validation_macro_f1_callback(
        validation_data, len(manifest["class_names"])
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    fine_tune_early_stop = tf.keras.callbacks.EarlyStopping(
        monitor="val_macro_f1",
        mode="max",
        patience=early_stopping_patience,
        min_delta=0.001,
        restore_best_weights=True,
    )
    fine_tune_reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss", factor=0.25, patience=2, min_lr=1e-7
    )
    model.fit(
        train_data,
        validation_data=validation_data,
        epochs=fine_tune_epochs,
        callbacks=[
            fine_tune_macro_f1_callback,
            fine_tune_checkpoint,
            fine_tune_early_stop,
            fine_tune_reduce_lr,
        ],
    )

    best_model = tf.keras.models.load_model(model_path, compile=False)
    best_model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    metrics = _evaluate(
        best_model,
        train_data,
        validation_data,
        manifest["class_names"],
        output_dir,
        architecture,
    )
    return {"model_path": str(model_path), "metrics": metrics}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the EfficientNetV2S component classifier.")
    parser.add_argument(
        "--architecture", choices=ARCHITECTURES, default="EfficientNetV2S"
    )
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--benchmark-steps", type=int, default=3)
    parser.add_argument("--head-epochs", type=int, default=10)
    parser.add_argument("--fine-tune-epochs", type=int, default=12)
    parser.add_argument("--early-stopping-patience", type=int, default=8)
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--test-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dataset-root", type=Path, default=DATASET_ROOT)
    parser.add_argument("--output-dir", type=Path, default=ARTIFACTS_DIR)
    args = parser.parse_args()

    if (
        not 0.0 < args.validation_fraction < 1.0
        or not 0.0 < args.test_fraction < 1.0
        or args.validation_fraction + args.test_fraction >= 1.0
    ):
        parser.error(
            "validation and test fractions must be positive and sum to less than 1."
        )
    if args.early_stopping_patience < 1:
        parser.error("--early-stopping-patience must be at least 1.")

    tf = _tensorflow()
    tf.keras.utils.set_random_seed(args.seed)
    architectures = (args.architecture,)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.benchmark:
        results = [
            run_benchmark(
                architecture,
                args.batch_size,
                args.benchmark_steps,
                args.dataset_root,
                1.0 - args.validation_fraction - args.test_fraction,
            )
            for architecture in architectures
        ]
        (args.output_dir / "cpu_benchmark.json").write_text(
            json.dumps(results, indent=2), encoding="utf-8"
        )
        print(json.dumps(results, indent=2))
        return

    manifest = build_split_manifest(
        dataset_root=args.dataset_root,
        validation_fraction=args.validation_fraction,
        test_fraction=args.test_fraction,
        seed=args.seed,
    )
    _validate_class_names(manifest["class_names"])
    save_split_manifest(manifest, args.output_dir / "split_manifest.json")
    (args.output_dir / "class_names.json").write_text(
        json.dumps(manifest["class_names"], indent=2), encoding="utf-8"
    )
    class_indices = {
        str(label): class_name
        for label, class_name in enumerate(manifest["class_names"])
    }
    (args.output_dir / "class_indices.json").write_text(
        json.dumps(class_indices, indent=2), encoding="utf-8"
    )
    results = [
        train_architecture(
            architecture,
            manifest,
            args.output_dir,
            args.batch_size,
            args.head_epochs,
            args.fine_tune_epochs,
            args.early_stopping_patience,
        )
        for architecture in architectures
    ]
    best = max(
        results,
        key=lambda item: item["metrics"]["validation_macro_f1"],
    )
    best_path = Path(best["model_path"])
    destination = args.output_dir / "best_ewaste_model.keras"
    if best_path != destination:
        import shutil

        shutil.copyfile(best_path, destination)
    test_data = _dataset_from_records(manifest["test"], args.batch_size, False)
    best_test_metrics = _evaluate_held_out_test(
        tf.keras.models.load_model(destination, compile=False),
        test_data,
        manifest["class_names"],
        best["metrics"]["rejection_threshold"],
        args.output_dir,
        best["metrics"]["architecture"],
    )
    (args.output_dir / "rejection_threshold.json").write_text(
        json.dumps(
            {
                "threshold": best["metrics"]["rejection_threshold"],
                "score_version": REJECTION_SCORE_VERSION,
                "selection": best["metrics"]["threshold_selection"],
                "validation_accepted_accuracy": best["metrics"][
                    "validation_accepted_accuracy"
                ],
                "validation_coverage": best["metrics"]["validation_coverage"],
                "target_accuracy_met": best["metrics"]["rejection_target_met"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(json.dumps({"architectures": results, "selected_model_test": best_test_metrics}, indent=2))


if __name__ == "__main__":
    main()
