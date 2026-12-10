"""Export the trained ResNet50 checkpoint and evaluate it on the fixed splits."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import tensorflow as tf
from tensorflow import keras

from .preprocess import CLASS_NAMES
from .train_cnn import (
    PROJECT,
    RESNET_RUN_ID,
    RUNS,
    configure_gpus,
    load_splits,
    make_model,
    manifest_hash,
)


def evaluate(model, dataset):
    loss = keras.metrics.Mean()
    cross_entropy = keras.losses.CategoricalCrossentropy(reduction="none")
    matrix = np.zeros((len(CLASS_NAMES), len(CLASS_NAMES)), dtype=int)

    @tf.function(reduce_retracing=True)
    def predict(images):
        return model(images, training=False)

    for images, labels in dataset:
        probabilities = predict(images)
        loss.update_state(cross_entropy(labels, probabilities))
        matrix += tf.math.confusion_matrix(
            tf.argmax(labels, axis=1), tf.argmax(probabilities, axis=1),
            num_classes=len(CLASS_NAMES),
        ).numpy()
    return matrix, float(loss.result())


def export_model(data_dir, output_dir):
    run_dir = output_dir / RESNET_RUN_ID
    result_path = run_dir / "result.json"
    if not result_path.is_file():
        raise ValueError(f"Train {RESNET_RUN_ID} with train_cnn before exporting")
    result = json.loads(result_path.read_text(encoding="utf-8"))
    run = RUNS[RESNET_RUN_ID]
    if result["id"] != RESNET_RUN_ID or result["config"] != asdict(run):
        raise ValueError(f"Existing run {RESNET_RUN_ID} has a different configuration")
    if result["manifest"] != manifest_hash(data_dir):
        raise ValueError("Training and evaluation must use the same split manifest")

    keras.mixed_precision.set_global_policy("float32")
    model, _ = make_model(weights=None)
    model.load_weights(run_dir / "best.weights.h5")
    datasets = load_splits(data_dir, run.batch_size, ("val", "test"))

    model_path = PROJECT / "models" / "cnn_best.keras"
    with TemporaryDirectory(prefix=".cnn-export-", dir=model_path.parent) as staging_dir:
        staged_model = Path(staging_dir) / model_path.name
        model.save(staged_model)
        exported = keras.models.load_model(staged_model, compile=False)
        val_matrix, _ = evaluate(exported, datasets["val"])
        test_matrix, test_loss = evaluate(exported, datasets["test"])
        staged_model.replace(model_path)

    print(f"Exported {RESNET_RUN_ID} to {model_path}")
    print(f"Validation accuracy: {val_matrix.trace() / val_matrix.sum():.2%}")
    print(
        f"Test accuracy: {test_matrix.trace() / test_matrix.sum():.2%} "
        f"({test_matrix.trace()}/{test_matrix.sum()}), loss {test_loss:.4f}"
    )
    print(f"Test confusion matrix (rows: true, columns: predicted): {', '.join(CLASS_NAMES)}")
    print(test_matrix)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default=PROJECT / "data", type=Path)
    parser.add_argument(
        "--output-dir",
        default=PROJECT / "runs" / "cnn",
        type=Path,
        help="Directory containing training runs",
    )
    args = parser.parse_args()
    configure_gpus()
    export_model(args.data_dir, args.output_dir)


if __name__ == "__main__":
    main()
