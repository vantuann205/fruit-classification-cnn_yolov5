import argparse
import hashlib
import json
import platform
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import tensorflow as tf
from tensorflow import keras

from .preprocess import CLASS_NAMES, IMG_SIZE, build_keras_datasets


PROJECT = Path(__file__).resolve().parents[1]
SEED = 42
HEAD_LR = 1e-3
HEAD_EPOCHS = 2
RESNET_RUN_ID = "R01"


@dataclass(frozen=True)
class Run:
    backbone: str
    batch_size: int
    fine_lr: float
    fine_epochs: int
    last_layers: int


RUNS = {
    RESNET_RUN_ID: Run("ResNet50", 16, 3e-5, 3, 32),
}


def make_model(weights):
    shape = (IMG_SIZE, IMG_SIZE, 3)
    inputs = keras.Input(shape=shape, dtype="float32", name="rgb_pixels")
    backbone = keras.applications.ResNet50(
        input_shape=shape, include_top=False, weights=weights
    )
    bgr = keras.ops.flip(inputs, axis=-1)
    features = keras.layers.Rescaling(
        1, offset=[-103.939, -116.779, -123.68], dtype="float32"
    )(bgr)

    backbone.trainable = False
    features = backbone(features, training=False)
    features = keras.layers.GlobalAveragePooling2D()(features)
    features = keras.layers.Dropout(0.2)(features)
    outputs = keras.layers.Dense(
        len(CLASS_NAMES), activation="softmax", dtype="float32", name="fruit_probability"
    )(features)
    return keras.Model(inputs, outputs, name="fruit_resnet50"), backbone


def load_splits(data_dir, batch_size, splits):
    datasets, classes = build_keras_datasets(
        data_dir, batch_size=batch_size, seed=SEED, splits=splits, rescale=False
    )
    if classes != list(CLASS_NAMES) or set(datasets) != set(splits):
        raise ValueError(f"Expected splits {splits} with classes {CLASS_NAMES} in {data_dir}")
    return datasets


def manifest_hash(data_dir):
    manifest = (data_dir / "split_manifest.csv").read_text(encoding="utf-8")
    return hashlib.sha256(manifest.encode("utf-8")).hexdigest()


class LogEpochs(keras.callbacks.Callback):
    def __init__(self, stage, journal, checkpoint=None):
        super().__init__()
        self.stage = stage
        self.journal = journal
        self.checkpoint = checkpoint
        self.best = None

    def on_epoch_end(self, epoch, logs=None):
        row = {"epoch": epoch + 1, "stage": self.stage}
        row.update({key: float(value) for key, value in logs.items()})
        if not all(np.isfinite(row[key]) for key in ("loss", "val_loss", "val_accuracy")):
            raise RuntimeError(f"Non-finite metrics at epoch {epoch + 1}")
        with self.journal.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row) + "\n")
        if self.checkpoint and (self.best is None or validation_score(row) > validation_score(self.best)):
            self.model.save_weights(self.checkpoint)
            self.best = row


def validation_score(epoch):
    return epoch["val_accuracy"], -epoch["val_loss"]


def train(run_id, data_dir, output_dir, environment):
    run = RUNS[run_id]
    run_dir = output_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    result = run_dir / "result.json"
    if result.exists():
        completed = json.loads(result.read_text(encoding="utf-8"))
        if completed["config"] != asdict(run) or completed["manifest"] != manifest_hash(data_dir):
            raise ValueError(f"Existing run {run_id} has a different configuration or manifest")
        print(f"Using completed run {run_id} from {run_dir}", flush=True)
        return
    journal = run_dir / "epochs.jsonl"
    journal.write_text("", encoding="utf-8")
    checkpoint = run_dir / "best.weights.h5"

    keras.backend.clear_session()
    keras.utils.set_random_seed(SEED)
    keras.mixed_precision.set_global_policy("float32")
    print(f"\n{run_id} {run}", flush=True)
    started = perf_counter()
    datasets = load_splits(data_dir, run.batch_size, ("train", "val"))
    keras.mixed_precision.set_global_policy(environment["precision"])
    model, backbone = make_model(weights="imagenet")

    def fit(lr, first_epoch, last_epoch, logger):
        model.compile(
            optimizer=keras.optimizers.Adam(lr),
            loss=keras.losses.CategoricalCrossentropy(),
            metrics=[keras.metrics.CategoricalAccuracy(name="accuracy")],
            jit_compile=False,
        )
        model.fit(
            datasets["train"], validation_data=datasets["val"],
            initial_epoch=first_epoch, epochs=last_epoch, callbacks=[logger], verbose=2,
        )

    fit(HEAD_LR, 0, HEAD_EPOCHS, LogEpochs("Head", journal))
    backbone.trainable = True
    first_trainable = len(backbone.layers) - run.last_layers
    trainable_layers = []
    for index, layer in enumerate(backbone.layers):
        layer.trainable = index >= first_trainable and not isinstance(
            layer, keras.layers.BatchNormalization
        )
        if layer.trainable_weights:
            trainable_layers.append(layer.name)
    logger = LogEpochs("Fine-tune", journal, checkpoint)
    fit(run.fine_lr, HEAD_EPOCHS, HEAD_EPOCHS + run.fine_epochs, logger)

    summary = {
        "id": run_id, "config": asdict(run), "best": logger.best,
        "trainable_layers": trainable_layers, "seconds": perf_counter() - started,
        "environment": environment, "manifest": manifest_hash(data_dir),
        "epochs": [json.loads(line) for line in journal.read_text(encoding="utf-8").splitlines()],
    }
    temporary = result.with_suffix(".tmp")
    temporary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    temporary.replace(result)


def configure_gpus():
    devices = tf.config.list_physical_devices("GPU")
    for gpu in devices:
        tf.config.experimental.set_memory_growth(gpu, True)
    return devices


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default=PROJECT / "data", type=Path)
    parser.add_argument("--output-dir", default=PROJECT / "runs" / "cnn", type=Path)
    parser.add_argument("--run", choices=RUNS, action="append")
    args = parser.parse_args()

    devices = configure_gpus()
    environment = {
        "os": platform.release(), "python": platform.python_version(),
        "tensorflow": tf.__version__, "keras": keras.__version__,
        "device": tf.config.experimental.get_device_details(devices[0])["device_name"] if devices else "CPU",
        "precision": "mixed_float16" if devices else "float32",
    }
    print(environment, flush=True)
    for run_id in args.run or [RESNET_RUN_ID]:
        train(run_id, args.data_dir, args.output_dir, environment)


if __name__ == "__main__":
    main()
