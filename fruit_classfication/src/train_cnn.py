"""Fine-tune ImageNet CNNs on the repository's fixed fruit dataset splits."""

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


@dataclass(frozen=True)
class Run:
    backbone: str
    batch_size: int
    fine_lr: float
    fine_epochs: int
    last_layers: int


RUNS = {
    "M00": Run("MobileNetV2", 32, 0, 0, 0),
    "M01": Run("MobileNetV2", 32, 1e-5, 3, 20),
    "M02": Run("MobileNetV2", 32, 3e-5, 3, 20),
    "M03": Run("MobileNetV2", 16, 3e-5, 3, 20),
    "M04": Run("MobileNetV2", 32, 3e-5, 3, 40),
    "M05": Run("MobileNetV2", 32, 3e-5, 5, 40),
    "R01": Run("ResNet50", 16, 3e-5, 3, 32),
}


def make_model(architecture, weights):
    shape = (IMG_SIZE, IMG_SIZE, 3)
    inputs = keras.Input(shape=shape, dtype="float32", name="rgb_pixels")
    if architecture == "MobileNetV2":
        backbone = keras.applications.MobileNetV2(
            input_shape=shape, include_top=False, weights=weights
        )
        features = keras.layers.Rescaling(1 / 127.5, offset=-1, dtype="float32")(inputs)
    else:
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
    return keras.Model(inputs, outputs, name=f"fruit_{architecture.lower()}"), backbone


def load_splits(data_dir, batch_size, splits):
    datasets, classes = build_keras_datasets(
        data_dir, batch_size=batch_size, seed=SEED, splits=splits, rescale=False
    )
    if classes != list(CLASS_NAMES) or set(datasets) != set(splits):
        raise ValueError(f"Expected splits {splits} with classes {CLASS_NAMES} in {data_dir}")
    return datasets


def manifest_hash(data_dir):
    # Normalize line endings so the manifest hash agrees across Git checkouts.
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
    model, backbone = make_model(run.backbone, weights="imagenet")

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

    logger = LogEpochs("Head", journal, checkpoint if not run.fine_epochs else None)
    fit(HEAD_LR, 0, HEAD_EPOCHS, logger)
    trainable_layers = []
    if run.fine_epochs:
        backbone.trainable = True
        first_trainable = len(backbone.layers) - run.last_layers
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


def write_report(path, results, winner, model_path, val_accuracy, matrix, test_loss, data_dir):
    counts = [
        sum(len(list((data_dir / split / label).glob("*.jpg"))) for label in CLASS_NAMES)
        for split in ("train", "val", "test")
    ]
    lines = [
        "# Thực nghiệm CNN phân loại trái cây", "",
        f"Dùng split cố định trong `data/` ({counts[0]:,} train, {counts[1]:,} validation, "
        f"{counts[2]:,} test). Ánh xạ lớp `Buoi=0`, `Hong=1`, `dudu=2`.",
        f"SHA-256 của `split_manifest.csv` với xuống dòng LF `{winner['manifest']}`.", "",
        "Mọi lần chạy khởi tạo backbone từ ImageNet, seed 42, ảnh RGB resize bilinear "
        "224 × 224, Adam, categorical cross-entropy và dropout 0,2. Tập train dùng lật ngang, "
        "xoay ±25°, zoom 0–20%, chỉnh sáng ±25% và tương phản ±20%.",
        "Head được huấn luyện 2 epoch với LR `1e-3`. Khi fine-tune, chỉ phần cuối backbone "
        "được mở băng và các lớp BatchNormalization giữ nguyên trọng số lẫn thống kê.", "",
        "## Hyperparameter và kết quả validation", "",
        "| Run | Backbone | Batch | LR head | LR fine-tune | Epoch head + fine-tune | "
        "Số lớp cuối xét mở băng | Số lớp backbone có trọng số được cập nhật | "
        "Epoch tốt nhất | Val accuracy | Val loss | Thời gian (s) | Thiết bị / dtype |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in results:
        config = row["config"]
        best = row["best"]
        environment = row["environment"]
        lr = f"{config['fine_lr']:.0e}" if config["fine_epochs"] else "—"
        lines.append(
            f"| {row['id']} | {config['backbone']} | {config['batch_size']} | 1e-3 | {lr} | "
            f"{HEAD_EPOCHS} + {config['fine_epochs']} | {config['last_layers']} | "
            f"{len(row['trainable_layers'])} | {best['epoch']} | {best['val_accuracy']:.2%} | "
            f"{best['val_loss']:.4f} | {row['seconds']:.1f} | "
            f"{environment['device']} / `{environment['precision']}` |"
        )
    lines += [
        "", "M00 là mốc so sánh với backbone đóng băng. Với mỗi run fine-tune, chọn epoch "
        "trong giai đoạn fine-tune có validation accuracy cao nhất, ưu tiên validation loss "
        "thấp hơn khi hòa. Dùng cùng tiêu chí giữa các run fine-tune để chọn mô hình bàn giao.", "",
        "## Mô hình bàn giao và kết quả test", "",
        f"- Run được chọn **{winner['id']} ({winner['config']['backbone']})** ở epoch "
        f"{winner['best']['epoch']} với validation accuracy **{winner['best']['val_accuracy']:.2%}**.",
        f"- Validation accuracy sau khi nạp lại mô hình float32 **{val_accuracy:.2%}**.",
        f"- Đánh giá file [`cnn_best.keras`](../models/cnn_best.keras) đã nạp lại trên toàn bộ tập test. "
        f"Accuracy **{matrix.trace() / matrix.sum():.2%}** ({matrix.trace()}/{matrix.sum()}), "
        f"loss **{test_loss:.4f}**.",
        f"- SHA-256 của mô hình `{hashlib.sha256(model_path.read_bytes()).hexdigest()}`.", "",
        "| Nhãn thật \\ Dự đoán | Buoi | Hong | dudu |",
        "|---|---:|---:|---:|",
    ]
    for label, predictions in zip(CLASS_NAMES, matrix):
        lines.append(f"| {label} | {' | '.join(map(str, predictions))} |")
    lines += ["", "## Nhật ký theo epoch", ""]
    for row in results:
        lines += [
            f"### {row['id']}", "",
            "| Epoch | Giai đoạn | Train accuracy | Train loss | Val accuracy | Val loss |",
            "|---:|---|---:|---:|---:|---:|",
        ]
        for epoch in row["epochs"]:
            lines.append(
                f"| {epoch['epoch']} | {epoch['stage']} | {epoch['accuracy']:.2%} | "
                f"{epoch['loss']:.4f} | {epoch['val_accuracy']:.2%} | {epoch['val_loss']:.4f} |"
            )
        lines.append("")
    lines += ["## Tái lập và suy luận", ""]
    environments = {tuple(row["environment"].items()) for row in results}
    for entries in sorted(environments):
        environment = dict(entries)
        lines.append(
            f"- {environment['os']}, Python {environment['python']}, TensorFlow {environment['tensorflow']}, "
            f"Keras {environment['keras']}, {environment['device']}, chính xác số `{environment['precision']}`."
        )
    lines += [
        "", "Chạy từ thư mục gốc repo.", "", "```bash",
        f'python -m pip install "tensorflow[and-cuda]=={winner["environment"]["tensorflow"]}" '
        f'"keras=={winner["environment"]["keras"]}" pillow',
    ]
    for device, prefix in (("CPU", "CUDA_VISIBLE_DEVICES=-1 "), ("GPU", "")):
        run_flags = " ".join(
            f"--run {row['id']}" for row in results
            if (row["environment"]["device"] == "CPU") == (device == "CPU")
        )
        if run_flags:
            lines.append(f"{prefix}python -m fruit_classfication.src.train_cnn {run_flags}")
    lines += [
        "python -m fruit_classfication.src.train_cnn --finalize", "```", "",
        "Mô hình xuất ở float32 và tích hợp bước chuẩn hóa theo backbone. Nạp bằng "
        "`keras.models.load_model(path, compile=False)`, đưa vào batch RGB 224 × 224 với pixel "
        "trong `[0, 255]`, rồi lấy `argmax` trên ba xác suất theo thứ tự `Buoi`, `Hong`, `dudu`.", "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def finalize(data_dir, output_dir):
    results = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted(output_dir.glob("*/result.json"))
    ]
    expected_manifest = manifest_hash(data_dir)
    if any(row["manifest"] != expected_manifest for row in results):
        raise ValueError("Training and final evaluation must use the same split manifest")
    candidates = [row for row in results if row["config"]["fine_epochs"]]
    if not candidates:
        raise ValueError("Finalize requires at least one completed fine-tuning run")
    winner = max(candidates, key=lambda row: validation_score(row["best"]))
    keras.mixed_precision.set_global_policy("float32")
    model, _ = make_model(winner["config"]["backbone"], weights=None)
    model.load_weights(output_dir / winner["id"] / "best.weights.h5")
    model_path = PROJECT / "models" / "cnn_best.keras"
    staged_model = model_path.with_name(".cnn_best.tmp.keras")
    model.save(staged_model)
    exported = keras.models.load_model(staged_model, compile=False)
    datasets = load_splits(data_dir, winner["config"]["batch_size"], ("val", "test"))
    val_matrix, _ = evaluate(exported, datasets["val"])
    matrix, loss = evaluate(exported, datasets["test"])
    report = PROJECT / "reports" / "cnn_runs.md"
    write_report(
        report, results, winner, staged_model, val_matrix.trace() / val_matrix.sum(), matrix, loss, data_dir
    )
    staged_model.replace(model_path)
    print(f"{winner['id']}: test accuracy {matrix.trace() / matrix.sum():.2%}, loss {loss:.4f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default=PROJECT / "data", type=Path)
    parser.add_argument("--output-dir", default=PROJECT / "runs" / "cnn", type=Path)
    parser.add_argument("--run", choices=RUNS, action="append")
    parser.add_argument("--finalize", action="store_true")
    args = parser.parse_args()
    if args.finalize and args.run:
        parser.error("Choose training runs or --finalize")

    devices = tf.config.list_physical_devices("GPU")
    for gpu in devices:
        tf.config.experimental.set_memory_growth(gpu, True)
    environment = {
        "os": platform.release(), "python": platform.python_version(),
        "tensorflow": tf.__version__, "keras": keras.__version__,
        "device": tf.config.experimental.get_device_details(devices[0])["device_name"] if devices else "CPU",
        "precision": "mixed_float16" if devices else "float32",
    }
    print(environment, flush=True)
    if args.finalize:
        finalize(args.data_dir, args.output_dir)
    else:
        for run_id in args.run or [key for key in RUNS if key.startswith("M")]:
            train(run_id, args.data_dir, args.output_dir, environment)


if __name__ == "__main__":
    main()
