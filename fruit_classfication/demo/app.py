"""
T11 · Demo Gradio phân loại trái cây (Bưởi / Hồng / Đu đủ).

Upload 1 ảnh -> chọn model (CNN ResNet50, YOLOv5s-cls, hoặc cả hai) -> trả nhãn + xác suất 3 lớp.

Chạy (từ thư mục gốc repo):
    python fruit_classfication/demo/app.py
    python fruit_classfication/demo/app.py --share
    python fruit_classfication/demo/app.py --yolo path/to/new_best.pt

Đường dẫn model đọc theo thứ tự ưu tiên: tham số dòng lệnh > biến môi trường > mặc định
(CNN_MODEL_PATH, YOLO_MODEL_PATH, YOLOV5_DIR).

Tiền xử lý GIỐNG HỆT notebooks/evaluate.ipynb (T09), vì đó là cách mỗi model được train:
  - CNN  : đọc RGB, resize bilinear thẳng 224x224 (méo tỉ lệ, không crop), pixel [0,255];
           model Keras đã có sẵn bước chuẩn hoá của ResNet50 bên trong.
  - YOLO : cv2.imread (BGR) -> classify_transforms của repo yolov5 (center-crop vuông
           theo cạnh ngắn -> resize 224 -> BGR->RGB -> chuẩn hoá ImageNet mean/std).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import warnings
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
warnings.filterwarnings("ignore", category=FutureWarning)

import gradio as gr
import numpy as np
from PIL import Image

DEMO_DIR = Path(__file__).resolve().parent
PROJECT = DEMO_DIR.parent
REPO_ROOT = PROJECT.parent
DATA_DIR = PROJECT / "data"
IMG_SIZE = 224
YOLOV5_COMMIT = "33ae15ef99bd04ce1d3f12155b8a85f355d73351"

try:
    _c2i = json.loads((DATA_DIR / "class_to_idx.json").read_text(encoding="utf-8"))
    CLASS_NAMES = [c for c, _ in sorted(_c2i.items(), key=lambda kv: kv[1])]
except FileNotFoundError:
    CLASS_NAMES = ["Buoi", "Hong", "dudu"]
VI_NAMES = {"Buoi": "Bưởi", "Hong": "Hồng", "dudu": "Đu đủ"}
LABELS_VI = [VI_NAMES.get(c, c) for c in CLASS_NAMES]

MODEL_CNN = "CNN (ResNet50)"
MODEL_YOLO = "YOLOv5s-cls"
MODEL_BOTH = "So sánh cả hai"
CONF_THRESHOLD = {"CNN (ResNet50)": float(os.environ.get("CNN_CONF_THRESHOLD", 0.7)),
                  "YOLOv5s-cls": float(os.environ.get("YOLO_CONF_THRESHOLD", 0.7))}

TF_DECODABLE = {".jpg", ".jpeg", ".png", ".bmp", ".gif"}

def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Demo Gradio phân loại Bưởi / Hồng / Đu đủ")
    p.add_argument("--cnn", default=os.environ.get("CNN_MODEL_PATH", PROJECT / "models" / "cnn_best.keras"),
                   type=Path, help="file .keras của CNN")
    p.add_argument("--yolo", default=os.environ.get("YOLO_MODEL_PATH", PROJECT / "models" / "yolov5_cls_best.pt"),
                   type=Path, help="checkpoint .pt của YOLOv5-cls")
    p.add_argument("--yolov5-dir", default=os.environ.get("YOLOV5_DIR", REPO_ROOT.parent / "yolov5"), type=Path,
                   help="repo ultralytics/yolov5 (cần để unpickle .pt); chưa có sẽ tự git clone")
    p.add_argument("--host", default="127.0.0.1", help="0.0.0.0 để máy khác trong LAN truy cập")
    p.add_argument("--port", default=7860, type=int)
    p.add_argument("--share", action="store_true", help="tạo link public *.gradio.live")
    p.add_argument("--preload", action="store_true", help="nạp sẵn cả 2 model lúc khởi động (mặc định: nạp khi dùng lần đầu)")
    return p.parse_args(argv)

ARGS = parse_args([]) if __name__ != "__main__" else None

class LazyModel:
    """Nạp model ở lần dùng đầu tiên.

    Tại sao lazy: import TensorFlow + PyTorch và nạp 2 model mất ~10-30 s trên laptop CPU.
    Nạp lười giúp UI lên ngay, và nếu thiếu 1 file model thì model còn lại vẫn dùng được.
    Lock tránh việc 2 request đồng thời cùng nạp 1 model (Gradio xử lý request trên nhiều thread).
    """

    def __init__(self, name, loader):
        self.name, self._loader, self._obj, self._lock = name, loader, None, threading.Lock()

    def get(self):
        if self._obj is None:
            with self._lock:
                if self._obj is None:
                    t0 = time.perf_counter()
                    self._obj = self._loader()
                    print(f"[demo] Đã nạp {self.name} trong {time.perf_counter() - t0:.1f}s", flush=True)
        return self._obj

def _require(path: Path, hint: str) -> Path:
    if not Path(path).is_file():
        raise FileNotFoundError(f"Không thấy {path}. {hint}")
    return Path(path)

def load_cnn():
    import keras

    path = _require(ARGS.cnn, "Lấy file từ branch feat/cnn-finetuning: "
                              "git checkout origin/feat/cnn-finetuning -- fruit_classfication/models/cnn_best.keras "
                              "(hoặc chỉ đường dẫn bằng --cnn).")
    model = keras.models.load_model(path, compile=False)
    n_out = model.output_shape[-1]
    assert n_out == len(CLASS_NAMES), f"CNN có {n_out} đầu ra, dự án có {len(CLASS_NAMES)} lớp"
    return model

def ensure_yolov5_repo(yolov5_dir: Path) -> Path:
    if not (yolov5_dir / "models" / "yolo.py").exists():
        print(f"[demo] Chưa có repo yolov5, đang clone vào {yolov5_dir} ...", flush=True)
        subprocess.run(["git", "clone", "https://github.com/ultralytics/yolov5.git", str(yolov5_dir)], check=True)
        subprocess.run(["git", "-C", str(yolov5_dir), "checkout", YOLOV5_COMMIT], check=True)
    if str(yolov5_dir) not in sys.path:
        sys.path.insert(0, str(yolov5_dir))
    return yolov5_dir

def load_yolo():
    import torch

    path = _require(ARGS.yolo, "Đặt checkpoint vào fruit_classfication/models/ hoặc chỉ đường dẫn bằng --yolo.")
    ensure_yolov5_repo(Path(ARGS.yolov5_dir))
    from utils.augmentations import classify_transforms

    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = (ckpt.get("ema") or ckpt["model"]).float().eval()
    names = model.names if isinstance(model.names, list) else [model.names[i] for i in sorted(model.names)]
    assert list(names) == CLASS_NAMES, f"Thứ tự lớp của YOLO {names} khác class_to_idx {CLASS_NAMES}"
    return model, classify_transforms(IMG_SIZE)

CNN = LazyModel(MODEL_CNN, load_cnn)
YOLO = LazyModel(MODEL_YOLO, load_yolo)

def to_decodable(path: str) -> str:
    """Ảnh webp/heic/... -> ghi tạm ra PNG để cả TF lẫn OpenCV đọc được như ảnh test."""
    if Path(path).suffix.lower() in TF_DECODABLE:
        return path
    out = Path(tempfile.gettempdir()) / f"fruit_demo_{Path(path).stem}.png"
    Image.open(path).convert("RGB").save(out)
    return str(out)

def predict_cnn(path: str) -> np.ndarray:
    import tensorflow as tf

    model = CNN.get()
    img = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
    x = tf.image.resize(img, (IMG_SIZE, IMG_SIZE), method="bilinear")[None]
    prob = model(x, training=False).numpy()[0]
    if not np.isclose(prob.sum(), 1.0, atol=1e-3) or prob.min() < 0:
        prob = tf.nn.softmax(prob).numpy()
    return prob

def predict_yolo(path: str) -> np.ndarray:
    import cv2
    import torch

    model, transform = YOLO.get()
    im = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if im is None:
        raise ValueError("OpenCV không đọc được ảnh này")
    x = transform(im)[None]
    with torch.no_grad():
        return torch.softmax(model(x), 1)[0].numpy()

PREDICTORS = {MODEL_CNN: predict_cnn, MODEL_YOLO: predict_yolo}

def run_one(model_name: str, path: str):
    try:
        (CNN if model_name == MODEL_CNN else YOLO).get()
        t0 = time.perf_counter()
        prob = PREDICTORS[model_name](path)
    except Exception as e:
        raise gr.Error(f"{model_name}: {type(e).__name__}: {e}", duration=None) from e
    ms = 1000 * (time.perf_counter() - t0)
    top = int(prob.argmax())
    label = {LABELS_VI[i]: float(p) for i, p in enumerate(prob)}
    txt = f"**{model_name}** → **{LABELS_VI[top]}** ({prob[top]:.1%}) · {ms:.0f} ms"
    if prob[top] < CONF_THRESHOLD[model_name]:
        txt += f"  \n⚠️ Không chắc chắn: xác suất cao nhất < {CONF_THRESHOLD[model_name]:.0%}. Ảnh có thể mờ, lẫn nhiều loại quả hoặc không phải bưởi/hồng/đu đủ."
    return label, txt

def classify(image_path, model_choice):
    if not image_path:
        raise gr.Error("Hãy upload một ảnh trước.")
    path = to_decodable(image_path)
    show_cnn = model_choice in (MODEL_CNN, MODEL_BOTH)
    show_yolo = model_choice in (MODEL_YOLO, MODEL_BOTH)
    cnn_label, cnn_txt = run_one(MODEL_CNN, path) if show_cnn else (None, "")
    yolo_label, yolo_txt = run_one(MODEL_YOLO, path) if show_yolo else (None, "")
    summary = "  \n".join(t for t in (cnn_txt, yolo_txt) if t)
    if show_cnn and show_yolo:
        a, b = max(cnn_label, key=cnn_label.get), max(yolo_label, key=yolo_label.get)
        summary += "  \n✅ Hai model **đồng ý**." if a == b else "  \n⚠️ Hai model **bất đồng**, nên xem lại ảnh."
    return (gr.update(value=cnn_label, visible=show_cnn),
            gr.update(value=yolo_label, visible=show_yolo),
            summary)

def pick_examples(per_class: int = 2):
    """Lấy vài ảnh trong data/test làm ví dụ (ảnh đã có trong repo, không cần copy thêm)."""
    chosen = DEMO_DIR / "examples.txt"
    if chosen.is_file():
        files = [PROJECT / line.strip() for line in chosen.read_text(encoding="utf-8").splitlines()
                 if line.strip() and not line.startswith("#")]
    else:
        files = [f for c in CLASS_NAMES for f in sorted((DATA_DIR / "test" / c).glob("*.jpg"))[:per_class]]
    return [[str(f), MODEL_BOTH] for f in files if f.is_file()]

DESCRIPTION = """
Upload ảnh (hoặc chọn ví dụ bên dưới), chọn model, bấm **Phân loại**. Kết quả là xác suất của từng lớp.

| Model | Accuracy test (755 ảnh) | Accuracy *clean subset* (448 ảnh) |
|---|---|---|
| CNN (ResNet50 fine-tune) | 94.70% | 93.08% |
| YOLOv5s-cls | 96.82% | 95.76% |

<sub>Số liệu từ `reports/evaluation_metrics.csv` & `reports/comparison.md` (cả hai model train trên cùng split 3,505 ảnh; toàn bộ 755 ảnh test đều sạch).
Model chỉ biết 3 lớp: ảnh không phải bưởi/hồng/đu đủ vẫn bị gán vào 1 trong 3 lớp.</sub>
"""

def build_ui():
    with gr.Blocks(title="Fruit Classification Demo") as ui:
        gr.Markdown(DESCRIPTION)
        with gr.Row():
            with gr.Column(scale=1):
                image = gr.Image(type="filepath", label="Ảnh trái cây", sources=["upload", "webcam", "clipboard"],
                                 height=340)
                model_choice = gr.Radio([MODEL_CNN, MODEL_YOLO, MODEL_BOTH], value=MODEL_CNN, label="Model")
                with gr.Row():
                    gr.ClearButton([image], value="Xoá")
                    btn = gr.Button("Phân loại", variant="primary")
            with gr.Column(scale=1):
                summary = gr.Markdown()
                out_cnn = gr.Label(num_top_classes=3, label=MODEL_CNN)
                out_yolo = gr.Label(num_top_classes=3, label=MODEL_YOLO, visible=False)
        outputs = [out_cnn, out_yolo, summary]
        btn.click(classify, [image, model_choice], outputs, concurrency_limit=1)
        examples = pick_examples()
        if examples:
            gr.Examples(examples, [image, model_choice], outputs, fn=classify, label="Ảnh ví dụ (từ tập test)",
                        cache_examples=False, run_on_click=True)
    return ui

if __name__ == "__main__":
    ARGS = parse_args()
    print(f"[demo] CNN : {ARGS.cnn}\n[demo] YOLO: {ARGS.yolo}\n[demo] yolov5 repo: {ARGS.yolov5_dir}", flush=True)
    if ARGS.preload:
        for m in (CNN, YOLO):
            try:
                m.get()
            except Exception as e:
                print(f"[demo] ⚠️ Không nạp được {m.name}: {e}", flush=True)
    build_ui().queue(default_concurrency_limit=1).launch(
        server_name=ARGS.host, server_port=ARGS.port, share=ARGS.share, inbrowser=not ARGS.share,
        allowed_paths=[str(DATA_DIR / "test")])
