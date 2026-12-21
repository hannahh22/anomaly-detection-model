import os
import sys
import base64
import io
import threading
from contextlib import asynccontextmanager

import cv2
import numpy as np
import torch
from PIL import Image
from scipy.ndimage import gaussian_filter
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

# ============================================================
# PATHS
# Expected structure:
# AI_Module/
#   api.py
#   best.pt
#   epoch_15.pth
#   AnomalyCLIP-main/
#       AnomalyCLIP_lib/
#       prompt_ensemble.py
#       utils.py
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ANOMALYCLIP_REPO = os.path.join(BASE_DIR, "AnomalyCLIP-main")
ANOMALYCLIP_CHECKPOINT = os.path.join(BASE_DIR, "epoch_15.pth")
YOLO_MODEL_PATH = os.path.join(BASE_DIR, "best.pt")

ANOMALY_THRESHOLD = 0.85
YOLO_CONFIDENCE = 0.25
IMAGE_SIZE = 518
YOLO_DEVICE = "cpu"

if not os.path.isdir(os.path.join(ANOMALYCLIP_REPO, "AnomalyCLIP_lib")):
    raise RuntimeError(
        "AnomalyCLIP repository folder was not found. "
        "Expected AI_Module/AnomalyCLIP-main/AnomalyCLIP_lib"
    )

if ANOMALYCLIP_REPO not in sys.path:
    sys.path.insert(0, ANOMALYCLIP_REPO)

from types import SimpleNamespace
import AnomalyCLIP_lib
from prompt_ensemble import AnomalyCLIP_PromptLearner
from utils import get_transform, normalize

try:
    from ultralytics import YOLO
except ImportError as exc:
    raise RuntimeError(
        "Ultralytics is missing. Install the packages in api_requirements.txt "
        "and the AnomalyCLIP repository requirements."
    ) from exc


def encode_png_base64(pil_image: Image.Image) -> str:
    buffer = io.BytesIO()
    pil_image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


def load_anomalyclip():
    if not os.path.isfile(ANOMALYCLIP_CHECKPOINT):
        raise FileNotFoundError(
            f"AnomalyCLIP checkpoint not found: {ANOMALYCLIP_CHECKPOINT}"
        )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    params = {
        "Prompt_length": 12,
        "learnabel_text_embedding_depth": 9,
        "learnabel_text_embedding_length": 4,
    }

    model, _ = AnomalyCLIP_lib.load(
        "ViT-L/14@336px",
        device=device,
        design_details=params,
    )
    model.eval()

    prompt_learner = AnomalyCLIP_PromptLearner(model.to("cpu"), params)
    checkpoint = torch.load(ANOMALYCLIP_CHECKPOINT, map_location="cpu")
    prompt_learner.load_state_dict(checkpoint["prompt_learner"])

    prompt_learner.to(device)
    model.to(device)
    model.visual.DAPM_replace(DPAM_layer=20)

    prompts, tokenized_prompts, compound_prompts_text = prompt_learner(cls_id=None)

    with torch.no_grad():
        text_features = model.encode_text_learn(
            prompts,
            tokenized_prompts,
            compound_prompts_text,
        ).float()
        text_features = torch.stack(
            torch.chunk(text_features, dim=0, chunks=2),
            dim=1,
        )
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)

    return model, text_features, device


def load_yolo():
    if not os.path.isfile(YOLO_MODEL_PATH):
        raise FileNotFoundError(f"YOLO weights not found: {YOLO_MODEL_PATH}")
    return YOLO(YOLO_MODEL_PATH)


class InspectionService:
    def __init__(self):
        self.model = None
        self.text_features = None
        self.device = None
        self.yolo = None
        self.lock = threading.Lock()

    def load_models(self):
        # Load once when the API starts; do not reload for every request.
        self.model, self.text_features, self.device = load_anomalyclip()
        self.yolo = load_yolo()

    def inspect(self, image: Image.Image):
        image = image.convert("RGB")

        if image.width < 2 or image.height < 2:
            raise ValueError("The uploaded image is empty or invalid.")

        # One request at a time protects the shared model instances.
        with self.lock:
            args = SimpleNamespace(image_size=IMAGE_SIZE)
            preprocess, _ = get_transform(args)
            image_tensor = preprocess(image).reshape(
                1, 3, IMAGE_SIZE, IMAGE_SIZE
            ).to(self.device)

            features_list = [6, 12, 18, 24]

            with torch.no_grad():
                image_features, patch_features = self.model.encode_image(
                    image_tensor,
                    features_list,
                    DPAM_layer=20,
                )
                image_features = image_features / image_features.norm(
                    dim=-1, keepdim=True
                )
                text_probs = (
                    image_features @ self.text_features.permute(0, 2, 1)
                )
                text_probs = (text_probs / 0.07).softmax(-1)
                anomaly_score = float(text_probs[:, 0, 1].item())

                anomaly_maps = []
                for patch_feature in patch_features:
                    patch_feature = patch_feature / patch_feature.norm(
                        dim=-1, keepdim=True
                    )
                    similarity, _ = AnomalyCLIP_lib.compute_similarity(
                        patch_feature,
                        self.text_features[0],
                    )
                    similarity_map = AnomalyCLIP_lib.get_similarity_map(
                        similarity[:, 1:, :],
                        IMAGE_SIZE,
                    )
                    anomaly_map = (
                        similarity_map[..., 1]
                        + 1
                        - similarity_map[..., 0]
                    ) / 2.0
                    anomaly_maps.append(anomaly_map)

                anomaly_map = torch.stack(anomaly_maps).sum(dim=0)
                anomaly_map = torch.stack([
                    torch.from_numpy(gaussian_filter(item, sigma=4))
                    for item in anomaly_map.detach().cpu()
                ])
                heatmap = anomaly_map[0].numpy()

            # Heatmap and overlay
            original = np.array(image)
            heatmap = cv2.resize(heatmap, (original.shape[1], original.shape[0]))
            heatmap = np.nan_to_num(normalize(heatmap))
            heatmap_u8 = np.clip(heatmap * 255, 0, 255).astype(np.uint8)
            colored_bgr = cv2.applyColorMap(heatmap_u8, cv2.COLORMAP_JET)
            colored_rgb = cv2.cvtColor(colored_bgr, cv2.COLOR_BGR2RGB)
            overlay_rgb = (
                0.5 * original + 0.5 * colored_rgb
            ).clip(0, 255).astype(np.uint8)

            # YOLO: run all 13 trained classes, not only the bottle class.
            yolo_results = self.yolo.predict(
                source=image,
                conf=YOLO_CONFIDENCE,
                device=YOLO_DEVICE,
                verbose=False,
            )
            yolo_result = yolo_results[0]

            detections = []
            if yolo_result.boxes is not None:
                names = yolo_result.names
                for box in yolo_result.boxes:
                    class_id = int(box.cls.item())
                    confidence = float(box.conf.item())
                    x1, y1, x2, y2 = [
                        float(value) for value in box.xyxy[0].tolist()
                    ]
                    if isinstance(names, dict):
                        class_name = names.get(class_id, str(class_id))
                    else:
                        class_name = (
                            names[class_id]
                            if class_id < len(names)
                            else str(class_id)
                        )
                    detections.append({
                        "class_id": class_id,
                        "class_name": class_name,
                        "confidence": round(confidence, 6),
                        "bounding_box": {
                            "x1": round(x1, 2),
                            "y1": round(y1, 2),
                            "x2": round(x2, 2),
                            "y2": round(y2, 2),
                        },
                    })

            annotated_bgr = yolo_result.plot()
            annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)

        is_defective = anomaly_score >= ANOMALY_THRESHOLD

        return {
            "status": "DEFECTIVE" if is_defective else "GOOD",
            "anomaly_score": round(anomaly_score, 6),
            "anomaly_threshold": ANOMALY_THRESHOLD,
            "detected_objects": detections,
            "detection_count": len(detections),
            "image_width": image.width,
            "image_height": image.height,
            "images": {
                "heatmap_png_base64": encode_png_base64(
                    Image.fromarray(colored_rgb)
                ),
                "overlay_png_base64": encode_png_base64(
                    Image.fromarray(overlay_rgb)
                ),
                "yolo_annotated_png_base64": encode_png_base64(
                    Image.fromarray(annotated_rgb)
                ),
            },
            "notes": [
                "GOOD/DEFECTIVE is based on the AnomalyCLIP score and configured threshold.",
                "YOLO detections are returned separately and do not automatically change the AnomalyCLIP status.",
                "YOLO is configured to return all trained classes.",
            ],
        }


service = InspectionService()


@asynccontextmanager
async def lifespan(app: FastAPI):
    service.load_models()
    yield


app = FastAPI(
    title="Cosmetics AI Inspection API",
    description="AnomalyCLIP + YOLO11 inference service for the ERP system.",
    version="1.0.0",
    lifespan=lifespan,
)

# Development setting. Restrict origins to the ERP frontend domain before deployment.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health():
    return {
        "status": "ok",
        "models_loaded": (
            service.model is not None and service.yolo is not None
        ),
    }


@app.post("/inspect")
def inspect_image(file: UploadFile = File(...)):
    allowed_types = {
        "image/jpeg",
        "image/png",
        "image/webp",
        "image/bmp",
    }
    if file.content_type not in allowed_types:
        raise HTTPException(
            status_code=415,
            detail="Upload a JPG, PNG, WEBP, or BMP image.",
        )

    try:
        raw = file.file.read()
        image = Image.open(io.BytesIO(raw)).convert("RGB")
        return service.inspect(image)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
