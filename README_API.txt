# AI Module API (YOLO11 + AnomalyCLIP)

## Required folder structure

Keep these files and folders together:

AI_Module/
- api.py
- api_requirements.txt
- best.pt
- epoch_15.pth
- AnomalyCLIP-main/
  - AnomalyCLIP_lib/
  - prompt_ensemble.py
  - utils.py
  - checkpoints/ (repository files, if present)

The API code expects `best.pt` and `epoch_15.pth` directly inside `AI_Module`.

## Install

Use the same Python environment where AnomalyCLIP currently runs, if possible.

```bash
pip install -r api_requirements.txt
```

Also install the dependencies listed by the original AnomalyCLIP repository (if they are not already installed).

## Run

Open a terminal inside `AI_Module` and run:

```bash
uvicorn api:app --host 0.0.0.0 --port 8000
```

The first startup loads both models and may take some time.

## Test

Open these URLs in a browser on the same computer:

- API health: http://127.0.0.1:8000/health
- Interactive API test page: http://127.0.0.1:8000/docs

In `/docs`, open `POST /inspect`, choose an image file, and click Execute.

## ERP integration

The ERP backend sends a multipart/form-data POST request to:

`http://<AI-SERVER-IP>:8000/inspect`

with the image in a form field named `file`.

The response contains:
- `status`: GOOD or DEFECTIVE from the AnomalyCLIP threshold
- `anomaly_score`
- `detected_objects`: YOLO class, confidence, and bounding box
- Base64 PNG strings for the heatmap, overlay, and YOLO annotated image

## Important notes

1. This is an initial integration API, not yet a production deployment.
2. The API returns all YOLO classes. The earlier desktop UI code filtered YOLO to the `bottle` class only.
3. The AnomalyCLIP GOOD/DEFECTIVE decision and YOLO detections are returned separately. Do not assume that every YOLO detection is a defect; the model includes normal/bottle/cap and other classes.
4. The threshold `0.85` is copied from the current desktop app. It should be validated against a held-out labeled dataset before production use.
5. Restrict CORS origins, add authentication, request-size limits, logging, and deployment configuration before exposing the API outside a trusted development network.
6. Ensure the ERP team agrees on the response schema and how it will store the returned images.
