from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import StreamingResponse, JSONResponse
from PIL import Image, UnidentifiedImageError
import io
import numpy as np
import logging
import time
import uuid
from pathlib import Path

from app.model import load_model, DEVICE
from app.utils import run_patch_inference
from app.Exceptions import (
    validate_image,
    InvalidFileTypeError,
    ImageTooSmallError,
    ImageTooLargeError,
    CorruptImageError,
    InferenceError
)

Path("inputs").mkdir(exist_ok=True)
Path("outputs").mkdir(exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Water Body Segmentation API",
    description=(
        "Segments water bodies from satellite imagery using DeepLabV3+ "
        "(Run 3 — Partial Finetune + Focal Loss)."
        "Accepts JPG, PNG, TIFF — RGB only — between 300x300 and 8000x8000 pixels."
    ),
    version="1.0.0"
)

model = None

@app.on_event("startup")
def startup_event():
    global model
    logger.info("Loading model...")
    model = load_model()
    logger.info("Model loaded and ready!")


@app.get("/")
def root():
    return {"message": "Water Body Segmentation API is running!"}


@app.get("/health")
def health():
    return {
        "status"      : "ok",
        "model_loaded": model is not None,
        "device"      : str(DEVICE)
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    """
    Upload a satellite image → returns binary water mask as PNG.
    Accepted: JPG, PNG, TIFF | RGB only | 300x300 to 8000x8000 pixels.
    """
    start = time.time()

    try:
        contents = await file.read()
    except Exception:
        raise HTTPException(status_code=400, detail="Failed to read uploaded file.")

    try:
        image = Image.open(io.BytesIO(contents)).convert("RGB")
    except UnidentifiedImageError:
        raise HTTPException(status_code=400, detail=str(CorruptImageError()))
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to open image: {str(e)}")

    try:
        validate_image(file.content_type, image)
    except (InvalidFileTypeError, ImageTooSmallError, ImageTooLargeError) as e:
        raise HTTPException(status_code=422, detail=str(e))

    original_size = image.size
    logger.info(f"Request — file: {file.filename} | size: {original_size}")

    try:
        mask_image = run_patch_inference(model, image, DEVICE)
    except RuntimeError as e:
        raise HTTPException(status_code=500, detail=str(InferenceError(str(e))))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(InferenceError(str(e))))
    unique_id = uuid.uuid4()
    image.save(f"inputs/{unique_id}_{file.filename}")
    mask_image.save(f"outputs/mask_{unique_id}.png")
    logger.info(f"Saved input and output — id: {unique_id}")

    
    elapsed = round(time.time() - start, 3)
    logger.info(f"Done — file: {file.filename} | time: {elapsed}s")

    buf = io.BytesIO()
    mask_image.save(buf, format="PNG")
    buf.seek(0)

    return StreamingResponse(
        buf,
        media_type="image/png",
        headers={
            "X-Inference-Time-Seconds": str(elapsed),
            "X-Original-Size"         : f"{original_size[0]}x{original_size[1]}"
        }
    )


@app.post("/predict/json")
async def predict_json(file: UploadFile = File(...)):
    """
    Same as /predict but returns JSON with water coverage stats
    and full mask as 2D list of 0/1 values.
    """
    start = time.time()

    try:
        contents = await file.read()
    except Exception:
        raise HTTPException(status_code=400, detail="Failed to read uploaded file.")

    try:
        image = Image.open(io.BytesIO(contents)).convert("RGB")
    except UnidentifiedImageError:
        raise HTTPException(status_code=400, detail=str(CorruptImageError()))
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to open image: {str(e)}")

    try:
        validate_image(file.content_type, image)
    except (InvalidFileTypeError, ImageTooSmallError, ImageTooLargeError) as e:
        raise HTTPException(status_code=422, detail=str(e))

    original_size = image.size
    logger.info(f"JSON request — file: {file.filename} | size: {original_size}")

    try:
        mask_image = run_patch_inference(model, image, DEVICE)
    except RuntimeError as e:
        raise HTTPException(status_code=500, detail=str(InferenceError(str(e))))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(InferenceError(str(e))))

    mask_np = np.array(mask_image)
    binary  = (mask_np > 127).astype(np.uint8)

    water_pixels   = int(binary.sum())
    total_pixels   = int(binary.size)
    water_coverage = round(water_pixels / total_pixels * 100, 2)
    elapsed        = round(time.time() - start, 3)

    logger.info(f"Done — {file.filename} | {elapsed}s | water: {water_coverage}%")

    return JSONResponse({
        "filename"         : file.filename,
        "original_size"    : {"width": original_size[0], "height": original_size[1]},
        "water_pixels"     : water_pixels,
        "total_pixels"     : total_pixels,
        "water_coverage_%" : water_coverage,
        "inference_time_s" : elapsed,
        "mask"             : binary.tolist()
    })