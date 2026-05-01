from PIL import Image
import torch
import torchvision.transforms as transforms
import numpy as np
import logging
import math

logger = logging.getLogger(__name__)

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]
PATCH_SIZE    = 300
STRIDE        = 150
PATCH_BATCH   = 8

patch_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
])


def extract_patches(image_np: np.ndarray):
    H, W, _ = image_np.shape

    pad_h = math.ceil((H - PATCH_SIZE) / STRIDE) * STRIDE + PATCH_SIZE - H
    pad_w = math.ceil((W - PATCH_SIZE) / STRIDE) * STRIDE + PATCH_SIZE - W

    padded = np.pad(
        image_np,
        ((0, pad_h), (0, pad_w), (0, 0)),
        mode="constant",
        constant_values=0
    )

    pH, pW, _ = padded.shape
    patches = []

    for r in range(0, pH - PATCH_SIZE + 1, STRIDE):
        for c in range(0, pW - PATCH_SIZE + 1, STRIDE):
            patch = padded[r:r + PATCH_SIZE, c:c + PATCH_SIZE, :]
            patches.append((patch, r, c))

    logger.info(f"Extracted {len(patches)} patches | image: {H}x{W} | padded: {pH}x{pW}")
    return patches, pH, pW


def stitch_masks(patch_results, padded_H, padded_W, original_H, original_W):
    sum_mask   = np.zeros((padded_H, padded_W), dtype=np.float32)
    count_mask = np.zeros((padded_H, padded_W), dtype=np.float32)

    for mask_np, r, c in patch_results:
        sum_mask[r:r + PATCH_SIZE, c:c + PATCH_SIZE]   += mask_np
        count_mask[r:r + PATCH_SIZE, c:c + PATCH_SIZE] += 1.0

    avg_mask    = sum_mask / np.maximum(count_mask, 1.0)
    binary_mask = (avg_mask > 0.5).astype(np.uint8)
    binary_mask = binary_mask[:original_H, :original_W]

    return (binary_mask * 255).astype(np.uint8)


def run_patch_inference(model, image: Image.Image, device):
    original_W, original_H = image.size
    image_np = np.array(image)

    patches, padded_H, padded_W = extract_patches(image_np)
    patch_results = []
    total_patches = len(patches)

    for batch_start in range(0, total_patches, PATCH_BATCH):
        batch = patches[batch_start: batch_start + PATCH_BATCH]

        tensors = []
        for patch_np, r, c in batch:
            patch_pil    = Image.fromarray(patch_np.astype(np.uint8))
            patch_tensor = patch_transform(patch_pil)
            tensors.append(patch_tensor)

        batch_tensor = torch.stack(tensors).to(device)

        with torch.no_grad():
            output = model(batch_tensor)
            if isinstance(output, dict):
                output = output["out"]
            preds = torch.sigmoid(output).squeeze(1).cpu().numpy()

        for i, (_, r, c) in enumerate(batch):
            patch_results.append((preds[i], r, c))

        logger.info(f"Patches {batch_start+1}–{min(batch_start+PATCH_BATCH, total_patches)} / {total_patches}")

    final_mask_np  = stitch_masks(patch_results, padded_H, padded_W, original_H, original_W)
    final_mask_pil = Image.fromarray(final_mask_np, mode="L")

    logger.info(f"Stitching done — mask: {final_mask_pil.size} | water pixels: {(final_mask_np > 0).sum()}")
    return final_mask_pil