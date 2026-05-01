import torch
import torch.nn as nn
from torchvision.models import segmentation
import os
import logging

logger = logging.getLogger(__name__)

DEVICE     = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_PATH = os.getenv("MODEL_PATH", "Model/Run3_partial_focal_25epoch_best.pth")


def get_model(freeze_encoder=True):
    model = segmentation.deeplabv3_resnet50(
        weights=segmentation.DeepLabV3_ResNet50_Weights.DEFAULT
    )
    model.classifier[4] = nn.Sequential(
        nn.Identity(),
        nn.Conv2d(256, 1, kernel_size=1)
    )

    if freeze_encoder:
        frozen_layers = ["backbone.conv1", "backbone.bn1",
                         "backbone.layer1", "backbone.layer2"]
        for name, param in model.named_parameters():
            if any(name.startswith(l) for l in frozen_layers):
                param.requires_grad = False

    return model


def load_model():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model file not found at '{MODEL_PATH}'. "
            "Please place Run3_partial_focal_25epoch_best.pth in the model/ folder."
        )

    model = get_model(freeze_encoder=True)
    state = torch.load(MODEL_PATH, map_location=DEVICE)

    if list(state.keys())[0].startswith("module."):
        state = {k[7:]: v for k, v in state.items()}

    if isinstance(model, nn.DataParallel):
        model.module.load_state_dict(state)
    else:
        model.load_state_dict(state)

    model.to(DEVICE)
    model.eval()

    logger.info(f"Model loaded from: {MODEL_PATH} | device: {DEVICE}")
    return model