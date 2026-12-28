import os
import cv2
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

from landmarks import PROJECT_DIR
from hand_crop import crop_hand

MODEL_FILE = os.path.join(PROJECT_DIR, "models", "alphabet_cnn.pt")

# same normalization as in the training notebook
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

def load_cnn():
    """Load the trained ResNet18. Returns the model, the letters and the transform."""
    checkpoint = torch.load(MODEL_FILE, map_location="cpu")
    letters = checkpoint["letters"]
    img_size = checkpoint["img_size"]

    # same architecture as in the notebook, without downloading the ImageNet weights
    model = models.resnet18(weights=None)
    model.fc = nn.Sequential(
        nn.Dropout(0.5),
        nn.Linear(model.fc.in_features, len(letters)),
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    return model, letters, transform

def predict_letter_cnn(cnn, img, points):
    """Return the predicted letter and its confidence (0 to 1) for one hand.
    img is the full image (BGR from OpenCV) and points are its 21 landmarks."""
    model, letters, transform = cnn

    crop = crop_hand(img, points)
    if crop is None:
        return None, 0.0

    # OpenCV gives BGR, the model was trained with RGB images
    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    x = transform(Image.fromarray(rgb)).unsqueeze(0)

    with torch.no_grad():
        probabilities = torch.softmax(model(x), dim=1)[0]
    best = probabilities.argmax().item()
    return letters[best], probabilities[best].item()