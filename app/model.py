import torch
import torch.nn as nn
import joblib
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, "models")


class GenderClassifier(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 8),
            nn.ReLU(),
            nn.Linear(8, 1)
        )

    def forward(self, x):
        return self.net(x)


def load_artifacts():
    scaler = joblib.load(os.path.join(MODELS_DIR, "scaler.pkl"))
    label_encoder = joblib.load(os.path.join(MODELS_DIR, "label_encoder.pkl"))

    input_dim = scaler.mean_.shape[0]
    model = GenderClassifier(input_dim=input_dim)
    model.load_state_dict(torch.load(
        os.path.join(MODELS_DIR, "gender_model.pth"),
        map_location=torch.device("cpu"),
        weights_only=True
    ))
    model.eval()

    return model, scaler, label_encoder
