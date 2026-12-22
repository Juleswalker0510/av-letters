"""Train a model and get its predictions."""

from __future__ import annotations

import copy

import numpy as np
import torch
from torch import nn

from .model import LetterCNN

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def log_probabilities(model: nn.Module, x: np.ndarray, batch_size: int = 512) -> np.ndarray:
    """Log-probability of every letter for every example: (examples, letters)."""
    model.eval()
    out = []
    with torch.no_grad():
        for start in range(0, len(x), batch_size):
            batch = torch.from_numpy(x[start : start + batch_size]).to(DEVICE)
            out.append(torch.log_softmax(model(batch), dim=1).cpu())
    return torch.cat(out).numpy()


def train_model(
    x: np.ndarray,
    y: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    settings: dict,
    seed: int,
) -> tuple[nn.Module, list[dict]]:
    """Train for a fixed number of epochs and keep the best epoch's weights.

    "Best" means highest accuracy on the validation talkers. Returns the model
    and the loss and accuracy of every epoch.
    """
    torch.manual_seed(seed)
    model = LetterCNN(channels_in=x.shape[1]).to(DEVICE)
    optimiser = torch.optim.Adam(model.parameters(), lr=settings["learning_rate"])
    loss_function = nn.CrossEntropyLoss()
    x_train, y_train = torch.from_numpy(x).to(DEVICE), torch.from_numpy(y).to(DEVICE)

    history: list[dict] = []
    best_accuracy, best_weights = -1.0, None
    for epoch in range(1, settings["epochs"] + 1):
        model.train()
        total_loss = 0.0
        for batch in torch.randperm(len(x_train)).to(DEVICE).split(settings["batch_size"]):
            if len(batch) < 2:  # batch norm needs at least two examples
                continue
            loss = loss_function(model(x_train[batch]), y_train[batch])
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            total_loss += loss.item() * len(batch)

        accuracy = float((log_probabilities(model, x_val).argmax(axis=1) == y_val).mean())
        history.append(
            {"epoch": epoch, "train_loss": total_loss / len(x_train), "val_accuracy": accuracy}
        )
        if accuracy > best_accuracy:
            best_accuracy, best_weights = accuracy, copy.deepcopy(model.state_dict())

    model.load_state_dict(best_weights)
    return model, history


def save_model(model: nn.Module, channels_in: int, path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"channels_in": channels_in, "weights": model.state_dict()}, path)


def load_model(path) -> nn.Module:
    saved = torch.load(path, map_location=DEVICE, weights_only=True)
    model = LetterCNN(saved["channels_in"]).to(DEVICE)
    model.load_state_dict(saved["weights"])
    return model.eval()
