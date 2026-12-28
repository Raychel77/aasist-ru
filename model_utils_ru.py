"""Загрузка конфигурации и весов AASIST."""
import json

import torch

from data_utils_ru import resolve_path
from models.AASIST import Model


def load_config():
    return json.loads(resolve_path("config.json").read_text(encoding="utf-8"))


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_model(config, device):
    return Model(config).to(device)


def load_weights(model, path, device):
    state = torch.load(path, map_location=device, weights_only=True)
    state = {key.removeprefix("module."): value for key, value in state.items()}
    model.load_state_dict(state, strict=True)
