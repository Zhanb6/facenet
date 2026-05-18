import numpy as np
import torch.nn as nn

from embeddings import RuntimeModel
from model_registry import ModelSpec


def _runtime(threshold=0.1, margin=0.05):
    spec = ModelSpec("fake", input_size=1, embedding_size=2, builder=lambda: nn.Identity())
    return RuntimeModel(
        backbone="fake",
        checkpoint_path=None,
        spec=spec,
        model=nn.Identity(),
        threshold=threshold,
        margin=margin,
    )


def test_recognition_uses_person_centroid_instead_of_single_best_sample():
    runtime = _runtime()
    query = np.array([1.0, 0.0], dtype=np.float32)
    database = {
        "__backbone__": "fake",
        "alice": [
            np.array([1.0, 0.0], dtype=np.float32),
            np.array([-1.0, 0.0], dtype=np.float32),
        ],
        "bob": [
            np.array([0.8, 0.2], dtype=np.float32),
            np.array([0.8, 0.2], dtype=np.float32),
        ],
    }

    name, _score = runtime.recognize(query, database)

    assert name == "bob"


def test_recognition_requires_margin_between_top_candidates():
    runtime = _runtime(threshold=0.1, margin=0.1)
    query = np.array([1.0, 0.0], dtype=np.float32)
    database = {
        "__backbone__": "fake",
        "alice": [np.array([1.0, 0.0], dtype=np.float32)],
        "bob": [np.array([0.99, 0.01], dtype=np.float32)],
    }

    name, _score = runtime.recognize(query, database)

    assert name == "Unknown"
