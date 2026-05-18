"""
Runtime model loading, embedding extraction, and nearest-neighbor recognition.

All backbones are created through the shared registry so inference, training,
and evaluation use the same model metadata and preprocessing contract.
"""

from dataclasses import dataclass
import logging

import numpy as np
import torch
from facenet_pytorch import MTCNN

from config import (
    CHECKPOINT_PATHS,
    LIVE_THRESHOLDS,
    MIN_FACE_SIZE,
    MIN_RECOGNITION_MARGIN,
    THRESHOLD,
    USE_CHECKPOINT_THRESHOLD,
)
from model_registry import ModelSpec, build_model, get_model_spec
from preprocessing import prepare_face_tensor

logger = logging.getLogger(__name__)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using: {device}")

mtcnn = MTCNN(keep_all=True, device=device, min_face_size=MIN_FACE_SIZE)


def normalize(vector):
    norm = np.linalg.norm(vector)
    return vector / norm if norm > 0 else vector


@dataclass(frozen=True)
class RuntimeModel:
    """Loaded inference state for one backbone."""

    backbone: str
    checkpoint_path: str | None
    spec: ModelSpec
    model: torch.nn.Module
    threshold: float
    margin: float

    @property
    def input_size(self) -> int:
        return self.spec.input_size

    def get_embedding_from_crop(self, face_crop_pil):
        """Extract an L2-normalized embedding from a PIL face crop."""
        try:
            tensor = prepare_face_tensor(face_crop_pil.resize((self.input_size, self.input_size)))
            with torch.no_grad():
                embedding = self.model(tensor.unsqueeze(0).to(device))
            return normalize(embedding[0].cpu().numpy())
        except Exception:
            logger.exception("Embedding extraction failed")
            return None

    def recognize(self, embedding, database):
        """Compare an embedding against per-person averaged embeddings."""
        person_scores = []
        query = normalize(np.asarray(embedding).flatten())

        for name, vectors in database.items():
            if name.startswith("__"):
                continue
            centroid = normalize(np.mean(np.asarray(vectors), axis=0))
            score = float(np.dot(query, centroid))
            person_scores.append((name, score))

        if not person_scores:
            return "Unknown", 0.0

        person_scores.sort(key=lambda item: item[1], reverse=True)
        best_name, best_score = person_scores[0]
        second_score = person_scores[1][1] if len(person_scores) > 1 else None

        if best_score < self.threshold:
            return "Unknown", best_score
        if second_score is not None and (best_score - second_score) < self.margin:
            return "Unknown", best_score
        return best_name, best_score


def load_runtime(backbone: str) -> RuntimeModel:
    """Load one backbone plus its trained checkpoint for interactive inference."""
    spec = get_model_spec(backbone)
    model = build_model(backbone).eval().to(device)
    checkpoint_path = CHECKPOINT_PATHS.get(backbone)
    runtime_threshold = THRESHOLD

    if checkpoint_path:
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
        if checkpoint["model_name"] != backbone:
            raise ValueError(
                f"Checkpoint model '{checkpoint['model_name']}' does not match backbone '{backbone}'."
            )
        model.load_state_dict(checkpoint["model_state_dict"])
        if USE_CHECKPOINT_THRESHOLD:
            runtime_threshold = float(checkpoint["validation_metrics"]["threshold"])
        print(f"Loaded checkpoint: {checkpoint_path}")

    runtime_threshold = LIVE_THRESHOLDS.get(backbone, runtime_threshold)
    print(f"Backbone: {spec.name} ({spec.embedding_size}-d, {spec.input_size}x{spec.input_size})")
    return RuntimeModel(
        backbone=backbone,
        checkpoint_path=checkpoint_path,
        spec=spec,
        model=model,
        threshold=runtime_threshold,
        margin=MIN_RECOGNITION_MARGIN,
    )
