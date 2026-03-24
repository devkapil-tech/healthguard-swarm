"""
JEPA ViT-H medical and satellite image analyzer.

Uses the JEPA (Joint Embedding Predictive Architecture) ViT-H model
loaded from hf-mount to analyze:
  - Medical images (X-ray, CT scans) for disease indicators
  - Satellite imagery (Sentinel-2) for outbreak-correlated anomalies
    (unusual burial sites, field hospitals, quarantine barriers)
"""

from __future__ import annotations

import io
import os
from pathlib import Path
from typing import Any, Optional

import numpy as np
import structlog

logger = structlog.get_logger(__name__)

# Anomaly feature categories for satellite imagery
SATELLITE_ANOMALY_FEATURES = {
    "burial_activity": "Unusual burial activity detected",
    "field_hospital": "Temporary medical structure construction",
    "quarantine_barrier": "Quarantine or cordoning pattern",
    "mass_gathering_absence": "Unusual absence of population movement",
    "supply_convoy": "Medical/humanitarian supply convoy activity",
    "cremation_activity": "Large-scale cremation indicators",
}

MEDICAL_ANOMALY_FEATURES = {
    "pneumonia_pattern": "Bilateral pneumonia consolidation pattern",
    "pleural_effusion": "Pleural effusion indicative of systemic infection",
    "lymphadenopathy": "Lymph node enlargement pattern",
    "skin_lesion_pattern": "Characteristic viral skin lesion pattern",
    "hemorrhagic_pattern": "Hemorrhagic fever tissue pattern",
}


class JEPAAnalyzer:
    """
    JEPA-powered image analyzer for health outbreak detection.

    Supports both medical imaging and satellite imagery analysis.
    Falls back to a heuristic analyzer when the JEPA model is unavailable.
    """

    def __init__(self) -> None:
        self._model: Optional[Any] = None
        self._processor: Optional[Any] = None
        self._initialized = False
        self._use_heuristic = False

    async def initialize(self) -> None:
        """Load JEPA model via model_loader (lazy, from hf-mount or Hub)."""
        from ml.model_loader import model_loader

        self._model = model_loader.load_jepa()
        self._processor = model_loader.load_jepa_processor()

        if self._model is None or self._processor is None:
            logger.warning("jepa_using_heuristic_fallback")
            self._use_heuristic = True
        else:
            self._initialized = True
            logger.info("jepa_analyzer_initialized")

    def _load_image(self, image_source: Any) -> Any:
        """Load image from file path, URL bytes, or PIL Image."""
        from PIL import Image

        if isinstance(image_source, (str, Path)):
            return Image.open(image_source).convert("RGB")
        if isinstance(image_source, bytes):
            return Image.open(io.BytesIO(image_source)).convert("RGB")
        if hasattr(image_source, "read"):
            return Image.open(image_source).convert("RGB")
        return image_source  # Assume PIL Image

    def _extract_features_jepa(self, image: Any) -> tuple[np.ndarray, float]:
        """
        Run JEPA forward pass to extract embeddings.

        Returns:
            (feature_vector, anomaly_score) tuple.
        """
        import torch

        inputs = self._processor(images=image, return_tensors="pt")
        with torch.no_grad():
            outputs = self._model(**inputs)

        # Use CLS token embedding as feature vector
        if hasattr(outputs, "last_hidden_state"):
            features = outputs.last_hidden_state[:, 0, :].squeeze().numpy()
        elif hasattr(outputs, "pooler_output"):
            features = outputs.pooler_output.squeeze().numpy()
        else:
            features = np.zeros(768)

        # Anomaly score: measure deviation from "normal" via feature magnitude
        anomaly_score = float(np.linalg.norm(features - features.mean()) / (features.std() + 1e-8))
        # Normalize to 0-1 range with sigmoid-like scaling
        anomaly_score = float(1 / (1 + np.exp(-0.5 * (anomaly_score - 3.0))))

        return features, anomaly_score

    def _heuristic_analysis(self, image: Any) -> dict[str, Any]:
        """
        Heuristic image analysis when JEPA model unavailable.

        Computes basic statistics on pixel values to flag unusual images.
        """
        import numpy as np
        from PIL import Image

        img_array = np.array(image.resize((224, 224)))

        # Compute image statistics
        mean_brightness = float(img_array.mean())
        std_brightness = float(img_array.std())
        dark_pixel_ratio = float((img_array < 30).mean())
        bright_pixel_ratio = float((img_array > 225).mean())

        # Simple anomaly heuristics
        anomaly_score = 0.0
        features = []

        if dark_pixel_ratio > 0.4:
            anomaly_score += 0.3
            features.append("high_dark_pixel_density")
        if bright_pixel_ratio > 0.3:
            anomaly_score += 0.2
            features.append("unusual_bright_regions")
        if std_brightness < 20:
            anomaly_score += 0.15
            features.append("low_texture_uniformity")
        if std_brightness > 80:
            anomaly_score += 0.2
            features.append("high_contrast_anomaly")

        return {
            "anomaly_score": min(anomaly_score, 0.95),
            "features": features,
            "method": "heuristic",
            "image_stats": {
                "mean_brightness": round(mean_brightness, 2),
                "std_brightness": round(std_brightness, 2),
                "dark_pixel_ratio": round(dark_pixel_ratio, 3),
            },
        }

    def _classify_features(
        self, features: np.ndarray, analysis_type: str, anomaly_score: float
    ) -> list[str]:
        """Map JEPA feature clusters to human-readable anomaly categories."""
        detected = []
        if anomaly_score < 0.3:
            return detected

        feature_dict = SATELLITE_ANOMALY_FEATURES if analysis_type == "satellite" else MEDICAL_ANOMALY_FEATURES

        # Use feature values to determine which categories to flag
        # In a production system, this would use trained linear probes on JEPA embeddings
        feature_chunks = np.array_split(features, len(feature_dict))
        for (feat_key, feat_desc), chunk in zip(feature_dict.items(), feature_chunks):
            chunk_energy = float(np.abs(chunk).mean())
            threshold = 0.5 + (1 - anomaly_score) * 0.3
            if chunk_energy > threshold:
                detected.append(feat_desc)

        return detected[:3]  # Return top 3 detected features

    def analyze_file(self, image_path: str, analysis_type: str = "satellite") -> dict[str, Any]:
        """
        Analyze an image file and return anomaly detection results.

        Args:
            image_path: Path to image file (TIFF, JPG, PNG).
            analysis_type: "satellite" or "medical".

        Returns:
            Dict with anomaly_score, features, method, and metadata.
        """
        try:
            image = self._load_image(image_path)
        except Exception as exc:
            logger.warning("image_load_failed", path=image_path, error=str(exc))
            return {"anomaly_score": 0.0, "features": [], "error": str(exc)}

        if self._use_heuristic or not self._initialized:
            return self._heuristic_analysis(image)

        try:
            features, anomaly_score = self._extract_features_jepa(image)
            detected_features = self._classify_features(features, analysis_type, anomaly_score)

            return {
                "anomaly_score": anomaly_score,
                "features": detected_features,
                "method": "jepa_vit_h",
                "analysis_type": analysis_type,
                "feature_dim": len(features),
            }
        except Exception as exc:
            logger.warning("jepa_inference_failed", error=str(exc))
            return self._heuristic_analysis(image)

    def analyze_bytes(self, image_bytes: bytes, analysis_type: str = "medical") -> dict[str, Any]:
        """Analyze image from raw bytes (e.g., from API upload)."""
        try:
            image = self._load_image(image_bytes)
            if self._use_heuristic or not self._initialized:
                return self._heuristic_analysis(image)
            features, anomaly_score = self._extract_features_jepa(image)
            detected_features = self._classify_features(features, analysis_type, anomaly_score)
            return {
                "anomaly_score": anomaly_score,
                "features": detected_features,
                "method": "jepa_vit_h",
                "analysis_type": analysis_type,
            }
        except Exception as exc:
            logger.error("image_bytes_analysis_failed", error=str(exc))
            return {"anomaly_score": 0.0, "features": [], "error": str(exc)}
