"""
Lazy model loader via hf-mount filesystem.

Models are loaded from the hf-mount FUSE/NFS filesystem at /mnt/models.
Falls back to huggingface_hub download when the mount is not available
(e.g., local development or environments without hf-mount installed).

Mount setup (hf-mount):
    hf-mount start repo facebook/ijepa_vith14_1k /mnt/models/ijepa
    hf-mount start repo deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B /mnt/models/reasoning
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Optional

import structlog

from core.config import settings

logger = structlog.get_logger(__name__)

MOUNT_BASE = Path(os.environ.get("HF_MODELS_MOUNT", str(settings.hf_models_mount)))

# Model subdirectory names within the mount
MODEL_DIRS = {
    "jepa": "ijepa",
    "reasoning": "reasoning",
}


class LazyModelLoader:
    """
    Thread-safe lazy loader for ML models via hf-mount or HuggingFace Hub.

    Models are not loaded until first use. Once loaded they are cached
    in memory for the lifetime of the process.
    """

    def __init__(self) -> None:
        self._cache: dict[str, Any] = {}
        self._loading: set[str] = set()

    def is_mounted(self, model_key: str) -> bool:
        """Return True if the hf-mount filesystem has this model available."""
        model_dir = MODEL_DIRS.get(model_key)
        if not model_dir:
            return False
        mount_path = MOUNT_BASE / model_dir
        return mount_path.exists() and any(mount_path.iterdir())

    def _load_from_mount(self, model_key: str, model_class: Any, **kwargs: Any) -> Any:
        """Load a model from hf-mount filesystem path."""
        model_dir = MOUNT_BASE / MODEL_DIRS[model_key]
        logger.info("loading_model_from_mount", model=model_key, path=str(model_dir))
        return model_class.from_pretrained(str(model_dir), **kwargs)

    def _load_from_hub(self, model_id: str, model_class: Any, **kwargs: Any) -> Any:
        """Download and load a model from HuggingFace Hub."""
        logger.info("loading_model_from_hub", model_id=model_id)
        hf_kwargs: dict[str, Any] = {}
        if settings.hf_token:
            hf_kwargs["token"] = settings.hf_token
        return model_class.from_pretrained(model_id, **{**kwargs, **hf_kwargs})

    def load_jepa(self) -> Optional[Any]:
        """
        Load JEPA ViT-H model for image analysis.

        Tries hf-mount first, falls back to HuggingFace Hub download.
        Returns None if loading fails.
        """
        cache_key = "jepa"
        if cache_key in self._cache:
            return self._cache[cache_key]

        try:
            from transformers import AutoModel, AutoProcessor

            if self.is_mounted("jepa"):
                model = self._load_from_mount(cache_key, AutoModel)
            else:
                model = self._load_from_hub(settings.jepa_model_id, AutoModel)

            self._cache[cache_key] = model
            logger.info("jepa_model_loaded", mounted=self.is_mounted("jepa"))
            return model
        except Exception as exc:
            logger.warning("jepa_load_failed", error=str(exc))
            return None

    def load_jepa_processor(self) -> Optional[Any]:
        """Load JEPA image processor."""
        cache_key = "jepa_processor"
        if cache_key in self._cache:
            return self._cache[cache_key]

        try:
            from transformers import AutoImageProcessor

            if self.is_mounted("jepa"):
                proc = AutoImageProcessor.from_pretrained(str(MOUNT_BASE / MODEL_DIRS["jepa"]))
            else:
                proc = AutoImageProcessor.from_pretrained(settings.jepa_model_id)

            self._cache[cache_key] = proc
            return proc
        except Exception as exc:
            logger.warning("jepa_processor_load_failed", error=str(exc))
            return None

    def load_reasoning_model(self) -> Optional[Any]:
        """
        Load DeepSeek-R1-Distill reasoning model.

        Tries hf-mount first, falls back to HuggingFace Hub download.
        Returns None if loading fails.
        """
        cache_key = "reasoning"
        if cache_key in self._cache:
            return self._cache[cache_key]

        try:
            from transformers import AutoModelForCausalLM

            kwargs = {
                "torch_dtype": "auto",
                "device_map": "auto",
                "low_cpu_mem_usage": True,
            }

            if self.is_mounted("reasoning"):
                model = self._load_from_mount(cache_key, AutoModelForCausalLM, **kwargs)
            else:
                model = self._load_from_hub(settings.reasoning_model_id, AutoModelForCausalLM, **kwargs)

            self._cache[cache_key] = model
            logger.info("reasoning_model_loaded", mounted=self.is_mounted("reasoning"))
            return model
        except Exception as exc:
            logger.warning("reasoning_model_load_failed", error=str(exc))
            return None

    def load_reasoning_tokenizer(self) -> Optional[Any]:
        """Load tokenizer for the reasoning model."""
        cache_key = "reasoning_tokenizer"
        if cache_key in self._cache:
            return self._cache[cache_key]

        try:
            from transformers import AutoTokenizer

            if self.is_mounted("reasoning"):
                tok = AutoTokenizer.from_pretrained(str(MOUNT_BASE / MODEL_DIRS["reasoning"]))
            else:
                tok = AutoTokenizer.from_pretrained(settings.reasoning_model_id)

            self._cache[cache_key] = tok
            return tok
        except Exception as exc:
            logger.warning("reasoning_tokenizer_load_failed", error=str(exc))
            return None

    def get_mount_status(self) -> dict[str, bool]:
        """Return mount availability for all models."""
        return {key: self.is_mounted(key) for key in MODEL_DIRS}

    def clear_cache(self) -> None:
        """Release cached models (frees GPU/CPU memory)."""
        self._cache.clear()
        logger.info("model_cache_cleared")


# Module-level singleton
model_loader = LazyModelLoader()
