"""Local multi-vector page and query encoding. No chat backend or custom model code."""
from functools import cached_property
from io import BytesIO
import os
from threading import Lock

import numpy as np
from PIL import Image

from model.weights import pinned_snapshot


class ColPaliEncoder:
    name = "vidore/colpali-v1.3-hf"
    revision = "133a9eb02947310513f52f8f0d39d622e0eab8dc"
    dimension = 128

    def __init__(self):
        self.device = os.getenv("RAG_VISUAL_DEVICE", "auto").strip().lower()
        if self.device not in {"auto", "cpu", "cuda"}:
            raise ValueError("RAG_VISUAL_DEVICE must be auto, cpu or cuda")
        self._lock = Lock()

    @cached_property
    def _backend(self):
        import torch
        from transformers import ColPaliConfig, ColPaliForRetrieval, ColPaliProcessor

        device = self.device
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("RAG_VISUAL_DEVICE=cuda requires a CUDA-enabled PyTorch installation")
        dtype = torch.float32
        if device == "cuda":
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        files = ["config.json", "preprocessor_config.json", "tokenizer.json", "tokenizer_config.json",
                 "special_tokens_map.json", "model.safetensors.index.json",
                 "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"]
        path = pinned_snapshot(self.name, self.revision, files)
        processor = ColPaliProcessor.from_pretrained(path, local_files_only=True, use_fast=True)
        # The checkpoint declares FP32 for the nested Gemma even though its tensors
        # are BF16. Avoid a transient full-precision copy in VRAM during loading.
        config = ColPaliConfig.from_pretrained(path, local_files_only=True)
        config.vlm_config.text_config.dtype = dtype
        config.vlm_config.vision_config.dtype = dtype
        model = ColPaliForRetrieval.from_pretrained(
            path, config=config, local_files_only=True, use_safetensors=True, dtype=dtype,
        ).to(device=device, dtype=dtype).eval()
        return model, processor

    def _encode(self, **inputs) -> np.ndarray:
        import torch

        # Process a single page at a time. Never hold the whole corpus in GPU memory.
        with self._lock, torch.inference_mode():
            model, processor = self._backend
            batch = processor(**inputs, return_tensors="pt").to(model.device)
            result = model(**batch, use_cache=False).embeddings[0]
            return result.float().cpu().numpy()

    def encode_page(self, png: bytes) -> np.ndarray:
        with Image.open(BytesIO(png)) as image:
            return self._encode(images=[image.convert("RGB")])

    def encode_query(self, query: str) -> np.ndarray:
        return self._encode(text=[query], truncation=True, max_length=128)
