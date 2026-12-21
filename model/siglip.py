"""Quantized SigLIP 2 image and text encoders for local CPU retrieval."""
from functools import cached_property
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

from model.weights import pinned_snapshot


class SiglipEncoder:
    name = "onnx-community/siglip2-base-patch16-224-ONNX"
    revision = "dedd1e35000301332db9d8d769b3c0f9d5af72ad"
    dimension = 768

    @cached_property
    def _path(self):
        files = ["config.json", "preprocessor_config.json", "tokenizer.model", "tokenizer_config.json",
                 "special_tokens_map.json", "onnx/vision_model_uint8.onnx", "onnx/text_model_int8.onnx"]
        return Path(pinned_snapshot(self.name, self.revision, files))

    def _session(self, filename):
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        return ort.InferenceSession(str(self._path / "onnx" / filename), options,
                                    providers=["CPUExecutionProvider"])

    @cached_property
    def _vision(self):
        # The signed ConvInteger kernel is unavailable on some CPU runtimes.
        return self._session("vision_model_uint8.onnx")

    @cached_property
    def _text(self):
        return self._session("text_model_int8.onnx")

    @cached_property
    def _tokenizer(self):
        import sentencepiece as spm

        return spm.SentencePieceProcessor(model_proto=(self._path / "tokenizer.model").read_bytes())

    @staticmethod
    def _embed(session, inputs):
        vectors, = session.run(["pooler_output"], inputs)
        norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
        if not np.isfinite(norms).all() or (norms == 0).any():
            raise ValueError("Invalid SigLIP 2 embedding")
        return vectors / norms

    def encode_page(self, png: bytes) -> np.ndarray:
        # The pinned fixed-resolution processor uses bilinear resizing and mean/std 0.5.
        with Image.open(BytesIO(png)) as image:
            rgb = image.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)
            pixels = np.asarray(rgb, dtype=np.float32) / 127.5 - 1.0
        return self._embed(self._vision, {"pixel_values": pixels.transpose(2, 0, 1)[None]})

    def encode_query(self, query: str) -> np.ndarray:
        # Gemma tokenizer with no BOS, a final EOS, and right padding to 64 tokens.
        tokenizer = self._tokenizer
        ids = tokenizer.encode(query.lower(), out_type=int)[:63] + [tokenizer.eos_id()]
        ids += [tokenizer.pad_id()] * (64 - len(ids))
        return self._embed(self._text, {"input_ids": np.asarray([ids], dtype=np.int64)})
