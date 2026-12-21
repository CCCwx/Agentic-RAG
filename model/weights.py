"""Resolve pinned model files inside the repository's ignored checkpoints directory."""
import os
from pathlib import Path
import shutil
from tempfile import NamedTemporaryFile

from filelock import FileLock

from utils.path_tool import get_abs_path

CHECKPOINTS = Path(get_abs_path("checkpoints"))


def model_path(name: str, revision: str) -> str:
    files = ["config.json", "tokenizer.json", "tokenizer_config.json",
             "special_tokens_map.json", "model.safetensors"]
    if name == "BAAI/bge-small-zh-v1.5":
        files += ["modules.json", "1_Pooling/config.json", "sentence_bert_config.json",
                  "config_sentence_transformers.json", "vocab.txt"]
    else:
        files.append("sentencepiece.bpe.model")
    return pinned_snapshot(name, revision, files)


def pinned_snapshot(name: str, revision: str, files: list[str]) -> str:
    from huggingface_hub import hf_hub_download, try_to_load_from_cache

    root = CHECKPOINTS / name / revision
    root.mkdir(parents=True, exist_ok=True)
    with FileLock(str(root / ".prepare.lock")):
        for filename in files:
            target = root / filename
            if target.is_file() and target.stat().st_size:
                continue
            # Migrate a previous installation once. No symlinks to a user's home directory.
            cached = try_to_load_from_cache(name, filename, revision=revision)
            if isinstance(cached, str):
                _copy(Path(cached), target)
            else:
                hf_hub_download(name, filename, revision=revision, local_dir=root,
                                cache_dir=CHECKPOINTS / ".cache")
    return str(root)


def _copy(source: Path, target: Path):
    target.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=target.parent, delete=False) as tmp:
        temp = Path(tmp.name)
    try:
        shutil.copyfile(source, temp)
        os.replace(temp, target)
    finally:
        temp.unlink(missing_ok=True)


def ocr_paths() -> dict[str, str]:
    from importlib.metadata import distribution

    package = distribution("rapidocr-onnxruntime")
    root = CHECKPOINTS / "rapidocr-onnxruntime" / package.version
    root.mkdir(parents=True, exist_ok=True)
    filenames = {"det_model_path": "ch_PP-OCRv4_det_infer.onnx",
                 "rec_model_path": "ch_PP-OCRv4_rec_infer.onnx",
                 "cls_model_path": "ch_ppocr_mobile_v2.0_cls_infer.onnx"}
    with FileLock(str(root / ".prepare.lock")):
        for name in filenames.values():
            source = package.locate_file("rapidocr_onnxruntime/models/" + name)
            target = root / name
            if not target.is_file() or target.stat().st_size != source.stat().st_size:
                _copy(source, target)
    return {key: str(root / filename) for key, filename in filenames.items()}
