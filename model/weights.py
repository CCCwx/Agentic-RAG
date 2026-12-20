"""Resolve pinned BGE weights to local paths, including in offline mode."""
from pathlib import Path


def model_path(name: str, revision: str) -> str:
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    files = ["config.json", "tokenizer.json", "tokenizer_config.json",
             "special_tokens_map.json", "model.safetensors"]
    if name == "BAAI/bge-small-zh-v1.5":
        files += ["modules.json", "1_Pooling/config.json", "sentence_bert_config.json",
                  "config_sentence_transformers.json", "vocab.txt"]
    else:
        files.append("sentencepiece.bpe.model")
    try:
        root = snapshot_download(name, revision=revision, local_files_only=True)
        if all((Path(root) / file).is_file() for file in files):
            return root
    except LocalEntryNotFoundError:
        pass
    return snapshot_download(name, revision=revision, allow_patterns=files)
