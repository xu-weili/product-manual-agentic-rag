"""Explicitly download/verify pinned public weights; application inference stays offline."""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config

FILES = ("config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", config.RERANK_MODEL_FILE)


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="Allow public Hugging Face model downloads (no inference API).")
    args = parser.parse_args()
    target = Path(config.RERANK_MODEL_PATH)
    if args.download:
        os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
        from huggingface_hub import hf_hub_download
        for name in FILES:
            if name == config.RERANK_MODEL_FILE and (target / name).is_file():
                if file_sha256(target / name) == config.RERANK_MODEL_SHA256:
                    print("Verified existing weights", flush=True)
                    continue
            print(f"Downloading {name}", flush=True)
            hf_hub_download(repo_id=config.RERANK_MODEL_ID, revision=config.RERANK_MODEL_REVISION,
                            filename=name, local_dir=str(target), token=False)
    missing = [name for name in FILES if not (target / name).is_file()]
    if missing:
        raise SystemExit(f"Missing files: {missing}. Run this script with --download first.")
    hashes = {name: file_sha256(target / name) for name in FILES}
    if hashes[config.RERANK_MODEL_FILE] != config.RERANK_MODEL_SHA256:
        raise SystemExit("Weight checksum mismatch; inference must not use this file.")
    manifest = {"model_id": config.RERANK_MODEL_ID, "revision": config.RERANK_MODEL_REVISION,
                "format": "ONNX INT8", "base_model": "BAAI/bge-reranker-base", "files_sha256": hashes}
    if args.download:
        (target / "model_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({"status": "verified", "path": str(target), "revision": manifest["revision"],
                      "weights_mb": round((target / config.RERANK_MODEL_FILE).stat().st_size / 1e6, 2)}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
