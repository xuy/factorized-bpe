from huggingface_hub import snapshot_download

for size, rev in [
    ("0.8B", "2fc06364715b967f1860aea9cf38778875588b17"),
    ("35B-A3B", "2508b2437e382c605eb0fc52b83f5545960f6b4a"),
]:
    snapshot_download(
        "Qwen/Qwen3.5-" + size,
        revision=rev,
        local_dir=size,
        allow_patterns=["*.json", "*.safetensors"],
        max_workers=6,
    )
    print("ready", size, flush=True)
