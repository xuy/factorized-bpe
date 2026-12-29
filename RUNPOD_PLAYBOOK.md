# RunPod GPU Ops & Efficiency Playbook (Lessons Learned)

Hard-won operational rules from running 40+ training runs across RunPod RTX 4090, RTX 6000 Ada, L40S, A100, and H100 pods. Follow these on every new experiment to keep GPU utilization at **98–100%** and avoid silent money-burn traps.

---

## 1. Data & Network Bottlenecks (The #1 Money Trap)
- **Never upload multi-GB `.bin` shards from a home uplink to expensive GPUs.**
  - Home uplinks cap at ~3–6 MB/s (uploading 5–10 GB wastes 25–45 min of idle `$4+/hr` H100 time).
  - **Fix:** Upload only the tiny `<25 MB` bundle (`code + trained tokenizers + val`), then download Parquet shards directly from HuggingFace (`hf_hub_download`, 10 Gbps datacenter link = ~15–30s) and pack directly on the pod's CPUs (`--reuse-tokenizers --arms ...`).
- **Always use direct Parquet downloads (`hf_hub_download` + `pyarrow.parquet`) instead of `datasets` streaming.**
  - Streaming is 10–50× slower and frequently hangs on exit (`Errno 9 Bad file descriptor`). Always end prep scripts with `sys.stdout.flush(); os._exit(0)`.
- **Never stream training batches off RunPod MooseFS `/workspace`.**
  - Random reads off `/workspace` throttle H100s to ~40% util.
  - **Fix:** Load the entire `uint16` `.bin` shard into RAM once (`np.fromfile` in `RAMShardLoader`), pinning GPUs at **98–100%**.
- **Resolve HuggingFace Parquet shard names dynamically** (`HfApi().list_repo_files(...)`) instead of hardcoding `000_00001.parquet` or `-of-00011`.

## 2. Container Package & CPU Traps (`runpod/pytorch:2.4.0-py3.11-cuda12.4.1`)
- **Never run bare `pip install accelerate` or `pip install pyarrow` without pins:**
  - `accelerate` can silently upgrade `torch==2.4.1+cu124` to `torch>=2.10+cu132`, breaking CUDA on 12.x host drivers.
  - `pyarrow>=19` requires `NumPy 2.0+`, which crashes against the container's `numpy==1.26.3`.
  - **Safe install line:** `pip install -q "tokenizers>=0.20,<1.0" regex "pyarrow<19" huggingface_hub` (and if `transformers`/`accelerate` are needed, pin versions or pass `--no-deps` so `torch` is never touched).
- **Never pass `--workers $(nproc)` blindly on H100 nodes:**
  - H100 SXM hosts report `224` host vCPUs; spawning 224 Python workers blows container RAM / container cgroup limits. Always cap `--workers 16` to `24`.
- **Always set `TOKENIZERS_PARALLELISM=false` inside `ProcessPoolExecutor` workers** to avoid Rayon thread oversubscription.

## 3. GPU Selection, Health Checks & ROI
- **Always run a 2-second CUDA smoke test BEFORE uploading anything:**
  `python3 -c "import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))"`
  - Community RTX 4090s occasionally have `CUDA unknown error`; Community A100-SXM4 hosts frequently hit `Error 802` (broken NVLink fabric manager). Terminate immediately (`$0` wasted) — and if replacing a broken host, **create the replacement BEFORE terminating the broken pod** so RunPod doesn't re-assign the exact same broken slot!
- **Always pass `"supportPublicIp": True`** in RunPod GraphQL mutations so the pod exposes a direct SSH TCP port.
- **ROI rule for 65k-vocab transformers:**
  - `H100 80GB HBM3` (`3.35 TB/s` HBM3 bandwidth) is **~6× faster** than RTX 4090 on `V = 65,536` logit softmaxes — so Community H100 (`$2.69/hr`) beats Secure 4090 (`$0.89/hr`) by **~2× on $/FLOP** and **6× on wall clock**.
  - On 24 GB GPUs (RTX 4090) with `V = 65,536` + `torch.compile`, keep `micro_batch_size <= 8` (`grad_accum=16`) + `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` to avoid Inductor's 4 GiB fp32 logits clone OOM.
- **macOS `tar` uploads:** Always prefix with `COPYFILE_DISABLE=1 tar czf - ...` locally and `tar --no-same-owner -xzf -` remotely.
- **Mirror logs periodically & terminate immediately:** Never touch unrelated pods on the same account; verify `runpod_ops.py list` after every termination.
