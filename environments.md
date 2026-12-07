# Recorded environments

Keep model environments separate. The recorded model families used different
software and hardware.

| Campaign | Torch | Transformers | PEFT | bitsandbytes | Accelerate | Hardware |
|---|---|---|---|---|---|---|
| Repeated Qwen and weighted controls | 2.11.0+cu128 | 5.5.4 | 0.19.1 | 0.49.2 | 1.13.0 | RTX 3070 Ti 8 GB |
| Gemma v5 | 2.14.1+cu130 | 5.5.4 | 0.19.1 | 0.49.2 | 1.13.0 | NVIDIA L4 |
| mT5 suite | 2.14.1+cu130 | 4.57.1 | Not used | Not used | 1.11.0 | Colab cloud GPUs |
| Earlier prompting | 2.8.0+cu126 | 4.57.1 | As archived for adapter runs | 0.48.1 | 1.11.0 | RTX 3070 Ti 8 GB |

mT5 also used SentencePiece 0.2.1 and huggingface-hub 0.36.0. Its training was
FP32, with microbatch four and accumulation four. Qwen used NF4 double
quantization, BF16 compute, microbatch one and accumulation eight. Gemma used
NF4 and the recorded BF16 frozen-matrix/FP32-vector policy at training and
reload. The effective batch sizes are 16 for mT5 and eight for Qwen/Gemma.

Install the CUDA Torch build supported by the chosen runtime first. Then pin
the remaining packages to the appropriate row and install this project with
`pip install -e . --no-deps`. GPU execution is explicit. Plan and recorded-score
verification commands do not allocate a GPU.

## Measured hardware and runtime

The 18 original Qwen QLoRA fits completed on the documented RTX 3070 Ti 8 GB
setup. PyTorch CUDA peak allocation ranged from **5.368 to 7.314 GiB** and peak
reservation from **6.367 to 22.420 GiB**. Reservation exceeded 8 GiB in **9 of
18** fits, including Phone UABSA seed 42 (9,015,656,448 bytes). The three
weighted Food fits reserved 6.367–6.992 GiB, so the combined figure is **9 of
21** fits with matched allocator logs. The three weighted Phone fits have
recorded Trainer runtimes (3,512.8–3,934.1 s) and no logged allocator peaks.

| Original Qwen workload | Trainer runtime (s) | Fits with peak reserved above 8 GiB |
|---|---:|---:|
| Food UABSA | 3,200.9–3,682.7 | 0/3 |
| Laptop UABSA | 3,479.6–4,447.0 | 0/3 |
| Phone UABSA | 1,567.8–3,585.2 | 1/3 |
| Food TASD | 4,061.3–4,182.9 | 2/3 |
| Laptop TASD | 10,322.1–10,904.2 | 3/3 |
| Phone TASD | 9,753.1–15,707.5 | 3/3 |

At seed 13, Food, Laptop and Phone TASD took 1.10×, 2.80× and 4.27× as long
as Food UABSA, respectively. The cloud L4 records include 19.62 GiB allocated
and 21.49 GiB reserved for FP32 mT5, and 11.15 GiB allocated for Gemma with
reservation unlogged.

The Qwen measurements establish practical completion for the documented
configuration. Allocator reservation and elapsed Trainer time cannot resolve
where bytes reside or attribute slowdown to host-memory spill. Host RAM,
PCIe transfers, CPU utilization and energy were unmeasured. The study did
not run a controlled cross-model hardware efficiency comparison.
