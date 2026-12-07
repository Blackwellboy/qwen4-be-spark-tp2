# Qwen4-35B-A3B-BE on two DGX Sparks (TP2)

**Private work in progress.** Our uncensored Qwen4-35B-A3B-BE served tensor-parallel across two DGX Sparks. The main
build is vLLM (claidler's two-Spark recipe) running **our own NVFP4 checkpoint**; the second is
[Hibana](https://github.com/sharar-project/hibana) with two patches, which scales further for very many users.

## Results (7 Dec 2026, spark-head + spark-worker, our weights)

All numbers come from `bench/tpbench.py`: a fresh tagged prompt on every request, greedy decoding, thinking off,
400-token answers. Speeds are tok/s.

| | 1 user (code / prose / chat) | 4 users | 8 users | 16 users | 32 users | 64 users | 108K prompt read | MMLU-Pro |
|---|---|---|---|---|---|---|---|---|
| **Two Sparks, vLLM, our NVFP4 experts** (`serve-vllm-tp2.sh`) | **168-180 (221-226 / 128-130 / 137-144)** | **313-345** | 400-440 | 568-827 | 901-1,155 | 938-1,136 | **16.6 s** | **81.5%** |
| Two Sparks, vLLM, claidler 4-bit on our FP8 | 168-189 (226-230 / 118-119 / 123-143) | 294-392 | 376-482 | 579-772 | 869-1,076 | 925-1,085 | 17.0 s | 77.5% |
| Two Sparks, Hibana fast (DFlash2) | 136-147 (181-199 / 101-109 / 105-116) | 230-284 | 362-414 | 580-731 | | | 16.7 s | 79.5% |
| Two Sparks, Hibana throughput (MTP, 128 seats) | 105 | | 357-391 | 674-824 | | 1,272-1,328 | | |
| One Spark, Basalt release (our best single box) | 158 (197 / 123 / 122) | 146-162 | 201-210 | 201-207 | | | 25.6 s | 80.0% |
| One Spark, vLLM, our NVFP4 experts | 126 (160 / 91 / 91) | 200-246 | 246-291 | 382-507 | 585-719 | | 19.6-22 s | |

Quality of the main build: GSM8K 98.5%, MMLU-Pro 81.5% (the best of every build we ran), tool calls 7/7, thinking 5/5.

What this means:

- **One user:** two Sparks with vLLM beat our best single Spark: 168-180 vs 158 overall, 221-226 vs 197 on code.
- **TP2 or two separate Sparks?** Up to about 32 users, TP2 is as good or better: at 16 users each person gets 57-68
  tok/s on TP2 against 35-48 on two separate copies, long prompts are read faster, and all memory forms one pool
  (14.5M KV tokens, 1M context per request). From about 64 users, two separate copies give ~25% more total tokens
  and survive one box failing. For 64-128 users on one TP2 pair, Hibana throughput goes furthest (up to 1,799 at 128).
- **Why Hibana TP2 is slower than one Spark for one user:** see below.

## Why Hibana on two Sparks is slower than one Spark for a single user

Basalt, our fastest one-Spark engine, has no tensor parallel, so Hibana TP2 starts ~25% behind per Spark.
Qwen4-35B-A3B only touches ~3B parameters per token, so halving the weights saves little, while every speculative
round adds a replicated drafter and about 80 network all-reduces: 24.4 ms per round at 3.47 tokens, about 140 tok/s.
vLLM's TP2 path (RoCEnante one-shot all-reduce on both rails, fused DFlash2 verify) cuts that overhead, which is why
it overtakes the single Spark.

## Other builds checked

- **cfkydev (SGLang TP2), JimmyHungTW (TensorFold TP2), JMNI-Labs (Flare):** all below ours on code, prose and many
  users by their own published numbers. JMNI's big numbers (760 tok/s, 29K prefill) are RTX 5090 numbers; they have no
  Qwen4 TP2 build. joeynyc: no public Qwen4 TP2 build. Details and links in `docs/NOTES.md`.
- **claidler's vLLM recipe** claims ~234 on stock FP8; on our harness and weights it measured 168-189. Its 4-bit
  load-time experts cost ~4 points of MMLU-Pro; using our own NVFP4 experts instead keeps the speed and the quality.

## Setup: vLLM two-Spark build (main)

1. Both Sparks: ConnectX-7 linked on both rails, passwordless ssh head to worker, Docker with
   `vllm/vllm-openai:qwen4`. Put our NVFP4 checkpoint (`Ours-Heretic-NVFP4-s6t149`) and RadixArk's DFlash2 drafter at
   the same paths on both. If the worker can only reach the weights over a slow NAS, vLLM times out while loading:
   share the head's local copy over the RoCE link instead (commands in `scripts/serve-vllm-tp2.sh`).
2. Clone [claidler/qwen4-35b-a3b-dgx-spark](https://github.com/claidler/qwen4-35b-a3b-dgx-spark) (tested at
   6459eeb) on the head.
3. Head: `CLAIDLER=... MODEL_DIR=... DFLASH_DIR=... PEER=<worker IP> scripts/serve-vllm-tp2.sh fast` (16 seats) or
   `throughput` (64 seats). It applies `patches/0003` (a quant-config override and a longer engine-ready timeout) and
   serves on :8000 as `qwen-4`.

## Setup: Hibana two-Spark build

1. Both Sparks: ConnectX-7 linked, passwordless ssh from head to worker, the same user-independent paths. Copy our
   NVFP4 weights (`BlackwellBoy/Qwen4-35B-A3B-BE-NVFP4`) and RadixArk's DFlash2 drafter to local disk, then run
   `scripts/setup-node.sh MODEL_DIR DRAFT_DIR` on each.
2. Give both RoCE twins (`enp1s0f0np0`, `enP2p1s0f0np0`) an IPv4 address on each Spark. Hibana's RDMA all-reduce needs
   two devices, and it is 10-15% faster than NCCL.
3. Head only: `scripts/install-hibana.sh` (Hibana 8969714 + `patches/`).
4. Head: `PEER=<worker IP> scripts/serve-tp2.sh fast` for 1-4 users, or `throughput` for many.

## Patches

- `0001`: allow Qwen4 under `--tp 2`, opt-in NVFP4 KV on two Sparks (`HIBANA_TP_NVFP4_KV=1`, measured slightly
  slower), and `HIBANA_TP_SKIP_COPY=1` so the launcher does not rsync 45 GB of weights to the peer.
- `0002`: DFlash2 on two Sparks. Upstream wraps the vocabulary-parallel lm_head in a `ShortlistHead`, so each Spark
  drafted from its own half of the vocabulary and the two verified different drafts, which garbled the output. The
  patch uses `VocabParallelHead` (with a `topk`), and both Sparks now draft identical tokens.
  `HIBANA_DEBUG_DRAFTS=1` checks this live.
- `0003` (claidler's start.sh): `QUANT_CONFIG_OVERRIDE` so our NVFP4 experts load as-is while the dense trunk is
  quantized at load (`scripts/qc-trunk4.json`), and `VLLM_ENGINE_READY_TIMEOUT_S=3600` for slow first loads.

Credits: claidler's qwen4-35b-a3b-dgx-spark recipe and the vLLM qwen4 image, Hibana (sharar-project, Apache-2.0),
RadixArk's DFlash2 drafter.
