# Qwen4-35B-A3B-BE on two DGX Sparks (TP2)

**Private work in progress.** Our uncensored Qwen4-35B-A3B-BE served tensor-parallel across two DGX Sparks with
[Hibana](https://github.com/sharar-project/hibana), plus two patches that add Qwen4 to Hibana's two-Spark mode.

## Results (7 Dec 2026, spark-head + spark-worker, our weights)

All numbers come from `bench/tpbench.py` with a fresh tagged prompt on every request, greedy decoding, thinking off and
400-token answers. Speeds are tok/s.

| | 1 user (code / prose) | 4 users total | 8 users | 16 users | 64 users | 128 users | 108K prompt: read / decode |
|---|---|---|---|---|---|---|---|
| **Two Sparks, Hibana fast** (DFlash2) | 136-147 (181-199 / 101-109) | 230-284 | 362-414 | 580-731 | | | **16.7 s** / 93-194 |
| **Two Sparks, Hibana throughput** (MTP, up to 128) | 105 | | 357-391 | **674-824** | **1,272-1,328** | **1,539-1,799** | |
| One Spark, Basalt release | **158 (197 / 123)** | 146-162 | 201-210 | 201-207 | | | 25.6 s / 121-222 |
| One Spark, Hibana throughput (6 Dec) | 88 | | 285-295 | 513-539 | 1,085-1,182 | 1,515-1,552 | |

What this means:

- **One user:** our one-Spark Basalt build is still faster. Hibana on two Sparks plateaus at about 140 tok/s. A
  speculative round takes 24 ms, because the drafter is copied on both Sparks and every layer does two all-reduces.
- **Many users:** two Sparks give each user about 56 tok/s at 16 users, where one Spark gives about 33. Total
  throughput is lower than two separate Sparks each serving its own copy (about 1,050 at 16 and 2,270 at 64), so
  choose by what you need: per-user speed (TP2) or the most total tokens (two copies).
- **Long prompts:** two Sparks read a 108K-token prompt in 16.7 s (about 6,500 tok/s), against 25.6 s on one Spark.
- **Quality** matches one Spark: GSM8K 97.0%, MMLU-Pro 79.5%, tool calls 7/7, thinking split 5/5.

## Why two Sparks are slower than one for a single user

Basalt, our fastest one-Spark engine, has no tensor parallel, so TP2 uses Hibana, which is about 25% slower per Spark.
Qwen4-35B-A3B only touches ~3B parameters per token, so halving the weights saves little, while every speculative
round adds a replicated drafter and about 80 network all-reduces. Result: 24.4 ms per round at 3.47 tokens, about 140
tok/s, against 158 on one Spark. Two Sparks win on prompt reading and on per-user speed with many users.
Full reasoning in `docs/NOTES.md`.

## Other builds checked

- **JMNI-Labs (Hyperflare/Flare):** their headline numbers (760 tok/s, 29K prefill) are RTX 5090 numbers. On one
  Spark their Qwen4 build does 75 tok/s sustained / 138 coding peak, under our 158 (code 197). They have no Qwen4 TP2
  build; their two-Spark build is Qwen3.8 Flash Next at 145 coding peak. Details in `docs/NOTES.md`.
- **joeynyc:** no public Qwen4 TP2 build (76 GitHub repos and Hugging Face checked).
- **vLLM (claidler recipe, RoCEnante all-reduce):** being measured on our weights; results will be added here.

## Setup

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

Credits: Hibana (sharar-project, Apache-2.0), RadixArk's DFlash2 drafter.
