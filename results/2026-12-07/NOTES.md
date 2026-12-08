# Two-Spark (TP2) build of our Qwen4-35B-A3B-BE: working notes

Started 7 Dec 2026 (03:10 AEDT). Sparks: spark-head (rank 0) + spark-worker (rank 1). Newest entry last.

## What exists (checked before starting)

- **Basalt has no multi-machine mode.** `gpu-mode` peer/split work across cards in one box only; `tensor` is reserved and
  refused for every model (docs/configuration/gpus.md, fb5945a32). So no Basalt TP2.
- **Hibana** (sharar-project/hibana) has `--tp 2` for the 27B and Flash-Next, with its own RDMA one-shot all-reduce
  (19 us per 160 KiB vs NCCL's 51, inside a CUDA graph). Qwen4 runs on the Flash-Next model code but the launcher
  refused `--tp 2` for it. Port: `hibana-patches/` (allow qwen4, opt-in NVFP4 KV on two Sparks, skip the model copy
  to the peer when it already has the files).
- **vLLM TP2, public:** claidler/qwen4-35b-a3b-dgx-spark: 234.5 tok/s one stream (no-think), 177.8 thinking, 507 total
  at 4 (vllm/vllm-openai:qwen4, load-time NVFP4 trunk + MXFP4 experts from the FP8 checkpoint, DFlash2 k=7, NVFP4 KV,
  b12x RoCE one-shot all-reduce). MyLLMBox cluster recipe: 203 code at 1, 1,060 at 16.
- arXiv 2611.20289 (vLLM, Qwen3.6-35B-A3B NVFP4): TP2 cuts one-user step time to 0.7x; at 64 users two separate
  Sparks beat TP2 on 11 of 13 models. So the fair multi-user baseline is two independent Sparks, not one.

## Setup notes

- Hibana TP needs the same paths on both ranks: `/srv/qtp/{hibana,hfcache,models}` on both (sudo mkdir, chown).
- Our NVFP4 (`Ours-Heretic-NVFP4-s6t149`): spark-head local copy; spark-worker reads the NAS (no room). NAS reads ~60 MB/s.
- Disk: removed spark-head's docker build cache and two duplicate NVFP4 folders (Fast and stock, both on the NAS with matching
  sizes), and spark-worker's two GLM-5.3 images.
- `tpbench.py`: fresh tagged prompt every request; one user by kind; N users total + per-stream; long prompts.

## 7 Dec, 03:40-05:00 AEDT: Hibana TP2 running

- spark-head's second rail (`enP2p1s0f0np0`) had no IPv4, so Hibana's RDMA one-shot ("two RDMA devices") refused to start.
  Added `198.51.100.10/24` there at runtime and set the device unmanaged in NetworkManager (NM stripped the address
  otherwise). Not persistent: a reboot undoes it. spark-worker already has `198.51.100.14`.
- One Spark reading the PLE table from the NAS: 24 tok/s (the host gather hits NFS). On two Sparks the PLE heads are
  resident in GPU memory, so NFS only slows the load (rank 1 loads in ~140 s from the NAS, rank 0 74 s from local disk).
- **Bug found and fixed: DFlash2 under TP2 wrote garbage.** For Qwen4 Hibana swaps in a `ShortlistHead` over
  `model.lm_head` for the draft selector; on two Sparks that head is vocabulary-parallel, so each rank drafted from
  its own half of the vocabulary with local ids, and the ranks verified different drafts (checked with
  `HIBANA_DEBUG_DRAFTS=1`: same inputs and hidden state, different drafts). Fix: under TP use `VocabParallelHead`
  (with a `topk`), patch 0002. After the fix 24/24 rounds drafted the same tokens on both ranks and answers are correct.
- MTP drafting and no drafting were correct from the start.

| Hibana TP2 (spark-head+spark-worker), fast profile, FP8 KV, greedy, thinking off, 400 tokens | one user all | code | prose | structured | chat | 4 users total | 4 users per-stream |
|---|---|---|---|---|---|---|---|
| MTP | 113 | 123 | 103 | 126 | 108 | 244-269 | 76-77 |
| DFlash2 (fixed) | 136 | **199** | 107 | 196 | 105 | 230-284 | 85-108 |
| One Spark refs: Hibana fast DFlash2 (6 Dec) | 106 | 163 | 82 | | | 190-212 | |
| One Spark refs: Basalt release | | 176-179 | 101 | | 115 | 144-162 | 43 |

## 7 Dec, 05:00-05:40: tuning sweep (one user, one round each, so +-10% noise) and the throughput profile

| Hibana TP2 fast + DFlash2 variant | one user all | code | prose | 4 users total |
|---|---|---|---|---|
| default (depth 9) | 136 | 199 | 107 | 230-284 |
| depth 12 | 128 | 170 | 93 | |
| depth 7 | **147** | 188 | 109 | |
| NVFP4 KV (Qwen4's own K/V rounding) | 127 | 183 | 101 | 203-299 |
| NCCL all-reduce instead of RDMA one-shot | 121 | 180 | 95 | |
| FP8 draft head instead of 2-bit | 140 | 171 | 98 | |

The RDMA one-shot all-reduce is worth ~10-15% over NCCL at one user. Depth 7-9 is the sweet spot.

| Hibana `--throughput` (MTP, up to 64) | 1 user | 8 users total | 16 | 64 |
|---|---|---|---|---|
| **TP2** (per-stream median) | 105 | 357-391 (52-62) | 674-824 (56-58) | 1,272-1,328 (27-29) |
| One Spark (6 Dec, HIBANA.md) | 88 | 285-295 | 513-539 | 1,085-1,182 |
| Two separate Sparks (2x one Spark) | 88 | ~580 | ~1,050 | ~2,270 |

So for total throughput, two separate Sparks beat TP2 (about 1.5x at 16, 1.75x at 64), as the arXiv paper found for
vLLM. TP2's win is per-user speed: at 16 users each stream gets ~56 tok/s, against ~33 on one Spark.

## 7 Dec, 05:40-06:30: batch sizes and long prompts

- fast + DFlash2 with up to 16 requests (depths 2:7,4:6,8:4,16:3): 1 user 131, 4 users 212-270, 8 users 362-414 (54-71
  each), 16 users 580-731. About the same as `--throughput` at 8-16, so no need for a middle profile.
- `--throughput` with up to 128 requests: 16 users 604-745, 64 users 1,284-1,320, **128 users 1,539-1,799** (15-16 each).
  One Spark gave 1,515-1,552 at 128: TP2 adds little at 128. Two separate Sparks would give ~3,000.
- **Long prompts (fast, depth 7, one user, fresh random-word document + question):** 27K tokens read in 3.9 s
  (~7,000 tok/s), then 184-188 code / 100 prose. **108K tokens read in 16.7 s (~6,500 tok/s), then 192-194 code /
  93 prose.** One Spark: Basalt 106 median at 128K (prefill ~4,000 tok/s), Hibana exact 56 at 128K (26 s prefill).
  Long context is where TP2 shines: decode barely drops with context, prefill is ~1.6x.

## 7 Dec, 06:40-07:20: fair one-Spark baseline on the same harness (spark-head, Basalt release build + GPTQ pack)

| Same tpbench.py, greedy, thinking off | 1 user all | code | prose | chat | 4 users | 8 users | 16 users | 27K: prefill / decode | 108K: prefill / decode |
|---|---|---|---|---|---|---|---|---|---|
| **Basalt, one Spark** (release) | **158** | **197** | **123** | **122** | 146-162 | 201-210 | 201-207 | 6.1 s / 123-219 | 25.6 s / 121-222 |
| Hibana TP2 fast DFlash2 (depth 7-9) | 136-147 | 181-199 | 101-109 | 105-116 | 230-284 | 362-414 | 580-731 | 3.9 s / 100-188 | 16.7 s / 93-194 |
| Hibana TP2 throughput (MTP) | 105 | 115 | 93 | 97 | | 357-391 | 674-824 | | |

**Honest read:** for one user, our single-Spark Basalt build is still faster than Hibana on two Sparks (158 vs ~140;
Basalt's kernels and drafter path beat Hibana's, and TP2's halved verify is eaten by the replicated drafter and the
all-reduces: 24.4 ms a round at 3.47 tokens). TP2 wins on prefill (1.5x) and on many users (1.6-1.9x Basalt at 4,
1.8-2x at 8, 3-3.6x at 16). The big single-user hope on two Sparks is vLLM + RoCEnante (claidler, 234 claimed).

## 7 Dec, 07:30: quality of Hibana TP2 fast (DFlash2 depth 7), same scripts as multiuser/HIBANA.md

| | GSM8K 200 (thinking, greedy) | MMLU-Pro 200 (greedy) | Tool calls | Thinking split |
|---|---|---|---|---|
| **TP2 fast** | 97.0% (194) | 79.5% (159) | 7/7 | 5/5 |
| One Spark fast (6 Dec) | 97.0% | 80.5% | 7/7 | 5/5 |
| One Spark exact (6 Dec) | 98.5% | 80.0% | 7/7 | 5/5 |

TP2 keeps the quality of the one-Spark build (differences are 1-2 items, within noise).

## 7 Dec, 07:50: last Hibana knobs (one user, 2 rounds of the base for noise)

depth 7 base 137 / 138 (code 172 / 182, prose 92 / 100); BF16 drafter 132 / 142; all 8 experts per token
(`HIBANA_MOE_KEEP=8`, no expert sharing) 133. All within the round-to-round noise: Hibana TP2 sits at ~135-147 for one
user whatever the drafter settings. Going past it needs kernel work (round time 24 ms: replicated 5-layer drafter
+ 2 all-reduces per layer) or another engine.

## Why two Sparks are slower than one for a single user

1. **Basalt can't span two machines.** Our fastest one-Spark engine (Basalt + GPTQ pack + DFlash2) has no tensor
   parallel, so TP2 has to use another engine. Hibana is the only one with a working Qwen4 TP2 path (after our 2 patches).
2. **Hibana is about 25% slower per Spark than Basalt** on the same model (its kernels and drafter path), so TP2 starts behind.
3. **A3B is tiny per token.** Only ~3B active parameters per token, so one Spark is not bandwidth-starved enough for
   splitting the weights to pay. The saving from halving the verify is small.
4. **TP2 adds fixed costs to every round:** the 5-layer DFlash2 drafter runs replicated on both Sparks, and every target
   layer does 2 all-reduces (about 80 network syncs per round, ~10-20 us each even with RDMA one-shot). Round = 24.4 ms
   at 3.47 accepted tokens = ~140 tok/s, against Basalt's 158.
5. Where TP2 does win: prompt reading (1.5x) and per-user speed with many users (56 tok/s each at 16 vs 33 on one Spark).
   For the most total tokens, two independent Sparks (data parallel, ~2x one Spark) beat TP2.

## 7 Dec: JMNI-Labs / Hyperflare (Flare) review

Read the model cards and patches of huggingface.co/JMNI-Labs: Qwen4-35B-A3B-FLARE, Qwen4-35B-A3B-NVFP4-Hybrid,
Qwen4-35B-A3B-WARMIND-DUO-FLARE, Qwen3.8-Flash-Next-CSF-QAD-FLARE (has the only TP2 build), and the two patches
(`dflash2-tp-embedding-contiguous.patch`, `host-system-reserve.patch`). Copies are in `tp2/jmni/`.

- **The headline numbers (760 tok/s Tetris, 29.4K tok/s prefill, 128K in 4.5 s, 639K KV in 7 GiB) are all RTX 5090
  (`gb202-tp1`), not Spark.** v2 card: 5090 C=1 371 tok/s sustained (sampled T=1), coding peak 702, Tetris greedy 905,
  128K prefill 29.3K tok/s (4.39 s), 680K KV tokens. GSM8K 1282/1319 = 97.19% (stock weights). These are their own
  harness (LIL llm-inference-bench); not reproduced by us yet.
- **Their Qwen4 on one Spark (`gb10-tp1`) is slower than ours:** C=1 75 tok/s sustained (T=1), coding peak 137.6
  median, C=16 406 total, 128K prefill 4,904 tok/s. Ours (Basalt release, greedy): 158 one user (code 197), 108K read
  in 25.6 s (~4,200 tok/s; their prefill is ~15% faster). Their sampled T=1 vs our greedy explains part of the gap, but
  even their best coding peak (138) is under our code median (197).
- **There is no Qwen4 TP2 build from them.** Their only two-Spark build is Qwen3.8 Flash Next (a different, bigger
  model): coding peak 145 tok/s, C1 mean 120, C16 352 total, 128K prefill 5,667 tok/s, GSM8K 97.65%. Our Hibana TP2 on
  Qwen4 already does 136-147 one user (code 181-199) and 580-731 at 16.
- **Patches:** `dflash2-tp-embedding-contiguous` makes the sharded drafter embedding slice contiguous in Flare's
  qwen38 DFlash2 recipe. It is the same class of bug we fixed in Hibana (TP2 DFlash2 drafting from a per-rank slice),
  but Flare-only code, so nothing to port. `host-system-reserve` lets Flare leave less than 1/20 of RAM to the OS on a
  Spark (`FLARE_HOST_SYSTEM_RESERVE=1536M`) for more KV; Flare-only, and our engines already size KV themselves.
- **WARMIND DUO** is the stock model plus an activation-steering sidecar to cut refusals; our BE weights are already
  uncensored, so no use to us. Its Spark speed is the same as FLARE gb10-tp1.
- **Ideas worth taking:** MXFP8 target lm_head (KL 0.0005 vs BF16), NVFP4 248K draft head (3.1x faster draft head,
  same acceptance), FP8 lossless PLE, PDL hyperconnections on decode. Prefill on a Spark at ~4.9-5.7K tok/s is where
  they lead us on one Spark.
- **Verdict:** on Sparks, JMNI does not beat our builds; their impressive numbers are 5090 numbers. A fair head-to-head
  would need Flare built from NVIDIA/hyperflare-inference main and run on our tpbench; queued after vLLM.

## 7 Dec: other two-Spark builds found on X / GitHub / HF (their own numbers, not re-run by us)

Searched X (posts via web search; twitter-cli not signed in), GitHub and Hugging Face for any 2x Spark build.

| Build | Engine | 1 user | Many users | Long prompt | Notes |
|---|---|---|---|---|---|
| **Ours, Hibana TP2 fast** (tpbench, greedy) | Hibana + 2 patches, DFlash2 | 136-147 (code 181-199, prose 101-109) | 16: 580-731 | 108K in 16.7 s | our uncensored BE NVFP4 |
| **Ours, Hibana TP2 throughput** | Hibana, MTP | 105 | 16: 674-824, 64: 1,272-1,328, 128: up to 1,799 | | |
| [cfkydev/Qwen4-35B-A3B-NVFP4-DGX-Spark](https://huggingface.co/cfkydev/Qwen4-35B-A3B-NVFP4-DGX-Spark) | SGLang (lmsysorg/sglang:qwen4) + SM121 kernels + DFlash2, TP=2 | JSON 249 / code 162 / math 122 / prose 97 | C=16 303 total | 128K 23.5 s (5,882 tok/s), 1M verified | best Qwen4 TP2 found; their 1x Spark: code 122, prose 65 |
| [JimmyHungTW/..._For_2_GB10](https://github.com/JimmyHungTW/Qwen4-35B-FP8-DGX-Spark_For_2_GB10) (fork of MiaAI-Lab) | TensorFold TP=2, MTP only | 102-108 | 4: 254, 8: 368, 16: 402 | | DFlash2 only works single-GPU there |
| [claidler/qwen4-35b-a3b-dgx-spark](https://github.com/claidler/qwen4-35b-a3b-dgx-spark) | vLLM TP=2 + RoCEnante all-reduce + DFlash2 | claims ~234 | | | being measured by us on our weights |
| JMNI-Labs | Flare | no Qwen4 TP2 (Qwen3.8 Flash Next TP2: 145 coding peak) | | | see section above |
| [blazux issue #52](https://github.com/blazux/qwen3.8-Flash-DGX/issues/52), [ai-muninn](https://ai-muninn.com/en/blog/qwen38-flash-next-tp2-two-dgx-sparks), [0xSero Inkling](https://github.com/0xSero/Inkling-Small-2-Sparks), [tonyd2wild DeepSeek](https://github.com/tonyd2wild/DeepSeek-V4.1-Flash-TP2-and-TP4-DGX-Sparks) | various | 40-90 | | | other models; typical TP2 gain on one user is 1.2-1.5x |

Read: nobody public reports a Qwen4 TP2 single-user number above ours except cfkydev's JSON (249, a very easy-to-draft
prompt) and claidler's claim. On code/prose/multi-user we are ahead of every published TP2 build. Ideas worth
taking from cfkydev: Marlin W4A16 decode MoE + CUTLASS W4A4 prefill MoE split at M=256, single-shot packed draft
AllGather, 40,960-token pruned draft vocab (lxe/q4x).

## 7 Dec, 15:00 AEDT: vLLM TP2 (claidler recipe) on our uncensored FP8 — the new two-Spark leader

claidler/qwen4-35b-a3b-dgx-spark, image vllm/vllm-openai:qwen4, profile `dflash2-4bit` (load-time NVFP4 weight-only trunk,
MXFP4 experts, FP8 lm_head, NVFP4 KV block 1344, DFlash2 k=7), RoCEnante all-reduce on both rails, our
`Ours-Heretic-FP8-patched` weights, spark-head head + spark-worker worker.

Getting it up: the worker read the 56 GB checkpoint from the NAS at ~80 MB/s and vLLM's 600 s engine-ready timeout
killed it twice (and start.sh drops the page cache, so prewarming did not help). Fix: export spark-head's local copy
read-only over NFS on the 200G link (`exportfs -o ro ... 192.0.2.14:/srv/qtp/models/fp8`, 1.5 GB/s) and mount it on
spark-worker at /mnt/qtp-fp8. Also set `VLLM_ENGINE_READY_TIMEOUT_S` (an env var, not a CLI flag). Ready in 350 s.
KV: 15.1M tokens, 1M context per request, 14x concurrency at 1M.

| tpbench (greedy, thinking off, 400 tok) | 1 user (code / prose / structured / chat) | 4 users total (per stream) | 8 users | 16 users | 27K: read / decode | 108K: read / decode |
|---|---|---|---|---|---|---|
| **vLLM TP2 dflash2-4bit** | **189 (226 / 119 / 224 / 143)** | **294-392 (107-128)** | **376-482 (60-82)** | 603-769 (57-66) | 4.2 s / 144-265 | 17.0 s / 146-270 |
| Hibana TP2 fast d7 | 136-147 (181-199 / 101-109) | 230-284 | 362-414 | 580-731 | 3.9 s / 100-188 | 16.7 s / 93-194 |
| Basalt one Spark | 158 (197 / 123 / - / 122) | 146-162 | 201-210 | 201-207 | 6.1 s / 123-219 | 25.6 s / 121-222 |

Quality (same qual scripts, greedy): GSM8K 196/200 (98.0%), MMLU-Pro 155/200 (77.5%, vs 79.5-80.5% for Hibana/Basalt;
2-3 items, may be the load-time 4-bit), tools 7/7, thinking 5/5 (vLLM returns the thought as `reasoning`, not
`reasoning_content`; qual2.py accepts both).

**Read:** vLLM TP2 is the first two-Spark build faster than our best one-Spark build for one user: 189 vs 158 (+20%),
code 226 vs 197, and 1.3x Hibana TP2. It also leads at 4 and 8 users. claidler's claimed 234 is on stock FP8 with their
own prompts; on our harness and weights it is 189 overall, 226 on code.

## 7 Dec, 15:30-16:25 AEDT: precision variants, our own weights in vLLM, and TP2 vs two separate Sparks

### vLLM TP2 variants (tpbench one user, greedy; qual = same scripts)

| vLLM TP2 build | 1 user (code / prose / chat) | 4 users | 16 users | GSM8K | MMLU-Pro |
|---|---|---|---|---|---|
| claidler dflash2-4bit on our FP8 (MXFP4 experts at load) | 168-189 (226-230 / 118-119 / 123-143) | 294-392 | 579-772 | 98.0% | 77.5% |
| claidler dflash2-fp8exp on our FP8 (FP8 experts) | 152 (196 / 114 / 110) | 233-278 | 435-601 | 99.0% | 79.5% |
| our NVFP4 checkpoint as-is (lossless profile, BF16 trunk) | 140 (181 / 102 / 110) | 258-301 | 500-739 | 98.0% | 81.5% |
| **our NVFP4 experts + NVFP4 weight-only trunk at load + FP8 lm_head** | **168-180 (221-226 / 128-130 / 137-144)** | **313-345** | **568-827** | **98.5%** | **81.5%** |

The winner keeps our own calibrated mixed-precision experts (the standing rule) and only quantizes the dense trunk at
load. It matches the 4-bit build's speed and has the best quality of any build (thinking 5/5, tools 7/7). Recipe:
claidler `--lossless` + `MOE_BACKEND_OVERRIDE=auto` + `QUANT_CONFIG_OVERRIDE=qc-trunk4.json` (patch 0003 adds the
override). 64-seat version: 8 users 400-440, 32 users 901-1,155, 64 users 938-1,136; 27K read 4.0 s, 108K read 16.6 s
(decode 123-255). KV 14.5M tokens, 1M context per request.

### TP2 vs two separate Sparks, same build, same harness

"Two separate Sparks" = each Spark serves its own copy behind a round-robin balancer, so N users = N/2 per Spark;
measured on one Spark (spark-head, single mode, 5.8M KV, 262K context per request by default) and doubled, since the two
boxes share nothing.

| Users | TP2: total (each user) | Two separate: total (each user) | Better |
|---|---|---|---|
| 1 | 168-180 | 126 (or 158 with Basalt) | **TP2** (+7-40%) |
| 4 | 313-345 (103-128) | 217-335 (75-108) | **TP2** |
| 8 | 400-440 (61-73) | 399-491 (62-82) | tie |
| 16 | 568-827 (57-68) | 493-583 (35-48) | **TP2** (+40% per user) |
| 32 | 901-1,155 (38-47) | 764-1,013 (34-40) | **TP2** (slightly) |
| 64 | 938-1,136 (17-23) | 1,170-1,439 (24-31) | **two separate** (+25%) |
| 108K prompt read | 16.6 s | 19.6-22 s | TP2 |
| Context | 14.5M KV tokens in one pool, 1M per request | 2 x 5.8M, 262K per request by default | TP2 |

Answer: up to ~32 users TP2 is as good or better (faster single replies, faster long prompts, one big memory pool for
long contexts). From ~48-64 users up, two separate copies give more total tokens and keep serving if one box fails.
Hibana throughput on TP2 scales further (64 users 1,272-1,328, 128 users up to 1,799) than vLLM TP2 at 64 seats.

### Infra notes
- spark-head's old `~/qwen4-nvfp4/out/Ours-Heretic-NVFP4-s6t149` was moved off by the storage cleanup; a local copy now lives
  at spark-head `/srv/qtp/models/ours-nvfp4` (44 GB) and `/srv/qtp/models/ours` points to it (Hibana TP2 uses that path).
- Temporary NFS exports/mounts used for the worker were removed afterwards; spark-worker's links point back at the NAS.
- spark-head reached 88 C at the end of the one-Spark sweep (limit), then cooled to 65 C after stopping.

## 7 Dec, 17:20-18:20 AEDT: pushing vLLM TP2 further (12-config sweep, tpbench --one --users 4,16 --reps 1)

Base = our NVFP4 experts, Humming MoE (W4A16), trunk NVFP4 weight-only at load, FP8 lm_head, DFlash2 k=7 with NVFP4
draft head, NVFP4 KV, RoCEnante all-reduce, 16 seats. (Correction: claidler's env name is `MOE_BACKEND`, not
`MOE_BACKEND_OVERRIDE`; the earlier "winner" runs therefore used Humming, the lossless profile's default.)

| Config | 1 user all (code / prose / chat) | 4 users | 16 users |
|---|---|---|---|
| base | 169 (229 / 135 / 133) | 305 | 537 |
| MOE_BACKEND=marlin | 169 (226 / 122 / 140) | 296 | 568 |
| MOE_BACKEND=auto | 164 (212 / 121 / 124) | 273 | 516 |
| MOE_BACKEND=flashinfer_b12x | broken (code 54, chat 56; degenerate output) | 168 | 426 |
| NUM_SPEC=5 | 173 (208 / 128 / 132) | 310 | 617 |
| NUM_SPEC=9 | 173 (211 / 126 / 126) | 260 | 513 |
| KV fp8 (block 2304) | 179 (231 / 134 / 131) | 309 | 546 |
| draft head off (BF16) | 167 (230 / 131 / 131) | 296 | 550 |
| SKINNY_GEMM=0 | 171 (228 / 134 / 122) | 300 | 544 |
| ROCE_ALLREDUCE=0 (NCCL) | **157 (204 / 113 / 123)** | 304 | 510 |
| MAX_BATCHED=16384 | 165 (217 / 135 / 137) | 317 | 560 |

Read: every knob lands within run-to-run noise (165-180) except RoCEnante all-reduce (+7-10%, already on) and b12x
(broken on our checkpoint). Spec metrics: mean acceptance 3.1-3.5 tokens per round, ~19.5 ms per round at one user
(one Spark: ~26 ms). The remaining levers are a better-matched drafter (one is being trained on BE's own
outputs; candidates will be tested here) or kernel work. Sweep 4 (NVFP4 lm_head, depth 6, combined) is queued.
Script: `tp2/vsweep.sh`.

## 7 Dec, 20:45-21:15 AEDT: sweep 4, Blackfrost's drafter, fresh-clone test

| Config | 1 user all (code / prose / chat) | 4 users | 16 users |
|---|---|---|---|
| lm_head NVFP4 weight-only | vLLM fails at engine init | | |
| NUM_SPEC=6 | 177 (222 / 132 / 147) | 313 | 577 |
| combo: NUM_SPEC=5, KV fp8, MAX_BATCHED=16384 | 178 (211 / 132 / 136) | 310 | 613 |
| Blackfrost matched DFlash2 (`_drafter-matched/blackfrost-cyberfrost-dflash2`) | 170 (230 / 130 / 126) | 308 | 567 |
| base repeat | 184 (226 / 125 / 126) | 286 | 581 |

All within noise of the base (168-184 across four base runs). Blackfrost's drafter (matched to their own finetune) is no
better than RadixArk's on our weights. Fresh-clone test of the release repo on spark-head + spark-worker: `setup.sh` (weights
already present, reused) then `./serve.sh fast`: ready in 209 s, 174 tok/s one user (code 221, prose 135, chat 133),
280 at 4 users; `./serve.sh stop` stopped both.

## 8 Dec: interim BE-matched DFlash2 drafter on TP2 (run5 interim, trained on BE's own outputs)

Two rounds each, alternating, same recipe otherwise:

| | 1 user all (code / prose / chat) | 4 users | 16 users |
|---|---|---|---|
| BE-matched interim, round a | 169 (241 / 135 / 138) | 322 | 579 |
| BE-matched interim, round b | 178 (241 / 131 / 136) | 310 | 569 |
| RadixArk stock, round a | 173 (233 / 130 / 137) | 302 | 565 |
| RadixArk stock, round b | 170 (218 / 139 / 130) | 296 | 555 |

Small, consistent gain on code (241 both rounds vs 218-233) and 2-7% at 4-16 users; prose and chat unchanged. Matches
its offline acceptance (+0.6% overall, +1.8% on code). The final checkpoint will be tested when it lands.

## 8 Dec: final BE-matched DFlash2 drafter on TP2 (run5, EMA step ~1340, sha256 3d235e14…)

Alternating rounds, same recipe otherwise:

| | 1 user all (code / prose / chat) | 4 users | 16 users |
|---|---|---|---|
| BE-matched final a / b / c | 167 / 170 / 173 (227-242 / 127-141 / 128-147) | 314 / 342 / 304 (mean 320) | 573 / 582 / 586 (mean 580) |
| RadixArk stock c / d | 167 / 172 (229-240 / 134 / 132-138) | 293 / 288 (mean 290) | 562 / 542 (mean 552) |

One user: no change. Several users: +10% at 4 and +5% at 16, consistent across rounds (fewer rejected drafts matter
more when the GPU is shared). Greedy output is unchanged by the drafter (speculative decoding verifies every token).

## 8 Dec: 16/64/128 users, compared with jakeharrisdev's post (Hibana over RDMA, two Sparks: 128 tok/s one user, ~395 at 16, ~1,180 at 128; their harness)

| Two Sparks, our weights, tpbench | 1 user | 16 users | 64 users | 128 users |
|---|---|---|---|---|
| vLLM public recipe, matched drafter, 128 seats (GPU_UTIL 0.60, MAX_BATCHED 4096) | 166 (code 234) | 632-795 | 970-1,170 | 1,221-1,530 |
| Hibana TP2 throughput (MTP, 128 seats) | 109 | 656-797 | 1,232-1,329 | 1,487-1,829 |
| jakeharrisdev (their post) | 128 | ~395 | | ~1,180 |

At GPU_UTIL 0.65 with 128 seats the head's MemAvail fell to 6 GB under 128-user load and claidler's memguard killed vLLM
(also once at boot with 0.55 + 8K batch). 0.60 + 4K prefill batch ran clean; added as `./serve.sh max`.
Note: spark-worker runs a GPU clock-cap service (2,000 MHz) that spark-head does not; all two-Spark numbers include it.
