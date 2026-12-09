# Qwen4-35B-A3B-BE on two DGX Sparks (TP2)

> **Taking over this project?** See [HANDOFF.md](HANDOFF.md) ("Handoff for Aaron's agent").


Serve our uncensored Qwen4-35B-A3B ("Blackwell Edition", BE) **split across two NVIDIA DGX Sparks** (tensor parallel,
TP2) over their ConnectX-7 link. It is faster than one Spark for a single user, and much faster per user when many
people share it.

The engine is vLLM, launched with [claidler's two-Spark recipe](https://github.com/claidler/qwen4-35b-a3b-dgx-spark)
plus one small patch. The weights are our own NVFP4 checkpoint,
[BlackwellBoy/Qwen4-35B-A3B-BE-NVFP4](https://huggingface.co/BlackwellBoy/Qwen4-35B-A3B-BE-NVFP4), with its
mixed-precision experts (calibrated on our model's own answers) loaded as they are. Our DFlash2 drafter,
[BlackwellBoy/Qwen4-35B-A3B-BE-DFlash2](https://huggingface.co/BlackwellBoy/Qwen4-35B-A3B-BE-DFlash2), trained on
this model's own answers, guesses 7 tokens a round.

One Spark only? Use [qwen4-be-spark](https://github.com/Blackwellboy/qwen4-be-spark) (one user) or
[qwen4-be-spark-multi](https://github.com/Blackwellboy/qwen4-be-spark-multi) (several users).

## Speed (tok/s)

Two DGX Sparks (dexter + nothuman, one 200 Gb/s ConnectX-7 link, both rails). Every request has a fresh unique prompt.
Greedy, thinking off, 400-token answers, measured 7 Dec 2026 with `bench/tpbench.py`. Ranges are across runs.

| | 1 user (code / prose / chat) | 4 users | 8 users | 16 users | 32 users | 64 users | 108K-token prompt: read |
|---|---|---|---|---|---|---|---|
| **This recipe, two Sparks** | **168-184 (221-229 / 125-135 / 126-144)** | **280-345** | **400-440** | **537-827** | **901-1,155** | 938-1,136 | **16.6 s** |
| Same engine, one Spark | 126 (160 / 91 / 91) | 200-246 | 246-291 | 382-507 | 585-719 | | 19.6-22 s |
| Our Basalt build, one Spark, same bench | 158 (197 / 123 / 122) | 146-162 | 201-210 | 201-207 | | | 25.6 s |

**Our matched drafter (default since 8 Dec)** against RadixArk's stock drafter, alternating rounds in one session:
1 user 167-173 vs 167-172 (the same), 4 users 304-342 vs 288-293 (+10%), 16 users 573-586 vs 542-562 (+5%). The other
columns above were measured with the stock drafter. Answers are identical either way: every drafted token is checked.
Use the stock drafter with `DRAFT=RadixArk/Qwen4-35B-A3B-Dflash2 ./setup.sh`.

**128 users** (`./serve.sh max`, 8 Dec, matched drafter): 1,221-1,530 tok/s total (13-15 each). It needs the smaller
GPU share and prefill batch that `max` sets; with the `throughput` settings, claidler's memory guard stopped vLLM under
128-user load. Same session, 16 users: 632-795, 64 users: 970-1,170, one user: 166 (code 234).

Total tok/s for all users at once. Per user at 16 users: 57-68 tok/s on two Sparks, 33-40 on one.

Decode speed while answering a 108K-token prompt: 123-255 tok/s. Memory for context: 14.5 million KV tokens across
both Sparks, up to 1M tokens per request.

## Quality

Same scripts as our other builds (`quality/qual.py`), greedy:

| | GSM8K (200, thinking on) | MMLU-Pro (200) | Tool calls | Thinking split |
|---|---|---|---|---|
| **This recipe** | **98.5%** | **81.5%** | 7/7 | 5/5 |
| claidler's default (4-bit experts made at load from FP8) | 98.0% | 77.5% | 7/7 | 5/5 |
| Our Basalt build, one Spark | 97.5% | 80.5% | 7/7 | 5/5 |

Using our own NVFP4 experts instead of claidler's load-time 4-bit experts keeps the same speed and gives back the
4 points of MMLU-Pro.

## Two Sparks together (TP2), or two separate Sparks?

Two separate Sparks means each Spark runs its own copy and a load balancer splits the users. We measured one Spark with
N/2 users and doubled it (the two boxes share nothing).

| Users | TP2: total (each user) | Two separate: total (each user) | Better |
|---|---|---|---|
| 1 | 168-184 | 126 (158 with Basalt) | TP2 |
| 4 | 313-345 (103-128) | 217-335 (75-108) | TP2 |
| 8 | 400-440 (61-73) | 399-491 (62-82) | about equal |
| 16 | 568-827 (57-68) | 493-583 (35-48) | TP2 |
| 32 | 901-1,155 (38-47) | 764-1,013 (34-40) | TP2, slightly |
| 64 | 938-1,136 (17-23) | 1,170-1,439 (24-31) | two separate |

Up to about 32 users, TP2 is as good or better. It also reads long prompts faster and gives one big memory pool for long
contexts. From about 64 users, two separate copies produce more in total and keep serving if one Spark fails.

## Setup

Two DGX Sparks connected by ConnectX-7 (both rails), passwordless ssh from the head to the worker, Docker on both, and
~50 GB free on a **local** disk on each. Weights on a slow network disk made vLLM's load time out in our test.

```sh
git clone https://github.com/Blackwellboy/qwen4-be-spark-tp2 && cd qwen4-be-spark-tp2
WORKER=192.168.110.14 ./setup.sh   # claidler at the tested commit + patch, vLLM image, weights + our drafter on both Sparks
./serve.sh                         # fast: up to 16 users.  ./serve.sh throughput: 64.  ./serve.sh max: 128.  ./serve.sh stop
```

OpenAI-compatible API at `http://127.0.0.1:8000/v1`, model name `qwen-4`. The first start takes about 4 minutes.
Tested from a fresh clone on 7 Dec: `setup.sh` then `./serve.sh fast` gave 174 tok/s for one user and 280 at 4 users.
Thinking is on by default. Turn it off per request with `"chat_template_kwargs": {"enable_thinking": false}`. vLLM
returns the thinking in the `reasoning` field.

What `serve.sh` sets: claidler's `--lossless` profile (it keeps the checkpoint's own weights), `MOE_BACKEND=humming`
(W4A16 kernels for our NVFP4 experts), `qc-trunk4.json` (turns the dense trunk into NVFP4 weight-only and the output
head into FP8 at load), DFlash2 with 7 draft tokens, NVFP4 KV cache, and claidler's RoCE all-reduce on both rails.

The patch (`patches/0001`) adds three things to claidler's `start.sh`: `QUANT_CONFIG_OVERRIDE` (so our experts load as
they are), `VLLM_ENGINE_READY_TIMEOUT_S=3600` (slow first loads no longer kill the worker), and `NUM_SPEC` (drafter depth).

Heat: one Spark reached 88 °C at the end of an hour of back-to-back benchmarks. Give them airflow.

## What we tried that did not help

15 variations of this recipe, one-user speed (`results/2026-12-07/vsweep*.log`). Everything landed at 164-179 tok/s,
which is within run-to-run noise:

- MoE kernels Marlin and auto: no change. FlashInfer b12x breaks the output on this checkpoint.
- Blackfrost's matched DFlash2 drafter instead of RadixArk's: 170 (same). Settings combined (depth 5, FP8 KV, 16K batch): 178 (same).
  Drafter depth 6: 177 (same). NVFP4 output head: vLLM fails to start with it.
- Drafter depth 5 or 9 instead of 7, FP8 instead of NVFP4 KV cache, BF16 draft head, skinny GEMM off, prefill batch 16K.
- The one setting that matters is the RoCE all-reduce. With plain NCCL, speed drops 7-10% (157).

The drafter guesses 3.1-3.5 tokens a round (about 19.5 ms a round on two Sparks, 26 ms on one). The next gains need a
better-matched drafter or new kernels, not settings.

## Alternative: Hibana TP2 (best for 64-128 users)

`hibana/` holds our two patches that add Qwen4 to [Hibana](https://github.com/sharar-project/hibana)'s two-Spark mode
(Hibana `8969714`). Patch 0002 fixes DFlash2 on two Sparks: upstream drafted from each Spark's half of the vocabulary,
which garbled the output. It is slower for one user (136-147 tok/s; quality GSM8K 97.0%, MMLU-Pro 79.5%). Its
throughput mode serves 128 users: 1,232-1,329 tok/s at 64 users and 1,487-1,829 at 128 (re-measured 8 Dec). Setup notes are in
`results/2026-12-07/NOTES.md`.

## Other two-Spark builds we checked (their own published numbers)

cfkydev (SGLang TP2): code 162, prose 97, 303 total at 16 users. JimmyHungTW (TensorFold TP2): 102-108 for one user,
402 at 16. JMNI-Labs: no Qwen4 two-Spark build (their 760 tok/s figure is from an RTX 5090). claidler's default
claims ~234 on stock FP8; on our bench and weights it measured 168-189. Details: `results/2026-12-07/NOTES.md`.

## Tested versions

claidler/qwen4-35b-a3b-dgx-spark `6459eeb` (Apache-2.0) with `patches/0001`, image `vllm/vllm-openai:qwen4`. Weights
`BlackwellBoy/Qwen4-35B-A3B-BE-NVFP4`, drafter `BlackwellBoy/Qwen4-35B-A3B-BE-DFlash2` (stock: `RadixArk/Qwen4-35B-A3B-Dflash2` `cb9d9b21`). Two DGX Sparks on one
200 Gb/s ConnectX-7 link. All raw runs: `results/2026-12-07/runs.jsonl`.

## Credits

[claidler](https://github.com/claidler/qwen4-35b-a3b-dgx-spark) for the two-Spark vLLM recipe and RoCE all-reduce ·
[vLLM](https://github.com/vllm-project/vllm) · [Hibana](https://github.com/sharar-project/hibana) by the
sharar-project authors · [RadixArk](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) for DFlash2 ·
[Qwen](https://huggingface.co/Qwen) for the model · [p-e-w](https://github.com/p-e-w/heretic) for Heretic.
