# Handoff for Aaron's agent

Written 9 Dec 2026, 10:47pm AEDT, when Aaron's Claude usage ran out. The master handoff (private) lives in
Blackwellboy/qwen4-dense-weight-quant, branch `findings`, HANDOFF.md. Read it first if you have access.

## What this repo is
Public two-Spark TP2 recipe: vLLM via claidler's two-Spark launch + one patch, BE-NVFP4 weights, BE-DFlash2 drafter (7 tokens a round). 168-180 tok/s one user; 128-user mode via `serve.sh max`.

## Current state
- main `587b247` (8 Dec) is current.
- The uncensoring edit may switch from our Heretic s6t149 edit to Spellbreaker's (benthecarman, MIT): it passed the MMLU gate, but **nothing is published until a DeepSWE coding check of it holds up** (running overnight 9-10 Dec). If it lands, this repo's packs, credits and numbers get updated.

## Open PRs
None.

## What's running
Nothing from this repo.

## Next steps
1. If the Spellbreaker switch lands: swap weights after Aaron publishes them, re-run bench at 1/16/64/128 users.
2. Leads: Hibana RDMA path and a KL-aligned MTP head (see master findings).

## Rules
- Nothing new goes public (repo changes, Hugging Face uploads, posts) without the owner's explicit yes.
- Quote measured numbers only, and say how they were measured. No refusal figures on public cards.
- No weights, secrets, private hostnames, IPs or home paths in this repo.
- Measure every change the same way: KL / top-1 against our own BF16, and one-user tok/s on held-out prompts (2+ rounds).
- Hardware: stop any job if a Spark goes over 88 °C; keep the 2,000 MHz clock cap until cooling is fixed.
