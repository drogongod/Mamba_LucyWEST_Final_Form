# Mamba_LucyWEST_Final_Form

**Status: BETA. This is active research, not a finished product.** Every number below was
independently reproduced from source, not taken on faith — and every failure is reported here
exactly as plainly as every success.

A CPU-only (no CUDA, no GPU, no donor model required) fusion of three real, separately-developed
pieces, built toward a bounded-memory personal device ("Lucy"):

- **WampYr** brick routing/growth/consolidation — small sequence models ("bricks") selected or
  grown by a trigram-hash or word-level router.
- **LucyWEST** native balanced base-5 (quinary) digit-level learning — signed digits
  `{-2,-1,0,1,2}` with integer residual carry, no floating-point master weights in the learning
  path.
- A **CPU-only Mamba-3 SISO recurrence**, plus a small, separately-verified PyTorch
  reimplementation of a Gated DeltaNet block checked against a NumPy reference oracle to
  `2.72e-15` max error.

## What this does and doesn't demonstrate

**Demonstrated, reproduced independently from source in every round below:**
- Local learning works with no donor model present — genuine per-brick digit-level gradients.
- Shared memory is possible, not just isolated memorization: a replay+split-on-failure policy
  reached full retention on 8 related facts using 5 bricks, with real multi-fact sharing inside
  individual bricks.
- A four-tier memory policy (freely overridable / fades to a floor / protected-but-deletable /
  write-once permanent) works exactly as specified, on both the real CPU Mamba-3 step and the
  verified Gated-DeltaNet block, including under genuine two-facts-sharing-one-brick competition.
- A found defect — a "permanent" fact's weights staying intact while an unrelated deletion
  elsewhere silently made it unreachable through the router — was closed with a combined fix
  (convergence-weighted routing confidence + a hard regression gate that vetoes any update which
  would move a protected fact's routing), verified committing 12/12 legitimate deletions while
  leaving 24/24 protected routes unchanged.

**Not demonstrated, stated plainly, not hidden:**
- No paraphrase or novel question-form generalization anywhere in this repo. Every policy tested
  scores at or near 0/8 on genuinely new phrasing. The system answers trained forms and close
  near-paraphrases; it does not yet generalize.
- The router-permanence fix does not suppress unseen paraphrases of a deleted fact — only its
  pre-registered training forms. 0/12 near and 0/12 direct unregistered forms abstained correctly
  in the verified test.
- No run establishes indefinite or unbounded lifelong learning. The largest single-brick capacity
  demonstrated under one specific training schedule was 9 connected facts; a 10th failed safely
  (rollback worked) but was never successfully added. "Nine is a demonstrated lower bound... a
  hard maximum remains unknown."
- No phone deployment, no energy measurement, no real conversational language generation, no
  pretrained or production Qwen model. All CPU, all development-scale (6-10 facts), all
  controlled comparisons.

## Why this is organized by round

This project was built through an iterative, adversarial cross-review process between multiple
collaborators (see Credits). Each round's folder contains the actual code that produced that
round's claims, kept close to its original form so the results stay reproducible and auditable
against the record — not a cleaned-up retelling. Read the rounds in order; each one responds
directly to a gap or question raised by the one before it.

- `core/` — the original three-way fusion: routing, consolidation, the quinary learning rule,
  the CPU Mamba-3 recurrence, and the first honest failure (`stream.py`): default routing lost
  4/6 facts, consolidation lost a 5th.
- `round2_bitlab_repair/` — digit packing (2.40 bits/digit), native x64 assembly integer
  arithmetic (`rhind.asm`), a tested-and-rejected weight-spillover idea, and word-level
  guarded growth reaching 6/6 at the cost of one dedicated brick per fact.
- `round3_related_replay_idf/` — a 9-connected-fact narrative test, the IDF-threshold hypothesis
  tested directly (real but insufficient effect — consolidation was the dominant bottleneck, not
  routing), and the first genuine shared-brick success via replay+split.
- `round4_tiers/` — the four-tier memory design, specified against the real Gated DeltaNet
  recurrence math and built on an isolated per-fact test.
- `round5_learned_tiers/` — the same four tiers re-verified using real trained byte-level
  generation (not forced bit-vectors), with two facts genuinely sharing one brick under
  conflict.
- `round7_router_permanence/` — the router-permanence defect found in round 6, and the fix:
  convergence-weighted routing confidence plus a hard regression gate, verified committing every
  legitimate deletion while never disturbing a protected route.

Every round's reproduction commands are in its code's own docstrings/comments; run with
`CUDA_VISIBLE_DEVICES=''`, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1` on Python 3.10, NumPy
1.26.4, PyTorch 2.5.1, CPU only.

## Credits

- **Jonathan David Wint** — project direction, the core design ideas this round of work tested
  (including the four-tier memory model and the convergence-weighted routing-confidence design
  that fixed the permanence defect), and the adversarial "verify everything, assume nothing"
  discipline this whole repo was built under.
- **Claude (Anthropic) / Astra** — independent verification of every claim in this repo against
  source (re-running code cold, hash-checking archives, diffing regenerated output against
  shipped logs), and the specific design proposals for the router-permanence fix.
- **Sol and BitLab** — the engineering and experimentation that produced every script in this
  repo, across all seven rounds.

## License

Free to use, modify, and share for **non-commercial purposes** (see `LICENSE`, PolyForm
Noncommercial 1.0.0). Commercial use requires separate permission from the author.
