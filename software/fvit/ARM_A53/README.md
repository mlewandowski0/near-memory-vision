# fViT tinySTT v4 layout A on the Arm Cortex-A53

The measured A53 baseline of the tinySTT v4 layout A encoder (100 tokens, D 72, 6 heads, 6 or 3 passes): int8 GEMMs
on a hand-scheduled 4 × 4 SMULL / SMLAL2 / SADALP kernel, every requantisation fused into a GEMM epilogue, one OpenMP
region per output. Every stage is bit-exact with the reference ([`../reference/`](../reference/README.md), the
arithmetic of N. Fry's `cpu_baseline.cpp`). It replaces `cpu_baseline.cpp` itself as the A53 comparison (14.03 /
7.14 ms, a weak baseline; audit finding 3).

**Result** (board, final session of 25 October 2026, PL empty, `a53-fvit` `0b703732ec7b…` cross-built from this
folder's source, fork commit `5874f933`; [`final_board_v1_20261025`](../../../research/paper/cereals_v1_2026_10/results/final_board_v1_20261025/README.md)): 4 threads `OMP_WAIT_POLICY=ACTIVE` **2.9726 ms** (6 passes) and
**1.5144 ms** (3 passes) per output, median in a continuous stream (sustained 2.9848 / 1.5239 ms); 12.176 / 6.238 mJ
total, 2.712 / 1.399 mJ above B0. 1 thread ACTIVE: 11.5802 / 5.9172 ms, 39.134 / 19.983 mJ total, **2.537 / 1.286 mJ
above B0** (the lowest above B0).

Earlier (25 October, pre-move binary `01195a23…`,
[`final_board_20261025`](../../../research/paper/cereals_v1_2026_10/results/final_board_20261025/README.md)): 2.942 /
1.497 ms (sustained 3.201 / 1.634 ms); 12.96 / 6.62 mJ total, 2.825 / 1.449 mJ above B0. The final medians are 1.0 /
1.2 % higher with the binary built from this tree (cause not investigated; the machine code differs slightly, below).

| File | What it is |
|---|---|
| `fvit_tinystt.hpp` | The encoder (`fvit_stt::Encoder`): the vector helpers with the exactness argument of each requantisation, the GEMM micro-kernel and why its 16-bit pair sums are exact, the encoder. Read first |
| `app.cpp` | The harness app `fvit-stt`: archive (hash checked), stage-by-stage verification at 1, 3 and 6 passes and on 24 synthetic sets, the timed unit |
| `Makefile` | `make`: `build/software_a53/{x86_64,aarch64-static}/a53-fvit`; `make check`: 6 and 3 passes at 1 and 4 threads on x86 (portable path), 6 passes under qemu-aarch64 (NEON path). Rules: [`../../common/a53_harness/a53.mk`](../../common/a53_harness/a53.mk) |

**Timed unit**, from the A53's preferred layout: the padded int8 token-picture rows of one crop in RAM (100 rows of
112 bytes, made by `Encoder::prepare` before the windows) → the 100 × 16 int8 latent in RAM
(`Encoder::encode_padded`). The tokeniser and the layout preparation are untimed, as on every platform. Checks: every
bundle value before timing, at the thread count of the run; the timed outputs are not re-checked.

**Polish of 25 October** (identity proof: `build/software_fvit_identity/`, README there). The reference moved to
`../reference/tinystt_reference.hpp` (code unchanged). `Encoder::encode` (the interval used before the protocol
decision, with the picture copy inside) and its `padded` flag are removed, so the timed path has one entry. A load-time
bound makes the int16 `add_requant` provably wrap-free. Comments state the overflow and rounding arguments. Outputs:
the latents and every traced stage of the 16 crops at 1 / 3 / 6 passes and of 24 synthetic sets are identical before
and after, on x86 and on aarch64 (qemu), at 1 and 4 threads. Machine code of the board binary: `Encoder::body<false>`
4,312 → 4,292 A53 instructions, its 11 GEMM instantiations 11,288 → 11,224; hence the re-measurement. The earlier
move into this folder (`67040218`): `build/software_a53_identity/`.
