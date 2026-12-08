# fViT reference: tinySTT v4 layout A

The model, its data and the reference arithmetic that every fViT implementation (Cereals, A53, Jetson) reproduces
bit for bit. The model is a small vision-transformer encoder (tinySTT v4, layout A) from N. Fry's tinySTT project. It
was co-designed with the Cereals array: 100 tokens fill the 10 × 10 patches one to one, D = 72 is two slots of
36 PEs, and every lane layer's output shift is 6, the MAC's fixed SCALE_CLIP shift (see [`../README.md`](../README.md)).

| File | What it is |
|---|---|
| `fetch_archive.sh` | The data step: puts the model archive at `build/fvit/tinystt_v4_layoutA.bin` and checks its SHA-256 (below) |
| `tinystt_reference.hpp` | The archive reader and the reference arithmetic (`fvit_stt::Reference`). Read first |
| `check.cpp`, `Makefile` | `make check`: the reference reproduces every `tv.*` stage of the 16 crops at 1, 3 and 6 passes |

## The archive (data contract)

`tinystt_v4_layoutA.bin`, 22,039,604 B, SHA-256 `60d26b1b2aa24a8494882f83841723b398ba4116f9bdd59198e949ab772b5930`.
It is not copied into this repository. It is tracked in cereals-benchmarks (N. Fry) at
`cereals/workloads/fvit/build/tinystt_v4_layoutA.bin`; commit `1318bf3` is the one the reported runs used. It was
written by cereals-benchmarks' `fabric/gen_model.py` from the tinySTT v4 export (`model/`: weights, `model.json`,
test vectors, `reference.py`), which lives in the tinySTT project folders (`~/tinystt/5_hardware/tinystt_v4_layoutA/`
on the designer's laptop, `bigboy:~/tinystt_agents/shared/kria/`), not on this workstation.

`fetch_archive.sh` takes the file from `$FVIT_ARCHIVE_SRC` if set, else with `git show 1318bf3:…` from the
cereals-benchmarks clone `$LLB` (default `../cereals-benchmarks` next to this repository), and refuses any other
hash. The A53 bundles (`build/baselines-v1/bundles/fvit-stt-p{6,3}`, made by `software/common/a53_harness/cereals_v1.py`)
use the same file.

Format: `TSTT`, a uint32 count, then per tensor a 48-byte name, dtype (1 int8 / uint8, 4 int32), rank, 4 dims, offset
and size; then the data. Contents (292 tensors):

| Tensors | What they are |
|---|---|
| `embed.{w,bw}` (72 × 108); `A.*`, `B.*`: `qkv` 216 × 72, `proj` 72 × 72, `ff1` 144 × 72, `ff2` 72 × 144; `latent.{w,bw}` (16 × 72) | int8 weights and int8 biases (added as 64 b) of the lane layers; block A is pass 1's, block B is shared by passes 2–6 |
| `passK.norm{1,2}.{g,b,shift}` | each pass's two folded norms: int8 gain, int32 offset, shift |
| `e.*`, `passK.e_*` | power-of-two exponents of every tensor (a value is int8 × 2^e); the requantisation shifts follow from them |
| `extra` (100 × 72), `boxes` (100 × 3), `patch_of_token` (100) | the per-token constant (position and size); each token's box in the crop (y0, x0, size); the patch each token occupies on the array |
| `tv.input_u8` (16 × 120 × 120 × 3) | the 16 test crops, uint8 RGB |
| `tv.pictures` (16 × 100 × 108); `tv.mosaic`, `tv.frames_u8` (16 × 3 × 60 × 60) | the token pictures; the Cereals token mosaic (each token's 108 values over its patch's 36 PEs in 3 frames) |
| `tv.x0`; `tv.passK.{stream_in, norm1, q, k, v, scores, attn, apply, attn_out, stream_mid, norm2, hidden, mlp_out, stream_out}` (K = 1..6); `tv.latent_p{1,3,6}` | every intermediate of the 6-pass run; the latents at 1, 3 and 6 passes |

## Stages (what the reference computes)

All tensors are int8 with power-of-two scales. Two primitives: `clip8(v)` = min(max(v, −128), 127), and
`shift_round(v, s)` = (v + 2^(s−1)) >> s (round half up) for s > 0, v << −s otherwise. In this archive every
requantisation shift is ≥ 0.

1. **Tokeniser** (`pictures`; untimed on every platform): token t takes its box (y0, x0, size s) in the 120 × 120
   crop and resamples it to 6 × 6 per colour: for s > 6 the mean of each f × f cell (f = s / 6) of (pixel − 128),
   rounded half away from zero; else the nearest sample minus 128. 100 pictures of 108 int8 values (colour, row,
   column).
2. **Lane layer** (embed, qkv, proj, ff1, ff2, latent): y = clip8(shift_round(64 bw + Σ_k x_k w_k, 6)).
3. **Embedding**: x0 = add_requant(embed(pictures) at e_embed, extra at e_extra → e_stream) → `x0`, where
   add_requant(A, B) = clip8(shift_round((A << (ea − m)) + (B << (eb − m)), e_out − m)), m = min(ea, eb).
4. **Each pass K = 1..P** (pass 1 block A, passes 2..P block B; each pass its own norms):
   - inject (K ≥ 2): x = clip8(x + x0) → `stream_in`;
   - norm1: n_c = clip8(shift_round(x_c g_c + b_c, shift)) → `norm1`;
   - qkv (72 → 216), then q, k, v = clip8(shift_round(·, e_{q,k,v} − e_qkv)) → `q`, `k`, `v`;
   - per head h (channels 12 h … 12 h + 11), ReLU in place of softmax:
     s_ij = clip8(shift_round(Σ_d q_id k_jd, e_s − e_q − e_k)) → `scores`;
     p_ij = clip8(shift_round(max(s_ij, 0), e_p − (e_s − 6))) → `attn`;
     o_id = clip8(shift_round(Σ_j p_ij v_jd, e_ao − e_p − e_v)) → `apply`;
   - proj (72 → 72) → `attn_out`; x = add_requant(x, attn_out → e_stream) → `stream_mid`;
   - norm2 → `norm2`; ff1 (72 → 144), hidden = clip8(shift_round(max(y, 0), e_hid − e_ff1)) → `hidden`;
   - ff2 (144 → 72) → `mlp_out`; x = add_requant(x, mlp_out → e_stream) → `stream_out`.
5. **Latent**: the lane layer 72 → 16 per token → `latent_pP`.

Work per output: 34.4 M MACs at 6 passes, 17.7 M at 3.

## Provenance of the arithmetic

`Reference` in `tinystt_reference.hpp` is the arithmetic of cereals-benchmarks
`cereals/workloads/fvit/cpu_baseline.cpp` (N. Fry; commit `1318bf3`, SHA-256 `30445e821329d1b4…`), which describes
itself as "the same arithmetic as model/reference.py" of the tinySTT export. It is ported unchanged: plain loops, int32
everywhere. Until 25 October it lived inside the A53 header (`../ARM_A53/fvit_tinystt.hpp`); it was moved here without
code changes (compared with the comments stripped). `cpu_baseline.cpp` is not copied: the check below runs the port.

## Check

```bash
make -C software/fvit/reference check
```

Builds `build/fvit/reference_check` and runs it: the tokeniser and the reference encoder for the 16 crops at 1, 3 and
6 passes, every value compared with the archive: 89 stages, 35,116,800 values, 0 mismatches ("FVIT REFERENCE PASS";
log in `build/fvit/reference_check.log`). The Cereals program compares with `tv.*` directly; the A53 app compares
with `tv.*` and, on 24 synthetic picture sets for which the archive has no vectors, with this reference.
