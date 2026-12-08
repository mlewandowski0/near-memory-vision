# fViT (tinySTT v4 layout A) on Cereals v1

The encoder of a small vision transformer, mapped to the 60 × 60-PE Cereals v1 array (cereals-v1 image,
10 × 10 patches of 6 × 6 PEs, 200 MHz) and run on the KV260. `fvit_iob.cpp` is the program; built without switches
it is the measured design (variant **x2**).

| Result (x2, per output) | 6 passes | 3 passes | Evidence |
|---|--:|--:|---|
| Board: median time per output in a continuous stream | **1.687 ms** | **0.897 ms** | KV260, `research/paper/cereals_v1_2026_10/results/lv1_board_20261024` |
| Board: energy per output (above B1 idle) | 9.726 (2.484) mJ | 5.161 (1.291) mJ | INA260 VCC_SOM, same session |
| Board: outputs checked bit-exact in the energy windows | 88,381 | 165,404 | every latent compared |
| Model: list makespan (`list_model.py`) | 1.504 ms | 0.781 ms | analytical, over the recorded list |
| Jetson Nano MAXN, for comparison | 1.740 ms | 0.918 ms | on par: Cereals 1.03× / 1.02× |
| Jetson AGX Orin, for comparison | 0.122 ms | 0.072 ms | 12–14× faster than Cereals |

The model and the board differ by 12–15 % ("Model against board" below). The comparison with the A53 baseline
([`../ARM_A53/`](../ARM_A53/README.md): 1.74× / 1.67× faster) and the energies are in [`../README.md`](../README.md).

**Co-design, disclosed.** tinySTT v4 layout A was designed for this array: 100 tokens fill the 10 × 10 patches one
to one, D = 72 is two slots of 36 PEs, and every layer shift is 6 (the MAC's fixed SCALE_CLIP shift). Three
cereals-v1 features were added with this workload family in mind and are used here: SPILL.CHIP (K and V stay on
chip), IMPORT.REPL.SEL (17-cycle packers) and the 10-band LDG.TILE (one strip carries a whole patch row of keys).
The ablation below measures each in the model.

The program derives from Nicholas Fry's v2 (`cereals-benchmarks` `cereals/workloads/fvit/tinystt_fabric_v2.cpp`,
3.319 / 1.719 ms on the previous 60 × 60 image): its bit-serial arithmetic kernels and the streamed lane layers are
v2's; the I/O (resident weights, one list an output) and the attention are this program's.

## The model

Archive `tinystt_v4_layoutA.bin` (sha256 `60d26b1b…5930`, from `gen_model.py` in cereals-benchmarks) holds the
weights, the per-layer exponents and test vectors for 16 crops.

1. **Token pictures (host).** A crop is cut into 100 boxes (`boxes`: y0, x0, size); each box is resampled to 6 × 6
   per colour (box mean rounded half away from zero for size > 6, nearest sample otherwise), minus 128: 100 pictures
   of 108 int8 values.
2. **Embedding.** x0 = requant(embed(picture) + extra); embed is 108 → 72, `extra` a per-token constant (position
   and size).
3. **Six passes** (1–6 selectable), each a pre-norm block: x = requant(x + x0) before passes 2–6 ("inject");
   n = norm1(x); q, k, v = qkv(n) (72 → 3 × 72); 6 heads of 12: s = q·kᵀ (100 × 100 a head), p = ReLU(s) (pass 1:
   then a rounding shift by 2), a = p·v; x = requant(x + proj(a)); n = norm2(x); h = ReLU(ff1(n)) (72 → 144);
   x = requant(x + ff2(h)). Pass 1 uses block A's weights, passes 2–6 the shared block B; each pass has its own
   norms.
4. **Latent.** latent(x): 72 → 16 per token.

All tensors are int8 with power-of-two scales. Every layer is y = clip8((32 + Σ a·w + 64·b) >> 6), every norm a
folded per-channel scale and offset, every requantisation a round-half-up shift with saturation. Each is exact on the
array (the comments in `fvit_iob.cpp` give the widths), so the program reproduces the test vectors bit for bit.

## Mapping

**Tokens and channels.** Token t lives in patch `patch_of_token[t]` of the 10 × 10 grid, one token a patch. Its
channels are stored *channels across*: slot s (8 bit-planes) holds channels 36 s … 36 s + 35, one per PE. x and
every 72-channel tensor take 2 slots, the 144-channel hidden layer 4.

**Dense layers (v2's streamed lane layers).** Each patch has a 4-lane int8 MAC with a 24-bit accumulator; a packed
word is one plane carrying 4 int8 lanes in PEs 0–31. A packer turns a channels-across tensor into lane-replicated
words (word ACT + k = input k in all four lanes; IMPORT.REPL.SEL, 17 cycles a word). Weights are words of four
output rows; a layer streams them from the store, 80 words a 6-row tile frame (FETCH.CHIP, then LDG.TILE band j / 8,
bit j % 8 → a plane), through three staging buffers. A body kernel loads one frame and runs the MACs of the previous
one; a group of four outputs is START, 72 (or 144) MACs, a bias MAC and SCALE_CLIP. EXPORT turns 9 result words back
into one channels-across slot.

**Plane map** (planes 0–991 used; 1023 is the hazard-gap plane):

| Planes | Name | Contents |
|---|---|---|
| 0–239 | WSTG | dense layers: 3 staging buffers of 80 streamed weight words |
| 240–255, 256–271 | OUTC, BIASC | the current period's 16 result words and 16 bias words |
| 272–451 | ACT | 180 lane-replicated activation words (108 embedding inputs, 72, or 144) |
| 452–523 | OUT | 72 result words of a layer (qkv: 54 groups) |
| 524–595 | BIAS | 72 bias words |
| 596–611 | T1 | 2 slots: the 72-channel input of the next layer |
| 612–643 | HIDB | 4 slots: the hidden layer (and the mosaic during the embedding) |
| 644–707 | SC_G, SC_B | folded norm: per-channel scale (2 × 8 planes) and offset (2 × 24) |
| 708–771 | QKV | 8 slots: exported q, k, v |
| *attention overlay* | | *the dense regions are dead during attention* |
| 0–206 | PW | 200 P words: quad Q, key j at 100 Q + j (+7 IMPORT overhang) |
| 207–233 | QA | 24 q words |
| 234–251 | VW | 18 V words (parked during the scores) |
| 252–491 | KST | K staging: 10 keys × 24 words |
| 352–378, 379–402 | KW, DUPT | 24 K words and the duplication scratch, made while the qkv layer still streams |
| 207–806 | VST | V staging: 100 keys × 6 words (after the scores) |
| 807–824, 825–832 | PVR, TMP | 18 P·V result words; one exported chunk of P words |
| *persistent* | | |
| 833 | C64 | the constant word {64, 64, 64, 64} (the bias MAC's A operand) |
| 834–881 | X, X0, EXTRA | residual stream, its first value, the per-token constant (2 slots each) |
| 882–979 | ACC, XS, CLIPT, CLIPS, CF, CT | scratch of the bit-serial kernels (24-bit accumulator etc.) |
| 980–987, 988–991 | REPL, MASKS | packer scratch (ablation only); the four duplication masks |

### Attention, heads in lanes, step by step

v2 put four *keys* in the lanes of a word. Its probabilities came out with keys in lanes, but P·V needs them as the
lane-replicated A operand, so v2 exported and repacked them for every head (**packp**: 100 channels × 26 cycles ×
6 heads a pass), and the host had to rebuild K and V as key-in-lane tile frames every pass.

Here lane l of every attention word belongs to a **head**: quad Q = 0 holds heads 0–3, quad Q = 1 heads 4, 5, 4, 5
(the two-head quad duplicated). Both MAC operands carry the same head in a lane, so each lane computes its own head's
dot product and no operand needs replicating.

1. **qkv.** The qkv layer's output rows are permuted so that its packed results *are* the attention words: q and k
   words (Q, d) with lane l = head h(Q, l), dim d; V words in a "two-dim" layout, 12 words (heads 0–3, dim e) and
   6 words with lanes (4, e), (5, e), (4, e + 6), (5, e + 6). The layer makes 18 groups each of q, k and v (54, as
   v2); the 12 duplicated quad-1 words of q and k are built on the array by four masked NEWS moves within each
   patch. q, k and v are requantised bit-serially (EXPORT, rounding shift, IMPORT: exact, no clip can occur).
2. **K / V path, never through DRAM.** STG captures 8 word-planes of every patch (capture bit b = word 8 f + b);
   **SPILL.CHIP** writes the 60 × 60 capture frame into the URAM store. K takes 3 frames (24 words), V 3 frames of
   6 words; two spill areas alternate between passes. K is made and parked while the q and v groups still stream
   through the qkv layer, V during the scores; the STGs ride inside other kernels at least 23 cycles apart (the
   capture fence), and each SPILL.CHIP is placed two or three FETCH.CHIPs later so that its drain runs under compute
   (a FETCH.CHIP after a SPILL.CHIP waits for it).
3. **Scores**, one patch row pr of keys at a time: **FETCH.CHIP** of a 6-row strip of each K frame (SX 1, row stride
   60) gives a tile frame whose band t is key patch (pr, t); **LDG.TILE** band t, bits 0–7 (one burst; bands 8 and 9
   need the cereals-v1 4-bit band select) hands words 8 f … 8 f + 7 of key (pr, t) to *every* patch (K staging,
   10 keys × 24 words). Then 20 score words: START, 12 MACs (A = the token's own q word, B = the key's K word),
   SCALE_CLIP → P word (Q, j), lane l = clip8((32 + Σ_d q[h, d] k_j[h, d]) >> 6).
4. **ReLU**: 23 chunks of EXPORT 9 words → 8 planes, ReLU (pass 1: then + 2, >> 2) bit-serially, IMPORT back. A
   plain IMPORT gives a word with heads in lanes, which is exactly P·V's A operand: **packp disappears**, and so do
   v2's per-head q copies.
5. **P·V**: 3 groups of 6 output words. Each group stages the V words of all 100 keys (10 strips of its V frame,
   LDG.TILE band t bits 0–5), then per output word START, 100 MACs (A = P word of key j, B = V word of key j),
   SCALE_CLIP. The duplicated quad lets one word carry two output dims of heads 4 and 5: 18 P·V words, not 24.
6. **proj** takes the P·V words (EXPORTed and packed) with its input columns permuted to their order.

Per pass in the model (x2): scores 6,158 cycles, P·V 4,404, apply 1,271, ReLU 1,099, q / k / v post 867; the
attention as a whole 13,799 cycles a pass, against 33,064 in stage 1 (v2's attention).

## One output: the command list

One output is **one LOAD.DRAM** (the token mosaic, 3 frames, 10.8 KB), **one command list** (recorded once, replayed
from the store) and **one UNLOAD.DRAM** (the latent, one frame). At 6 passes the list has 2,812 commands (44,992 B):
1,548 LAUNCH, 1,226 FETCH.CHIP, 36 SPILL.CHIP, 1 UNLOAD.DRAM and END. No host work inside it.

| Stage | What the list does | LAUNCH / FETCH / SPILL | Model cycles |
|---|---|--:|--:|
| embed (once) | 3 mosaic frames (the first FETCH.CHIPs wait on the LOAD.DRAM's watermarks), each LDG'd and packed; the 128 → 72 layer; x0 | 43 / 33 / 0 | 8,286 (+546 waiting for input) |
| per pass: norm1 | norm frame, folded norm, pack | 3 / 1 / 0 | 1,943 |
| per pass: qkv | 49 weight frames + 1 bias frame; K made and parked inside the layer; q and v after it | 60 / 50 / 3 | 10,929 |
| per pass: scores | 10 key rows × (3 strips, 3 LDG.TILE kernels, 1 score kernel); V parked here | 40 / 30 / 3 | 6,158 |
| per pass: ReLU | one kernel | 1 / 0 / 0 | 1,099 |
| per pass: P·V | 3 groups × (10 strips with their LDG.TILE kernels, 1 P·V kernel) | 33 / 30 / 0 | 4,404 |
| per pass: apply, proj | EXPORT and pack; 72 → 72; residual | 25 / 18 / 0 | 5,181 |
| per pass: norm2, ff1, ff2 | folded norm; 72 → 144, ReLU, pack; 144 → 72, residual | 86 / 69 / 0 | 18,150 |
| passes 2–6: inject | x = requant(x + x0) | 1 / 0 / 0 | 429 |
| latent (once) | 72 → 16, EXPORT, STG, UNLOAD.DRAM | 12 / 5 / 0 | 2,432 |

With `OUT_DIR` the program writes the list as events (`events.txt`), its exact bytes (`lists.txt`), every kernel's
instruction words (`programs.txt`: 164 kernels, 5,902 of 8,128 instruction words at 6 passes) and the resident store
image (`resident.bin`).

## What is timed and what is not

The timed unit on the board (`FVIT_REPEAT_SECONDS`, `run_output()`): copy the pre-built mosaic into the TX buffer,
start its LOAD.DRAM, arm the RX DMA, start the list, wait for the list and for the RX DMA, wait for the LOAD.DRAM,
and unpack the latent (100 × 16 int8) from the cacheable RX buffer. Outputs run back to back, cycling through the
16 crops; the reported time is the median.

Not timed:

* **Set-up, once per process:** loading the archive; building every weight, bias, norm and constant tile frame and
  writing them into the URAM store (130,112 B, **resident for the whole run**, loaded once); writing the kernels into
  instruction memory; loading the persistent constants; recording the command list into the store.
* **The tokeniser and the input layout.** The 16 crops are tokenised into array mosaics before the loop, so the
  timed unit starts from the array's preferred input layout, the 60 × 60 × 3 token mosaic (the scatter from the
  100 × 108 token pictures into the mosaic, 10,800 byte writes, is untimed). **Protocol decision (25 Oct 2026):**
  every platform is timed from its own preferred input layout, and tokenisation and layout preparation are untimed
  on all of them; the A53 baseline (`../ARM_A53/`, `fvit-stt`) likewise prepares its padded token-picture rows
  before its timed interval. The Jetson numbers (not re-measurable, no device access) start from the 100 × 108 token
  pictures in device memory.
* **The check:** each output's latent is compared with its test vector after the interval.

The **energy windows** of the board harness run from the line before `repeat:` to that line, so they include the
per-output latent check, the copy of the next mosaic into `g_mosaic` and the one-off tokenisation of the 16 crops
(window throughput 1.698 / 0.907 ms an output against the 1.687 / 0.897 ms median).

## Correctness

Each run checks, against the archive's test vectors:

1. **Crop 0 stage by stage** (the encoder is split into lists at every check and each stage read back): the token
   pictures and the mosaic; x0; for every pass stream_in, norm1, q, k, v, the scores and the attention weights of
   all 6 heads (60,000 values each, plus the 20,000 duplicated-lane values counted separately), apply, attn_out,
   stream_mid, norm2, hidden, mlp_out, stream_out; the latent.
2. **The latents of all 16 crops** from the recorded production list, the list that is timed (25,600 values).
3. **In the timed loop**, every latent.

The program prints `FVIT IOB PASS` only if every comparison (89 at 6 passes) has 0 mismatches. Host simulator
(strict, LDG and BCAST hazards on): every variant passes at 1, 3 and 6 passes. Board (x2, 6 and 3 passes): PASS, and
0 mismatches over the 253,785 latents of the energy windows.

## Ablation

The development steps towards x2, kept so that each step's effect can be rebuilt from this source. Each variant is
x2 with optimisations removed: `build.sh` defines them, the switches are listed at the top of `fvit_iob.cpp`, and code
that only an ablation uses is marked "ablation". All 12 pass every check at 1, 3 and 6 passes. Cycles from
`list_model.py` at 200 MHz; only x2 ran on the board.

| Variant | Step (each row adds one to the row above, from s2) | Lists | Array cycles, 6 passes | List makespan, 6 / 3 passes | Attention a pass |
|---|---|--:|--:|--:|--:|
| s1 | stage 1: v2's attention, K / V through the host every pass; 26-cycle packers | 7 | 426,965 | 2.169 / 1.120 ms + host K / V | 33,064 |
| s1sel | s1 with IMPORT.REPL.SEL packers | 7 | 369,733 | 1.883 / 0.973 ms + host K / V | 26,420 |
| s2 | stage 2: heads in lanes, K / V on chip, nothing else | 1 | 348,226 | 1.790 / 0.933 ms | 18,506 + 2,150 qkv |
| a1 | + single-term q / k / v requantisation as a rounding shift | 1 | 341,050 | 1.754 / 0.915 | 17,310 |
| a2 | + K made and parked under the qkv layer, V under the scores | 1 | 341,068 | 1.711 / 0.894 | 15,878 |
| a3 | + duplicated q / k words built on the array (54 qkv groups, not 66) | 1 | 329,440 | 1.653 / 0.864 | 16,088 (qkv −2,150) |
| a4 | + the parked frames' STGs folded into other kernels | 1 | 325,180 | 1.632 / 0.854 | 14,992 (+386 in qkv) |
| a5 | + pass 1's ReLU-and-shift as an 8-bit unsigned shift | 1 | 324,421 | 1.628 / 0.850 | 14,866 |
| a6 | + score MACs unrolled (attention done) | 1 | 321,877 | 1.615 / 0.844 | 14,442 |
| x1 | + embedding packed slot by slot, 108 channels | 1 | 320,949 | 1.609 / 0.837 | 14,442 |
| **x2** | **+ IMPORT.REPL.SEL packers: the measured design** | 1 | **300,047** | **1.504 / 0.781** | **13,799** |
| x2b8 | x2 with 8 LDG.TILE bands (keys 8, 9 of a row from a second strip) | 1 | 301,517 | 1.533 / 0.795 | 14,747 |

"Attention a pass" = q / k / v post, K / V park or read-back, scores, ReLU (+ packp), P·V, apply, and the array idle
before them; the qkv layer itself is apart. Stage 1's host K / V round trip (4 read-back frames, 48 tile frames
built, a 17 KB LOAD.DRAM) is not in its makespan: 38–73 µs a pass on the x86 host, estimated 0.1–0.25 ms on the A53.
Model sensitivity (x2, 6 passes): 4 cycles a list command or 60-cycle strip fetches change nothing; the old
4 B / cycle capture drain would cost +6 %.

## Model against board

The board's 1.687 / 0.897 ms are 12.2 % / 14.9 % above the model's list makespan (1.504 / 0.781 ms): +36.6k and
+23.3k cycles at 200 MHz. The same model is within 1 % of the board for GBP-DFF (237 launches, 128 FETCH.CHIPs),
so the difference lies in something fViT has much more of. A straight line through the two pass counts gives about
4.4k cycles a pass plus about 9k cycles (45 µs) an output. A pass has 249 launches, 198 strip fetches, 6 SPILL.CHIPs,
287 REPEATs, 351 START / SCALE_CLIP pairs and 1,954 LDG / LDG.TILE words, so the per-pass excess would be about
18 cycles a launch, or 22 a fetch, or 2.3 an LDG word. Not modelled, and so candidates: the list reader fetching 45 KB
of commands from the same store the strips come from; a per-launch cost above the 1-cycle seam; the 10-band
LDG.TILE bursts and IMPORT.REPL.SEL (new in cereals-v1, costed from the RTL description but not RTL-replayed in
this list); host time per output above the 8 µs estimate (the fixed part). The deciding check is an RTL replay of the
1-pass x2 list (as [`software/gbp_dff/cereals/rtl_replay.py`](../../gbp_dff/cereals/rtl_replay.py) does for
GBP-DFF), which gives cycle stamps launch by launch.

## Run

Host simulator (x86):

```bash
software/fvit/cereals/build.sh                       # x2, the measured design -> build/fvit/fvit_sim_x2
CEREALS_SIM_STRICT=1 CEREALS_SIM_LDG_HAZARD=1 CEREALS_SIM_BCAST_HAZARD=1 \
  build/fvit/fvit_sim_x2 build/fvit/tinystt_v4_layoutA.bin 6 DIR    # all checks; DIR gets the trace files
PYTHONPATH=simulation python3 software/fvit/cereals/list_model.py DIR       # cycles and time
software/fvit/cereals/run_all.sh                     # x2 and every ablation variant at 1 / 3 / 6 passes -> summary.md
software/fvit/cereals/build.sh a3                    # one ablation variant
```

`build.sh` puts the archive in place with `../reference/fetch_archive.sh` (from cereals-benchmarks commit 1318bf3, or `FVIT_ARCHIVE_SRC`) and checks its sha256. `make` (this folder) builds `fvit_sim_x2` and the KV260 binary (natively on the board; on the workstation cross-compiled with the board's GCC 11.4 in the `cross.Dockerfile` container); `make check` runs x2 at 1, 3 and 6 passes in the strict simulator; `make ablation` runs `run_all.sh`.

KV260 (cereals-v1 image `cereals_lv1_200mhz` at 200 MHz, driver module loaded with `tx_bytes >= 131072` and
`rx_bytes >= 82944`, health check passed, no other accelerator client; `docs/board_care.md` first):

```bash
software/fvit/cereals/build.sh x2 native             # on the board: g++ 11.4, -mcpu=cortex-a53, final2 transport switches
sudo build/fvit/fvit_x2 build/fvit/tinystt_v4_layoutA.bin 6 DIR                          # all checks
sudo FVIT_REPEAT_SECONDS=30 build/fvit/fvit_x2 build/fvit/tinystt_v4_layoutA.bin 6       # timed loop
```

The measured session used `research/paper/cereals_v1_2026_10/results/lv1_board_20261024/harness/` (`build_lv1.sh`,
`fvit_correct.sh`, `energy_lv1.sh`). Its build command passes the switches of commit 59ff25a9
(`-DFVIT_REQ_FAST … -DFVIT_PACK_SEL`), which this source no longer reads: it builds the same x2.

## Source identity

The restructuring of 25 October 2026 (measured design as the default, ablations isolated, comments, this README)
changes nothing the program generates or computes. For all 12 variants at 1, 3 and 6 passes, `programs.txt`,
`events.txt`, `lists.txt` and `resident.bin` are byte-identical to those of 59ff25a9; every check line and count is
identical, and so are the model's cycles. The x2 programs and events also equal the ones the board wrote. An aarch64
build of 59ff25a9 with the board's compiler version (Ubuntu gcc 11.4.0) and flags reproduces the board binary
(sha256 `0f6839cc…`); the restructured source builds cleanly with the same compiler and flags. Evidence and scripts:
`build/fvit/identity_20261025/` (not committed).

The move from `examples/fvit/` into this folder (25 October 2026) changed paths only: for all 12 variants at 1, 3 and 6
passes the generated files, checks and model cycles are identical to those of the source before the move, and the
aarch64 x2 binary is byte-identical (`build/software_fvit_identity/`).

## Files

| File | Contents |
|---|---|
| `fvit_iob.cpp` | the program: set-up, kernels, the recorded list, checks, timed loop |
| `build.sh` | builds x2 (default) or an ablation variant, for the host simulator or the KV260 |
| `run_all.sh`, `summarize.py` | every variant at 1 / 3 / 6 passes, and the results table |
| `list_model.py` | per-kernel cycles (`cereals.timing`) and the list timeline model |
