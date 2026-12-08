> **Source audit: 9 September 2026.** Worked mappings below are examples; historical
> microbenchmarks are not current application timings. See [performance](results/performance.md).

# Type-2 In Depth — mechanism, usage, and the QKV mapping

!!! note "Patch memory in Cereals v1"
    Part 1 describes the patch of the 48 × 48 release of 30 September 2026 (`patch_2b.sv`, two mirrored BRAMs,
    now in `hardware/legacy/rtl_48x48_20260930/`). In Cereals v1, the deployed design, each patch has **one**
    1K × 36 BRAM double-pumped at 400 MHz (`hardware/rtl/psmem_dp.sv`), which still delivers two operand reads
    (`read_data_src1`, `read_data_src2`) and one write per 200 MHz array cycle; the Type-2 sidecar is in
    `hardware/rtl/patch_1b.sv` and taps those two reads in the same way. Cereals v1 also has
    `IMPORT.REPL.SEL` (sub-op 8), uses `CORNER_TURN_STYLE = 1`, gates the DSP operands outside MAC cycles, and
    does not build `SYS.STEP`. See [ISA §4.6](ISA.md) and `hardware/rtl/READING_GUIDE.md`.

A detailed companion to [Type-2 Compute](type2_compute.md) (which is the gentle intro).
This page covers **exactly how the RTL works**, **how to program it** (with real code),
and **how a QKV linear layer maps onto the DSP units**.

---

# Part 1 — Exactly how it works

## 1.1 The data path, end to end

A patch holds two mirrored BRAMs (`scratchpad`, `scratchpad2`) — identical content, so
the patch can do **two reads per cycle**. Type-2 rides on top of that:

```
                       ┌─────────────── patch (hardware/rtl/patch_2b.sv) ────────────────┐
 sequencer  ──addr──►  │ scratchpad.A[operand]  ─► read_data_src1 ─┐            │
 (3'b111)              │ scratchpad2.A[dest]    ─► read_data_src2 ─┤            │
                       │                                           ▼            │
                       │                              ┌── type2_unit (4 DSP) ──┐│
                       │  seed=ROUND ───────────────► │ P += A*B  (per lane)   ││
                       │  start / mac_en (decoded) ─► │ acc_packed (4×24-bit)  ││
                       │                              └───────────┬────────────┘│
                       │                                          ▼             │
                       │                          type2_scale_clip ─► sc_out    │
                       │  (corner-turn staging) ─► ct_words / ct_planes         │
                       │                                          ▼             │
                       │   t2_din mux ─► scratchpad/scratchpad2 write port B    │
                       └────────────────────────────────────────────────────────┘
```

The Type-2 sidecar **taps the two existing reads** and **muxes the write** — it never
adds a BRAM port, and Type-1 logic is untouched.

## 1.2 The packed data format

Type-1 stores int8 as **8 bit-planes** (1 bit of every PE per address). Type-2 needs a
whole byte at once, so it stores **4 PE bytes packed in one 36-bit word** (4×8 = 32 bits
used, 4 spare). Nine such words cover a patch's 36 PEs.

The DSP reads only the low 32 bits of each read port:

```systemverilog
a_packed = read_data_src1[31:0]   // 4 lanes of operand A
b_packed = read_data_src2[31:0]   // 4 lanes of operand B
```

## 1.2b The two BRAMs, and the two memory layouts

Each patch owns **two identical BRAMs** — `scratchpad` and `scratchpad2`
(`hardware/rtl/memory_block2.sv`), each **36 bits wide × 1024 deep** (one `RAMB36` each). They are
kept **mirrored**: every write goes to *both* at the same address, so their contents are
always identical. The mirror exists to give **two read ports** — port A of each BRAM is
one read — so the patch reads two operands every cycle:

```
scratchpad.A [operand]  ─► read_data_src1     (Type-1 src1  /  Type-2 A-word)
scratchpad2.A[dest]     ─► read_data_src2     (Type-1 src2  /  Type-2 B-word)
```

`mem_block2` is a plain synchronous-read dual-port BRAM (`ram_style="block"`, port A
read-only, port B read/write). The one subtlety is a small **write-forwarding mux** kept
*outside* the BRAM `always_ff`: on a same-address read-A/write-B in the same cycle the
block returns the old value, and the bypass replaces it one cycle later — done in fabric
FFs so the `mem[]` array still infers as block RAM.

**Both data formats live in this same memory, at different addresses.** A patch word is
36 bits = the 36 PEs of the patch:

| | Type-1 — bit-planes | Type-2 — packed |
|---|---|---|
| one 36-bit address holds | **one bit of all 36 PEs** (a bit-plane) | **four whole PE bytes** (4×8, 4 bits spare) |
| an int8 value occupies | **8 addresses** (`a … a+7`; bit *i* at `a+i`) | ¼ of **one address** (shared with 3 PEs) |
| a patch's 36 lanes need | 8 addresses per value | **9 addresses** (4 lanes each) |
| read by | the bit-serial ALU — one plane per cycle | the DSP — a whole byte per cycle |

So **Type-1 is bit-interleaved** (a value smeared across 8 planes, one bit per PE per
address — perfect for a bit-serial ALU that wants one bit per cycle), and **Type-2 is
byte-packed** (four PEs' whole bytes side by side — perfect for a DSP that wants an
operand in one read).

**Why exactly 9 packed words, and which bits.** A packed word must hold whole 8-bit
bytes, and the word is 36 bits: `36 / 8 = 4.5`, so **4 bytes fit** (4×8 = 32 bits, bits
[35:32] spare — a 5th byte would need 40 bits). With **36 PEs**, that's `36 ÷ 4 = 9`
words. Within packed word `m`: `bits 7:0` = PE `4m+0`, `15:8` = PE `4m+1`, `23:16` =
PE `4m+2`, `31:24` = PE `4m+3`; `35:32` unused. A bit-plane word instead uses **all 36
bits** (bit `p` = that plane's bit for PE `p`). So packed is *slightly* less dense (9
words vs 8 planes for the same 36 values, plus 4 spare bits each) — the price of
DSP-ready operands. The
[corner-turn](#15-the-corner-turn-hardwarertltype2_corner_turnsv) is exactly the transpose
between the two: **packed word `m`, lane `l`, bit `b` ⇄ bit-plane `b`, PE `4m+l`**.

## 1.3 The DSP MAC unit (`hardware/rtl/type2_unit.sv`)

Per DSP lane, the whole compute is three lines — and this exact shape is what makes
Vivado map it to a hardened DSP48E2:

```systemverilog
(* use_dsp = "yes" *) logic signed [ACCW-1:0] p; // patch passes ACCW=24
always_ff @(posedge clk) begin
  if (!rst_n)      p <= '0;
  else if (start)  p <= seed;            // DSP: P = C   (seed = round bias, or 0)
  else if (mac_en) p <= p + a_i * b_i;   // DSP: P = A*B + P
end
```

Two things are load-bearing:

- **`use_dsp="yes"` on a behavioral `a*b+p`** — this is *both* Verilator-simulatable (so
  the cocotb tests run the arithmetic) *and* inferred as a DSP48E2 by Vivado. One RTL,
  two flows. Confirmed in synthesis: exactly `DSP_PER_PATCH` DSPs, ~2 LUT.
- **Sync reset** (`if(!rst_n)` inside `posedge clk`, no `negedge rst_n`) — the DSP48E2's
  P register has no async reset, so an async reset would force the integrated 24-bit accumulator
  out into fabric flip-flops. Sync reset keeps it in the DSP.

`DSP_PER_PATCH` is a standalone-unit parameter. The integrated patch derives
its lane count from the packed word width, capped at four: 256 lanes across
the deployed grid. The standalone ACCW default is 48; the patch passes 24.

## 1.4 Round-in-DSP + scale-clip

`SCALE_CLIP` requantizes the integrated 24-bit accumulator to int8: `clip(P >> s)` (P already includes the START rounding seed),
with `s = 6` in the encoder. The rounding bias `2^(s-1) = 32` is **folded into the
`START` seed** instead of added by SCALE_CLIP:

```
START:  P = 32                       (seed = the round bias)
MAC×k:  P = 32 + Σ X[k]·W[k]          (accumulate on top)
SCLIP:  clip(P >> 6)                  = clip((32 + ΣX·W) >> 6)   ✓ the rounded result
```

Because rounding commutes with the sum, this keeps **one DSP per lane** — a separate
"add the round" op would have inferred a second DSP and doubled the count. `SCALE_CLIP`
itself is then just a wire-window shift (`P[s +: 8]`) plus an exact int8 saturate
(`hardware/rtl/type2_scale_clip.sv`, ~64 LUT).

## 1.5 The corner-turn (`hardware/rtl/type2_corner_turn.sv`)

`IMPORT`/`EXPORT` transpose between bit-planes and packed words. The transpose itself is
pure wiring (0 LUT): for word `m`, lane `l`, bit `b`:

```
words_out[m·36 + l·8 + b] = planes_in[b·36 + (m·4 + l)]
```

In the sidecar the planes/words are **staged** in a register array as they stream in
(read phase), then the transpose result is written out (write phase). The staging uses a
per-slot clock-enable and array-indexed reads — *not* dynamic packed part-selects, which
Vivado would turn into a barrel shifter (this was the 137%→78% LUT fix).

## 1.6 How the sequencer drives it (`hardware/rtl/sequencer.sv`, `3'b111` arm)

Type-2 is instruction type `3'b111`; the sub-op is in the ALU field. The sequencer's arm:

- **Compute ops** (START=1, MAC=2, SCALE_CLIP=3) — **1 cycle**:
  `operand = instr_base_src` (→ `read_data_src1`, operand A),
  `dest_addr = instr_base_dest` (→ `read_data_src2`, operand B, and the write address).
- **IMPORT** (4) — sweeps `operand` for the 8 plane reads, then `dest` for the 9 packed
  writes (17 cycles). **EXPORT** (5) — the reverse (9 reads, 8 writes).

The patch is a 1-cycle pipeline: the sequencer broadcasts at cycle *T*, it's registered
to `*_exec` at *T+1*, and the BRAM read lands aligned with the execute stage — so on the
exec cycle the sidecar has `read_data_src1/src2` ready and drives the DSPs / write.

## 1.7 The write mux (the one place Type-2 changes the write path)

```systemverilog
t2_din = t2_sclip  ? {pad, sc_out}                 // SCALE_CLIP: packed int8 result
       : t2_imp_wr ? t2_ct_words_arr[idx]          // IMPORT write: a corner-turned word
       : t2_exp_wr ? t2_ct_planes_arr[idx]         // EXPORT write: a corner-turned plane
       :             masked_write_data;            // else: the Type-1 ALU result, verbatim
t2_we  = mem_we || t2_sclip || t2_imp_wr || t2_exp_wr;
```

For any non-Type-2 cycle this is exactly the old Type-1 write — that's why Type-1 is
provably untouched.

## 1.8 Corner-turn: staged vs build-register (a measured alternative)

The staged transpose above is the deployed default. Its cost is concentrated in the
**output mux** of §1.7 — the `t2_ct_words_arr[idx]` / `t2_ct_planes_arr[idx]` selects,
plus the staging registers — measured at ~140 LUT + ~510 FF per patch.

We prototyped and measured an alternative, the **build-register corner-turn**
(`hardware/rtl/build_corner_turn.sv`, cocotb-verified bit-exact against the transpose in
`tests/rtl/build_corner_turn_test.py`). Instead of staging all 8 planes / 9 words and
selecting outputs through a mux, it assembles **one output at a time from the front 4
lanes**, bit-by-bit, in a shift register — the sequencer cycles the remaining groups to
the front with a patch-shift. No staging array, no output mux, so **no dynamic-index
part-select anywhere** (the part-selects were the barrel shifter that caused the original
LUT scare).

The alternate build-register implementation is selected by the existing
`CORNER_TURN_STYLE=1` parameter. At 6 × 6, IMPORT/EXPORT costs are
81/80 issue cycles, versus 17/17 for the default staged style 0.
IMPORT.REPL stays at 17 cycles: style 1 builds and replicates a word;
style 0 uses the normal staged import with replicated source values.

Earlier whole-patch OOC comparisons motivated this area/bandwidth trade-off.
They do not describe current full-system utilization or establish a whole-layer
speedup. Use the default style 0 for the recorded workload configuration.

---

# Part 2 — Using it (with real code)

Type-2 ops are emitted through the `Program` builder (`simulation/sim/simulator_ir.py`) and run
through the grid. All snippets below are lifted from `tests/rtl/type2_grid_test.py`.

## 2.1 The op API

```python
from sim.simulator_ir import Program, Type2Op

prog = Program()
prog.type2(Type2Op.START)                      # seed accumulators (round bias)
prog.type2(Type2Op.MAC, rs1=A_addr, rs2=B_addr)   # P += A-word · B-word
prog.type2(Type2Op.SCALE_CLIP, rd=RES_addr)       # clip(P>>6) -> packed word @ RES
prog.type2(Type2Op.IMPORT_T1, rd=packed, rs1=planes)  # bit-planes -> packed
prog.type2(Type2Op.EXPORT_T1, rd=planes, rs1=packed)  # packed -> bit-planes
```

Address convention: **MAC** reads `A-word` from `rs1` (→ `scratchpad`) and `B-word` from
`rs2` (→ `scratchpad2`); **SCALE_CLIP** writes to `rd`.

## 2.2 Example — one group of 4 output channels

Compute `Y[lane] = clip((32 + Σ_k A[k]·W[k][lane]) >> 6)` for 4 lanes, `K` input channels.
Poke the packed operands, run START → K·MAC → SCALE_CLIP, read the result word:

```python
for k in range(K):
    _poke(rtl, 0, 0, A_BASE + k, _pack4([A[k]] * 4))   # A-word = activation ×4 (broadcast)
    _poke(rtl, 0, 0, B_BASE + k, _pack4(Wt[k]))        # B-word = the 4 weights

prog = Program()
prog.type2(Type2Op.START)                              # P = 32 (all 4 lanes)
for k in range(K):
    prog.type2(Type2Op.MAC, rs1=A_BASE + k, rs2=B_BASE + k)
prog.type2(Type2Op.SCALE_CLIP, rd=RES)                 # -> packed int8 word @ RES
await rtl.run_program(prog)

res = rtl.read_patch_word(0, 0, RES, "scratchpad")     # unpack 4 int8 lanes from the word
```

Reading/writing packed words directly uses the patch hierarchy:
`rtl._patch(py, px).scratchpad.mem[addr].value` (poke) and
`rtl.read_patch_word(py, px, addr, "scratchpad")` (read).

## 2.3 Example — a full layer from bit-planes (with corner-turn)

`IMPORT` the bit-plane operands, run the 9-group loop, `EXPORT` the results back to
bit-planes so Type-1 ops can consume them:

```python
prog.type2(Type2Op.IMPORT_T1, rd=BW + k*NWORDS, rs1=weight_planes)   # weights -> packed
prog.type2(Type2Op.IMPORT_T1, rd=AW + k*NWORDS, rs1=act_planes)      # activations -> packed
# ... for g in 9 groups: START; for k in in_dim: MAC; SCALE_CLIP -> result[g] ...
prog.type2(Type2Op.EXPORT_T1, rd=out_planes, rs1=RES)               # results -> bit-planes
```

## 2.4 Example — the compact REPEAT form (what firmware emits)

The 9-group × in-channel loop is a **nested REPEAT**, not unrolled — the addresses
auto-stride. This is the exact QKV-pass program:

```python
# L1 = 9 groups (activation shared across groups → src-stride 0; B/result → dest-stride +1)
# L0 = in-channels (A → src-stride +1; B → dest-stride +NWORDS)
l1_hdr, l1_str = _encode_repeat(1, iter_count=9,      body_len=5, dest_stride=1,      src_stride=0)
l0_hdr, l0_str = _encode_repeat(0, iter_count=IN_DIM, body_len=1, dest_stride=NWORDS, src_stride=1)
words = [
    l1_hdr, l1_str,
      _t2word(Type2Op.START),
      l0_hdr, l0_str,
        _t2word(Type2Op.MAC, rs1=AW, rs2=BW),
      _t2word(Type2Op.SCALE_CLIP, rd=RES),
] + [0]*8                         # NOP drain
await rtl.run_program(words)
```

---

# Part 3 — How QKV maps onto the DSP units

## 3.1 The problem

QKV projects each token's 64-dim input `X` to a 192-dim output `Y = X·Wᵀ` (+bias),
`Y[oc] = clip((round + Σ_{k=0}^{63} X[k]·W[oc,k]) >> 6)` for `oc = 0..191`.

## 3.2 The spatial mapping

**One patch = one token.** A patch's **36 PEs = 36 output channels**. 192 outputs → the
patch runs **6 passes** of 36 channels. 40 tokens run in parallel on 40 of the 64 patches
(SIMD — same program, different data).

Within a pass, the 36 output channels map onto the **4 DSP lanes × 9 groups**:

```
   36 output channels of this pass
   └─ group 0: oc 0,1,2,3   ← the 4 DSP lanes
      group 1: oc 4,5,6,7
      ...
      group 8: oc 32,33,34,35
```

## 3.3 The operands: activation broadcast, weights per-lane

Every output channel multiplies the **same** input `X[k]`, but by its **own** weight
`W[oc,k]`. So:

- **A-word[k] = X[k] replicated ×4** — the activation is broadcast to all 4 lanes of a
  group (and it's the *same* for every group, since `X[k]` is shared → stored once).
- **B-word[g][k] = [W[4g,k], W[4g+1,k], W[4g+2,k], W[4g+3,k]]** — the four weights for
  group `g`'s output channels, at input channel `k`.

```python
_poke(rtl,0,0, AW + k,             _pack4([X[k]] * 4))                    # A[k] = X[k]×4
_poke(rtl,0,0, BW + k*NWORDS + g,  _pack4([W[4*g+l][k] for l in range(4)]))  # B[g][k]
```

## 3.4 The loop (per pass)

```
for g in 0..8:                         # 9 groups (outer)
    START                              #   P[0..3] = 32  (round bias)
    for k in 0..in_dim-1:              # 64 input channels (inner)
        MAC  A-word[k], B-word[g][k]   #   P[lane] += X[k] · W[4g+lane, k]
    SCALE_CLIP -> result word[g]       #   Y[4g..4g+3] = clip(P>>6), packed
```

After the inner loop, `P[lane] = 32 + Σ_k X[k]·W[4g+lane,k]`, and SCALE_CLIP produces
the four int8 outputs for the group. Nine groups → all 36 channels of the pass.

## 3.5 The addresses (why the strides are what they are)

The compact REPEAT (§2.4) makes the addresses fall out of two strides:

| loop | over | A operand (`operand`/`rs1`) | B operand + result (`dest`/`rs2`) |
|---|---|---|---|
| **L0** inner | input channel `k` | `AW + k` (**src-stride +1**) | `BW + k·9` (**dest-stride +NWORDS**) |
| **L1** outer | group `g` | `AW + k` (**src-stride 0** — X shared!) | `BW + k·9 + g`, `RES + g` (**dest-stride +1**) |

The **src-stride 0 on L1** is the lean trick: because the activation `X[k]` is identical
for every group, the whole layer needs only `in_dim` A-words (64), not `9·in_dim` — it
fits the 1024-deep patch BRAM.

## 3.6 A tiny worked example

Two input channels, one group (4 outputs). `X = [40, 30]`, weights
`W[0..3] = [50,60], [10,-20], [-30,40], [5,5]`:

```
A-word[0]=[40,40,40,40]  A-word[1]=[30,30,30,30]
B-word[0]=[50,10,-30,5]  B-word[1]=[60,-20,40,5]

START            P = [  32,   32,    32,   32]
MAC A0,B0        P = [2032,  432, -1168,  232]
MAC A1,B1        P = [3832, -168,    32,  382]
SCALE_CLIP       Y = clip(P>>6) = [59, -3, 0, 5]      # = clip((32 + ΣX·W)>>6) ✓
```

## 3.7 Historical QKV microbenchmark

Per QKV layer: `6 passes × 9 groups × 64 in-channels = 3,456 MAC cycles` (+ START/SCLIP/
EXPORT overhead). The bit-serial equivalent is `6 × 64 × ~192 = ~74k cycles` (each MAC is
a ~192-cycle shift-and-add). The older `hardware/fpga/hostsim/driver48/qkv_type2_poc.cpp` microbenchmark
reported the following modeled cycle totals; these are not current board
measurements and do not include complete-application transfer and host costs:

```
  bit-serial : 73,740 cycles
  Type-2     :  3,786 cycles
  speed-up   : 19.5×
```

Per-MAC it's ~21× (192 → 9 cycles); the layer is slightly less after loop/round/export
overhead. Historical standalone-unit lane sweeps do not describe a selectable
1/4/8-lane setting in the current integrated patch.

---

# Part 4 — How Type-1 and Type-2 interact

This is the crux of the hierarchical design: the bit-serial array (Type-1) and the DSP
units (Type-2) share **one memory** and hand data back and forth through the corner-turn.

## 4.1 One memory, time-shared — not two engines with two memories

Type-1 and Type-2 **never issue in the same cycle** (they are distinct instruction
types, decoded by the same sequencer), so they **time-share the exact same two BRAMs** —
no separate register file, no extra ports. The sidecar (§1.7) muxes the write port by
instruction type:

- a **Type-1** cycle writes `masked_write_data` (the ALU result) — the original path, verbatim;
- a **Type-2** cycle writes the scale_clip / corner-turn output.

The **read** ports are shared the same way: Type-1's `read_data_src1`/`read_data_src2`
*are* Type-2's A-word / B-word — the same two BRAM reads, just interpreted as packed
bytes instead of a bit-plane. This is precisely why adding Type-2 cost **zero new BRAM
ports** and left the Type-1 datapath **bit-identical** (proven by the Type-1 regression).

## 4.2 Explicit conversion between formats

Type-1 works in **bit-planes**; the DSP needs **packed bytes**. `IMPORT` and `EXPORT`
perform the dense on-array transpose; IMPORT.REPL supports replicated operands.
Software can also upload already packed data, so an IMPORT is not mandatory
for every operand:

```
   Type-1 bit-planes  ──IMPORT──►  packed words  ──► (DSP: START/MAC/SCALE_CLIP)
                                                                    │
   Type-1 bit-planes  ◄──EXPORT──  packed words  ◄──────── result ─┘
```

`IMPORT` reads 8 plane addresses → transpose → writes 9 packed addresses (17 cycles);
`EXPORT` is the reverse. A **boundary** here means a *Type-1 ↔ Type-2 transition* — a
point where the engine (and so the format) changes: the **entry** boundary (`IMPORT` the
operands, once, before the MAC loop) and the **exit** boundary (`EXPORT` the results,
once, after it). In between, the `9 groups × in_dim` MACs run entirely on already-packed
data — **no corner-turn per MAC**. So the transpose is paid ~twice per linear layer and
amortized to ~nothing (0.7 % — see §3.7). (Weights can skip even the entry `IMPORT` if
the host DMAs them pre-packed.)

## 4.3 A layer's data flow, end to end

A transformer block interleaves both engines. One linear layer, surrounded by bit-serial
work, looks like this:

```
 Type-1 (bit-serial) ─►  LayerNorm → X            (bit-planes, e.g. @ resid)
                              │  IMPORT X          (bit-planes → packed)
                              ▼
 Type-2 (DSP)        ─►  START → MAC×in_dim → SCALE_CLIP → Y   (packed @ RES)
   weights: packed, resident │  EXPORT Y          (packed → bit-planes)
                              ▼
 Type-1 (bit-serial) ─►  + bias → GELU → next layer   (bit-planes)
```

The **non-linear pieces** (LayerNorm, softmax, GELU, residual adds) stay bit-serial —
they aren't MAC-bound — so a block is a **Type-1 → Type-2 → Type-1 sandwich**, with two
corner-turns bracketing each linear layer. (Softmax's exp/divide is even offloaded to the
ARM; see the cycle-breakdown notes.)

## 4.4 The memory map inside a patch

The program carves the patch's 1024 addresses into regions and tracks each one's
**format + location** — bit-plane vs packed — so it knows when a corner-turn is needed:

```
  addr 0 …        Type-1 scratch (bit-planes): resid, temp, sign/abs scratch, …
  … AW  …         Type-2 packed activations   (in_dim words;  A-word[k] = X[k]×4)
  … BW  …         Type-2 packed weights        (9·in_dim words, resident for the layer)
  … RES …         Type-2 packed results        (9 words)
  … out-planes …  EXPORT target (bit-planes)   — where Type-1 picks the result back up
```

It emits `IMPORT` only where a value must cross bit-plane → packed, and `EXPORT` only on
the way back. Nothing else changes the format, and Type-1 and Type-2 addresses simply
coexist in the one shared memory.

## 4.5 Why it's built this way

- **Share the BRAM, don't add a register file.** A dedicated Type-2 store would burn
  FF/LUT and duplicate memory; instead Type-2 data lives in the existing BRAM and reuses
  its two read ports and its write port. (Packed is ~12 % more addresses than bit-planes
  for the same values, but it avoids a whole second memory — and BRAM, at 93 %, is spent
  on capacity, not a new structure.)
- **Corner-turn at the boundary, not per op.** Because weights/activations stay resident
  in packed form, the transpose is paid once per layer, dwarfed by the MACs it enables.
- **Time-share, don't co-issue.** The ISA serializes Type-1 and Type-2, so a single write
  mux plus the shared reads is the *entire* integration — which is why Type-1 behaviour
  is untouched.

---

## Where it lives in the code

| Concern | File |
|---|---|
| DSP MAC unit | `hardware/rtl/type2_unit.sv` |
| scale-clip (saturate) | `hardware/rtl/type2_scale_clip.sv` |
| corner-turn transpose | `hardware/rtl/type2_corner_turn.sv` |
| the shared patch BRAM (Cereals v1: one double-pumped BRAM) | `hardware/rtl/psmem_dp.sv` (48 × 48 release: mirrored `memory_block2.sv`) |
| the sidecar (taps + write mux + staging) | `hardware/rtl/patch_1b.sv` (48 × 48 release: `patch_2b.sv`) |
| sequencer `3'b111` decode | `hardware/rtl/sequencer.sv` (search `3'b111`) |
| op encoding | `simulation/sim/simulator_ir.py` (`Type2Op`, `encode_rtl`) |
| golden model | `simulation/sim/functional_cpu_simulator_grid.py` (`execute_type2`) |
| usage / tests | `tests/rtl/type2_grid_test.py`, `tests/rtl/type2_test.py` |
| QKV cycle PoC | `hardware/fpga/hostsim/driver48/qkv_type2_poc.cpp` |
