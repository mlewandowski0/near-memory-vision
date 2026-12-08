"""Systolic GEMM golden model: both dataflows bit-exact, OS wins the encoder, the packed operand
path beats the bit-serial-NEWS alternative, and the SYS.* schedule is MAC-bound + complete."""
import numpy as np
import pytest

from sim.systolic_gemm import (cost, gemm_output_stationary, gemm_ref, gemm_weight_stationary)

SHAPES = [(16, 16, 16), (40, 192, 64), (100, 130, 96), (129, 65, 200), (64, 64, 512)]


@pytest.mark.parametrize("M,N,K", SHAPES)
def test_dataflows_bit_exact(M, N, K):
    rng = np.random.default_rng(M + N + K)
    A = rng.integers(-16, 16, size=(M, K)); B = rng.integers(-16, 16, size=(K, N))
    ref = gemm_ref(A, B)
    assert np.array_equal(gemm_output_stationary(A, B), ref)     # 2x2 C sub-tiles resident, K temporal
    assert np.array_equal(gemm_weight_stationary(A, B), ref)     # weights resident, partials wrap


def test_output_stationary_wins_the_encoder():
    """M=40 tokens < K -> C-reuse beats weight-reuse (WS pays the cross-K-tile wrap), so OS wins."""
    for N, K in [(192, 64), (128, 64), (64, 128)]:
        assert cost(40, N, K, "OS")["cycles"] < cost(40, N, K, "WS")["cycles"]


def test_packed_path_beats_bitserial_news():
    """The dedicated 1-cyc/hop packed operand path (what systolic_unit.sv builds) is far faster than
    flowing operands on the 8-cyc bit-serial NEWS network -> justifies the ~48 FF/patch."""
    for M, N, K in [(40, 192, 64), (192, 192, 192)]:
        packed = cost(M, N, K, "OS")["cycles"]
        news   = cost(M, N, K, "OS", bitserial=True)["cycles"]
        assert news > 5 * packed


def test_requantise_matches_scale_clip_semantics():
    """`requantise` must reproduce rtl/type2_scale_clip.sv exactly: arithmetic shift, then clamp.

    Boundary cases are the point — the RTL takes a wire window when the value fits in a
    (SHIFT+OUTW)-bit signed number and clamps by sign otherwise, so the interesting inputs are the
    ones straddling that window.
    """
    from sim.systolic_gemm import SHIFT, requantise
    hi_in = 127 << SHIFT                       # largest acc that still maps inside int8
    lo_in = -128 << SHIFT
    cases = {
        0: 0, 63: 0, 64: 1, -1: -1, -64: -1, -65: -2,   # >> is arithmetic (floor), not truncate-toward-0
        hi_in: 127, hi_in + (1 << SHIFT): 127,          # clamp high
        lo_in: -128, lo_in - (1 << SHIFT): -128,        # clamp low
        (1 << 40): 127, -(1 << 40): -128,               # far out of range, both signs
    }
    got = requantise(np.array(list(cases), dtype=object))
    assert list(got) == list(cases.values()), dict(zip(cases, got))


def test_round_seed_rounds_instead_of_truncating():
    """Seeding 2^(SHIFT-1) turns the floor-shift into round-to-nearest — the round-in-DSP contract.

    Without the seed the drain is a systematic floor(), biased negative; this pins that difference so
    a regression in the seeding shows up as a test failure rather than a 1-LSB drift on hardware.
    """
    from sim.systolic_gemm import SHIFT, gemm_requantised, requantise, round_seed
    half = 1 << (SHIFT - 1)          # 32 = exactly half an output LSB (1 LSB = 1<<SHIFT = 64)
    # `requantise` never adds the bias itself — it mirrors type2_scale_clip, which has no adder.
    # An accumulator sitting at half an LSB therefore FLOORS to 0 unseeded, and ROUNDS to 1 seeded.
    assert requantise(np.array([half], dtype=object))[0] == 0                 # SYS.INIT seed = 0
    assert requantise(np.array([half + round_seed()], dtype=object))[0] == 1  # SYS.INIT seed = round

    rng = np.random.default_rng(3)
    A = rng.integers(-32, 33, size=(16, 9)); B = rng.integers(-32, 33, size=(9, 16))
    exact = gemm_ref(A, B)
    rounded = gemm_requantised(A, B)
    truncated = requantise(exact)                       # what you get if SYS.INIT seeds 0
    assert np.array_equal(rounded, requantise(exact + round_seed()))
    assert (rounded >= truncated).all(), "rounding must never fall below truncation"
    assert not np.array_equal(rounded, truncated), "test data too coarse to show the round/floor gap"


def test_operand_supply_is_reported_and_nontrivial():
    """The utilisation claims are conditional on edge bandwidth — make that number explicit.

    This does not assert the machine can meet it (only L3/L4 can); it pins what MUST be met, so the
    precondition cannot quietly disappear from the model.
    """
    from sim.systolic_gemm import PA, SUBTILE, operand_supply
    s = operand_supply(freq_mhz=200.0)
    assert s["bytes_per_cycle"] == 4 * PA                    # 2 B per packed pair, PA rows + PA cols
    assert s["operands_per_cycle"] == 2 * PA * SUBTILE       # 32 int8 values/cycle at PA=8
    assert s["gb_per_s"] > 5.0                               # ~6.4 GB/s at 200 MHz — not free


def _tile_operands(K, seed, lo=-128, hi=128):
    from sim.systolic_gemm import TILE
    rng = np.random.default_rng(seed)
    return (rng.integers(lo, hi, size=(TILE, K)), rng.integers(lo, hi, size=(K, TILE)))


# ---- edge feeding (claim C8): the staging layout is the skew, so it is where the bugs will be ----

@pytest.mark.parametrize("K", [1, 2, 7, 14, 15, 16, 33, 64])
def test_edge_fed_tile_matches_reference_gemm(K):
    """The cycle-accurate edge-fed array reproduces A@B exactly, for K straddling the skew depth.

    2*(PA-1) = 14 is the wavefront depth; K below/at/above it exercises tiles where the wavefront
    never fully fills, exactly fills, and steadily streams. A skew off by one word still produces
    plausible partial sums, so equality against the plain GEMM is the only useful assertion.
    """
    from sim.systolic_gemm import gemm_ref, round_seed, simulate_tile
    A, B = _tile_operands(K, seed=K)
    assert np.array_equal(simulate_tile(A, B) - round_seed(), gemm_ref(A, B))


def test_edge_fed_tile_requantises_like_the_deployed_path():
    """Seed -> accumulate -> SCALE_CLIP through the cycle-accurate model equals `gemm_requantised`,
    i.e. the drain rounds rather than floors (the round-in-DSP contract, claim C5)."""
    from sim.systolic_gemm import gemm_requantised, requantise, simulate_tile
    A, B = _tile_operands(64, seed=11, lo=-8, hi=8)      # keep the product inside int8 after >>6
    assert np.array_equal(requantise(simulate_tile(A, B)), gemm_requantised(A, B))


def test_staging_layout_is_asymmetric_because_the_instruction_bus_is_column_skewed():
    """Pin the layout: A is skewed one word per ROW, B is not skewed at all.

    The asymmetry is the whole point and looks like a bug to anyone expecting the textbook triangular
    wavefront. rtl/small_unit_grid.sv registers the micro-instruction between COLUMNS only, so A rides
    east in phase with the instruction (no column skew needed) while B crosses rows that are all in
    phase (its own hop supplies the row skew). Index 0 is the prefill zero the SYS.INIT flush reads.
    """
    from sim.systolic_gemm import PA, SUBTILE, stage_edges, stage_len
    K = 20
    A, B = _tile_operands(K, seed=5)
    a_stage, b_stage = stage_edges(A, B)
    assert a_stage.shape == (PA, stage_len(K), SUBTILE)
    assert not a_stage[:, 0].any() and not b_stage[:, 0].any(), "index 0 must be the prefill zero"
    for p in range(PA):
        for k in range(K):
            assert np.array_equal(a_stage[p, k + 1 + p], A[SUBTILE * p:SUBTILE * p + SUBTILE, k])
            assert np.array_equal(b_stage[p, k + 1], B[k, SUBTILE * p:SUBTILE * p + SUBTILE])
        assert not a_stage[p, :1 + p].any(), "no A before this row's wavefront arrives"
        assert not a_stage[p, K + 1 + p:].any(), "no A after it passes"
        assert not b_stage[p, K + 1:].any(), "B is identical in every column — no column skew"


def test_flush_neutralises_stale_operands():
    """One SYS.INIT must clean up after ANY previous kernel, for adversarial junk in every register.

    This is the test that earns the single-init optimisation. The zero padding in `stage_edges` is
    load-bearing: row pi's A only turns non-zero once row pi's B is already tile-valid, so every stale
    B is multiplied by a zero A. Destroying the padding must therefore corrupt the result — asserted
    below, because a "padding is just padding" cleanup would otherwise silently break the machine.
    """
    import sim.systolic_gemm as sg
    rng = np.random.default_rng(1)
    junk = (rng.integers(-128, 128, size=(sg.PA, sg.PA, sg.SUBTILE)),
            rng.integers(-128, 128, size=(sg.PA, sg.PA, sg.SUBTILE)))
    for K in (1, 7, 16, 64):
        A, B = _tile_operands(K, seed=100 + K)
        got = sg.simulate_tile(A, B, junk=junk) - sg.round_seed()
        assert np.array_equal(got, sg.gemm_ref(A, B)), f"stale operands leaked into C at K={K}"

    A, B = _tile_operands(16, seed=7)
    real = sg.stage_edges
    try:                                        # same tile, zero padding replaced by 1s
        sg.stage_edges = lambda a, b: (lambda t: (np.where(t[0] == 0, 1, t[0]), t[1]))(real(a, b))
        wrong = sg.simulate_tile(A, B, junk=junk) - sg.round_seed()
    finally:
        sg.stage_edges = real
    assert not np.array_equal(wrong, sg.gemm_ref(A, B)), "zero padding is load-bearing, not decorative"


def test_tile_cost_accounts_for_flush_and_skew():
    from sim.systolic_gemm import BITS, NINIT, PA, cost, n_steps
    assert n_steps(16) == 16 + PA                       # K + row skew only (A rides with the instruction)
    assert cost(16, 16, 16, "OS")["cycles"] == NINIT + n_steps(16) + (BITS + 1)


def test_pack_pair_is_twos_complement_16_bit():
    """The tap reads read_data_src*[15:0]; negatives must land as int8 two's complement in the two
    byte lanes, or the DSP sign-extends garbage."""
    from sim.systolic_gemm import pack_pair
    assert pack_pair(0, 0) == 0x0000
    assert pack_pair(1, 2) == 0x0201
    assert pack_pair(-1, -1) == 0xFFFF
    assert pack_pair(-128, 127) == 0x7F80


def test_gemm_schedule_is_mac_bound_and_complete():
    """The SYS.* schedule emits one INIT + K-step-REPEAT + DRAIN per 16x16 output tile, tracks the OS
    cost model, and a full-array GEMM is MAC-bound (util > 60%, no partial-tile padding waste)."""
    from sim.systolic_gemm import TILE, _ceil, cost, gemm_schedule
    for M, N, K in [(40, 192, 64), (192, 192, 192), (100, 130, 96)]:
        ops, cyc, util = gemm_schedule(M, N, K)
        tiles = _ceil(M, TILE) * _ceil(N, TILE)
        assert sum(1 for o in ops if o[0] == "SYS.INIT") == tiles      # one INIT per output tile
        assert sum(1 for o in ops if o[0] == "SYS.DRAIN") == tiles     # one DRAIN per output tile
        assert 0 < util <= 1.0
        assert abs(cyc - cost(M, N, K, "OS")["cycles"]) <= tiles       # schedule tracks the cost model
    assert gemm_schedule(192, 192, 192)[2] > 0.6                       # MAC-bound, not streaming-bound


# ---- multi-tile codegen + the staging cost model (L4) ----

@pytest.mark.parametrize("M,N,K", [(32, 32, 12), (20, 24, 9), (16, 16, 5), (40, 64, 16)])
def test_gemm_kernel_covers_every_tile_exactly_once(M, N, K):
    """The codegen must emit one INIT/step-loop/DRAIN per output tile, with distinct result
    addresses and staging that stays inside the 1000-word scratchpad."""
    from sim.systolic_gemm import SCRATCH_WORDS, TILE, _ceil, gemm_kernel, stage_len
    rng = np.random.default_rng(M + N + K)
    A = rng.integers(-8, 8, size=(M, K)); B = rng.integers(-8, 8, size=(K, N))
    k = gemm_kernel(A, B)

    tm, tn = _ceil(M, TILE), _ceil(N, TILE)
    assert k["tiles"] == (tm, tn)
    assert len(k["c_addr"]) == tm * tn
    assert len(set(k["c_addr"].values())) == tm * tn, "tiles must not share a result address"
    assert len(k["program"]) == 5 * tm * tn, "4 ops + 1 stride word per tile"
    assert k["scratch_words"] <= SCRATCH_WORDS
    for p in range(8):                                    # one contiguous buffer per tile per edge patch
        assert len(k["a_words"][p]) == tm * stage_len(K)
        assert len(k["b_words"][p]) == tn * stage_len(K)


def test_gemm_kernel_refuses_to_overflow_the_scratchpad():
    """QKV does not fit in one kernel (1131 words) and must SAY so rather than silently truncate --
    a silent overflow would corrupt whichever region got written last."""
    from sim.systolic_gemm import gemm_kernel, gemm_kernels
    rng = np.random.default_rng(0)
    A = rng.integers(-8, 8, size=(40, 64)); B = rng.integers(-8, 8, size=(64, 192))
    with pytest.raises(ValueError, match="scratchpad words"):
        gemm_kernel(A, B)
    ks = gemm_kernels(A, B)                                # ... and the splitter handles it
    assert len(ks) > 1
    assert sum(k["tiles"][1] for k in ks) == 12            # every N-tile covered exactly once
    for k in ks:
        assert k["scratch_words"] <= 1000


def test_staging_dominates_small_m_and_amortises_on_large_gemm():
    """Pin the L4 conclusion so it cannot quietly drift: staging is the majority of runtime at
    encoder shapes and a minority at large-GEMM shapes. This is the number that decides what the
    systolic mode is FOR, so it deserves a regression test rather than a note in a doc."""
    from sim.systolic_gemm import gemm_total
    enc = gemm_total(40, 192, 64)
    big = gemm_total(768, 768, 768)
    assert enc["staging_cycles"] > enc["compute_cycles"], "encoder shapes are staging-bound"
    assert enc["dsp_util_end_to_end"] < 0.40
    assert big["staging_cycles"] < 0.15 * big["total_cycles"], "large GEMM amortises staging"
    assert big["dsp_util_end_to_end"] > 0.85


def test_systolic_does_not_beat_type2_on_the_encoder():
    """The honest negative result, asserted. If a future change makes systolic genuinely win here,
    this test fails and the claim in research/archive/development_notes/systolic_verification_plan.md must be revisited."""
    from sim.systolic_gemm import gemm_total, type2_layer_cost
    sys_total = sum(gemm_total(40, o, i)["total_cycles"]
                    for o, i in [(192, 64), (64, 64), (128, 64), (64, 128)])
    t2_total = sum(type2_layer_cost(o, i)["total_cycles"]
                   for o, i in [(192, 64), (64, 64), (128, 64), (64, 128)])
    assert 0.9 < t2_total / sys_total < 1.15, (
        f"systolic {sys_total} vs Type-2 {t2_total}: the modelled parity has changed")
