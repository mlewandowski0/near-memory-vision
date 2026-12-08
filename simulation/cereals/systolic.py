"""Experimental, fully streamed SYS GEMM adapter for the fixed 48x48 fabric.

This baseline packs raw patch words on the CPU: eight successive words are
carried in the eight bit positions of each stream byte. No debug memory writes,
abstract Type-2 storage, or unmodelled IMPORT/EXPORT operations are used.
Command cycles are modeled; Linux/CPU time remains unmeasured at 200 MHz.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import struct

import numpy as np

from sim.simulator_ir import Type2Op
from .config import FabricConfig, SocConfig
from .program import Kernel, KernelBuilder
from .soc import SocReport, SocSimulator


def _matrix(x, name):
    x = np.asarray(x)
    if x.ndim != 2 or 0 in x.shape or x.dtype.kind not in 'iu':
        raise ValueError(f'{name} must be a nonempty integer matrix')
    if np.any(x < -128) or np.any(x > 127):
        raise ValueError(f'{name} must contain signed int8 values')
    return x.astype(np.int64)


def reference_gemm(a, b):
    """Independent integer GEMM, signed 24-bit wrap, then seeded >>6/int8 clip."""
    a, b = _matrix(a, 'A'), _matrix(b, 'B')
    if a.shape[1] != b.shape[0]:
        raise ValueError('A and B contraction dimensions differ')
    acc = a @ b + 32
    acc = (acc + (1 << 23)) % (1 << 24) - (1 << 23)
    return np.clip(acc >> 6, -128, 127).astype(np.int8)


def pack_planes(words):
    """[8 temporal planes,8 patch rows,8 patch columns] raw words -> uint8 frame."""
    words = np.asarray(words, dtype=np.uint64)
    if words.shape != (8, 8, 8) or np.any(words >= (1 << 36)):
        raise ValueError('expected eight 8x8 planes of 36-bit patch words')
    pixels = np.zeros((8, 8, 36), dtype=np.uint8)
    shifts = np.arange(36, dtype=np.uint64)
    for bit in range(8):
        pixels |= (((words[bit, :, :, None] >> shifts) & 1) << bit).astype(np.uint8)
    return pixels.reshape(8, 8, 6, 6).transpose(0, 2, 1, 3).reshape(48, 48)


def unpack_planes(frame):
    frame = np.asarray(frame)
    if frame.shape != (48, 48) or frame.dtype != np.uint8:
        raise ValueError('expected a 48x48 uint8 capture frame')
    pixels = frame.reshape(8, 6, 8, 6).transpose(0, 2, 1, 3).reshape(8, 8, 36)
    weights = np.left_shift(np.uint64(1), np.arange(36, dtype=np.uint64))
    return np.stack([((pixels >> bit) & 1).astype(np.uint64) @ weights for bit in range(8)])


@dataclass(frozen=True)
class GemmStage:
    phase: str
    kernel: Kernel
    frame: np.ndarray | None = None
    outputs: tuple[tuple[int, int], ...] = ()  # matrix tile origins, one per capture bit


@dataclass(frozen=True)
class GemmPlan:
    shape: tuple[int, int, int]  # M,N,K
    transport: str
    stages: tuple[GemmStage, ...]
    batches: tuple[dict, ...]

    def expected_frame(self, stage, reference):
        words = np.zeros((8, 8, 8), dtype=np.uint64)
        for bit, (m0, n0) in enumerate(stage.outputs):
            tile = np.zeros((16, 16), dtype=np.int64)
            chunk = reference[m0:m0+16, n0:n0+16]
            tile[:chunk.shape[0], :chunk.shape[1]] = chunk
            for r in range(8):
                for c in range(8):
                    for lane in range(4):
                        words[bit, r, c] |= np.uint64((int(tile[2*r+lane//2, 2*c+lane%2]) & 255) << (lane*8))
        return pack_planes(words)

    def decode(self, frames):
        output = np.zeros(self.shape[:2], dtype=np.int8)
        captures = [s for s in self.stages if s.outputs]
        if len(frames) != len(captures):
            raise ValueError('wrong number of capture frames')
        for stage, frame in zip(captures, frames):
            words = unpack_planes(frame)
            for bit, (m0, n0) in enumerate(stage.outputs):
                for r in range(8):
                    for c in range(8):
                        for lane in range(4):
                            y, x = m0+2*r+lane//2, n0+2*c+lane%2
                            v = (int(words[bit,r,c]) >> (lane*8)) & 255
                            if y < output.shape[0] and x < output.shape[1]:
                                output[y,x] = v if v < 128 else v-256
        return output


def plan_gemm(a, b, *, transport='edge'):
    """Plan scratch-aware M/N batches; K is temporal, not chunked/quantized.

    ``full``: ordinary full frames and LDG for both edges.
    ``edge``: A uses full frames + LDG.TILE burst of west column; B uses
    row-replicated 288-byte tile frames + ordinary LDG across all columns.
    Replicas overwrite otherwise-unused locations at the same staging addresses.
    """
    a, b = _matrix(a, 'A'), _matrix(b, 'B')
    if a.shape[1] != b.shape[0]:
        raise ValueError('A and B contraction dimensions differ')
    if transport not in ('full', 'edge'):
        raise ValueError('transport must be full or edge')
    m, k = a.shape
    n = b.shape[1]
    mt, nt = (m+15)//16, (n+15)//16
    span = ((k+9+7)//8)*8  # includes skew, prefill and last unused address read
    def need(tm, tn):
        return (tm+tn)*span + ((tm*tn+7)//8)*8
    choices = [(tm*tn, -(tm+tn), tm, tn)
               for tm in range(1, min(mt, 999//span)+1)
               for tn in range(1, min(nt, 999//span)+1) if need(tm,tn) <= 999]
    if not choices:
        raise ValueError(f'K={k} cannot fit both padded edge buffers and results below reserved plane 999; K blocking is not implemented')
    _, _, tm_max, tn_max = max(choices)
    stages, batches = [], []
    for mi in range(0, mt, tm_max):
        for ni in range(0, nt, tn_max):
            tm, tn = min(tm_max, mt-mi), min(tn_max, nt-ni)
            count, cspan = tm*tn, ((tm*tn+7)//8)*8
            batch_id = len(batches)
            def builder(suffix):
                kb = KernelBuilder(f'sys_b{batch_id}_{suffix}')
                aa = kb.reg('a_edge_words', tm*span)
                bb = kb.reg('b_edge_words', tn*span)
                cc = kb.reg('c_packed_words', cspan)
                kb.setp()
                return kb, aa, bb, cc
            for edge, tiles in [('a',tm), ('b',tn)]:
                for tile in range(tiles):
                    pairs = np.zeros((span,8), dtype=np.uint64)
                    for p in range(8):
                        for t in range(span):
                            z = t-1-p if edge == 'a' else t-1
                            if 0 <= z < k:
                                for lane in range(2):
                                    index = 16*((mi if edge == 'a' else ni)+tile)+2*p+lane
                                    val = (a[index,z] if index < m else 0) if edge == 'a' else (b[z,index] if index < n else 0)
                                    pairs[t,p] |= np.uint64((int(val)&255) << (8*lane))
                    for t in range(0,span,8):
                        words = np.zeros((8,8,8),dtype=np.uint64)
                        if edge == 'a': words[:,:,0] = pairs[t:t+8]
                        else: words[:,0,:] = pairs[t:t+8]
                        frame = pack_planes(words)
                        kb, aa, bb, _ = builder(f'load_{edge}{tile}_{t}')
                        dst = (aa if edge == 'a' else bb).view(tile*span+t,8)
                        if transport == 'edge' and edge == 'a':
                            kb.load_tile(dst,0,burst=True)
                        else:
                            kb.load_u8(dst)
                        if transport == 'edge' and edge == 'b': frame = frame[:6].copy()
                        stages.append(GemmStage('stage_'+edge,kb.build(),frame))
            kb, aa, bb, cc = builder('compute')
            if cspan > count: kb.movi(cc.view(count,cspan-count),0)
            coords = []
            for ti in range(tm):
                for tj in range(tn):
                    kb.type2(Type2Op.SYS_INIT,rs1=aa.view(ti*span,1),rs2=bb.view(tj*span,1))
                    with kb.repeat(k+8,destination_stride=1,source_stride=1):
                        kb.type2(Type2Op.SYS_STEP,rs1=aa.view(ti*span+1,1),rs2=bb.view(tj*span+1,1))
                    kb.type2(Type2Op.SCALE_CLIP,rd=cc.view(len(coords),1))
                    coords.append((16*(mi+ti),16*(ni+tj)))
            stages.append(GemmStage('compute',kb.build()))
            for i in range(0,count,8):
                kb, _, _, cc = builder(f'capture_{i}')
                kb.store_u8(cc.view(i,8))
                stages.append(GemmStage('capture',kb.build(),outputs=tuple(coords[i:i+8])))
            batches.append(dict(m_tile=mi,n_tile=ni,m_tiles=tm,n_tiles=tn,
                                stage_span=span,a_base=0,b_base=tm*span,
                                c_base=(tm+tn)*span,scratch_stop=need(tm,tn)))
    return GemmPlan((m,n,k),transport,tuple(stages),tuple(batches))


@dataclass(frozen=True)
class GemmResult:
    plan: GemmPlan
    output: np.ndarray
    reference: np.ndarray
    report: SocReport
    phase_cycles: dict[str,int]

    def summary(self):
        events = self.report.events
        return dict(shape=self.plan.shape,transport=self.plan.transport,
                    correct=bool(np.array_equal(self.output,self.reference)),
                    command_cycles_by_phase=self.phase_cycles,
                    command_cycles=sum(self.phase_cycles.values()),
                    input_bytes=sum(e.bytes or 0 for e in events if e.kind=='transfer_in'),
                    output_bytes=sum(e.bytes or 0 for e in events if e.kind=='transfer_out'),
                    batches=self.plan.batches,complete_timing=self.report.complete_timing,
                    timing_scope='modeled command cycles; CPU/control/DMA wall time not measured',
                    useful_macs=int(np.prod(self.plan.shape)))


def run_gemm(a, b, *, transport='edge', config=None):
    config = config or FabricConfig.release_20260930()
    if (config.patch_size,config.patches_per_side,config.type2_lanes_per_patch,config.scratch_bits) != (6,8,4,1024):
        raise ValueError('this diagnostic adapter targets only the 6/8/4/1024 geometry')
    if transport == 'edge' and not config.ldg_tile_burst:
        raise ValueError('edge transport requires LDG.TILE burst')
    soc = SocSimulator(SocConfig(fabric=config),trace=False)
    plan = soc.cpu('host packing and scratch-aware plan',plan_gemm,a,b,transport=transport)
    reference = reference_gemm(a,b)  # correctness oracle is outside the timed workload
    frames, phases = [], {}
    for stage in plan.stages:
        if stage.frame is not None: soc.send(stage.frame,name=stage.kernel.name)
        run = soc.run(stage.kernel,name=stage.phase)
        phases[stage.phase] = phases.get(stage.phase,0)+run.cycles
        if stage.outputs:
            frame = soc.receive(name=stage.kernel.name)
            np.testing.assert_array_equal(frame,plan.expected_frame(stage,reference))
            frames.append(frame)
    output = soc.cpu('host packed-result unpacking',plan.decode,frames)
    np.testing.assert_array_equal(output,reference)
    return GemmResult(plan,output,reference,soc.report(),phases)


def export_gemm(result, directory):
    """Export raw/deployed words, real stream frames and whole-frame goldens.

    The companion native runner consumes plan.txt. It benchmarks offline-packed
    data and must not claim CPU packing is included. Refuse nonempty destinations.
    """
    from .timing import apply_driver_transform
    target = Path(directory)
    target.mkdir(parents=True,exist_ok=True)
    if any(target.iterdir()): raise FileExistsError(f'export directory is not empty: {target}')
    cfg = result.report.config.fabric
    actions, hashes, vectors = [], {}, []
    def write(name,data):
        (target/name).write_bytes(data)
        hashes[name] = hashlib.sha256(data).hexdigest()
    for i,stage in enumerate(result.plan.stages):
        name = f'{i:04d}'
        words = stage.kernel.rtl_words(cfg)
        deployed,_ = apply_driver_transform(words,cfg)
        actual = [item.word for item in deployed]
        write(name+'.bin',struct.pack('<'+'I'*len(actual),*actual))
        write(name+'.source.bin',struct.pack('<'+'I'*len(words),*words))
        write(name+'.listing.txt',(stage.kernel.listing()+'\n').encode())
        input_name,output_name = '-', '-'
        if stage.frame is not None:
            input_name = name+'.input.raw'; write(input_name,stage.frame.tobytes())
        if stage.outputs:
            output_name = name+'.expected.raw'
            write(output_name,result.plan.expected_frame(stage,result.reference).tobytes())
        actions.append(f'{stage.phase} {name}.bin {input_name} {output_name}')
        vectors.append(dict(name=stage.kernel.name,sim_cycles=stage.kernel.timing(cfg).command_cycles,words=actual))
    write('plan.txt',('\n'.join(actions)+'\n').encode())
    write('timing-vectors.jsonl',(''.join(json.dumps(v)+'\n' for v in vectors)).encode())
    write('output.int8.raw',result.output.tobytes())
    root = Path(__file__).resolve().parents[2]
    sources = ['simulation/cereals/systolic.py','simulation/cereals/timing.py',
               'simulation/sim/functional_cpu_simulator_grid.py',
               'hardware/rtl/sequencer.sv','hardware/rtl/patch_2b.sv',
               'hardware/rtl/small_unit_grid.sv','hardware/rtl/systolic_operand.sv',
               'hardware/rtl/memory_block2.sv','hardware/fpga/linux/systolic_bench.cpp']
    # RTL sources are hashed when the checkout has them; this release ships without the RTL.
    source_hashes = {p:hashlib.sha256((root/p).read_bytes()).hexdigest() for p in sources if (root/p).is_file()}
    manifest = dict(format=1,summary=result.summary(),fabric=cfg.to_dict(),sha256=hashes,
                    source_sha256=source_hashes,
                    native_boundary='offline-packed input to verified packed output; CPU packing/unpacking excluded',
                    firmware_sha256=None,board_measured=False)
    (target/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    (target/'SHA256SUMS').write_text(''.join(f'{digest}  {name}\n' for name,digest in hashes.items()))
    result.report.write_json(target/'soc-report.json')
    return target
