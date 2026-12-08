from dataclasses import replace
import json
import numpy as np
import pytest
from cereals import FabricConfig
from cereals.systolic import (export_gemm,pack_planes,unpack_planes,plan_gemm,
                              reference_gemm,run_gemm)


@pytest.mark.parametrize('transport',['full','edge'])
@pytest.mark.parametrize('shape',[(1,3,1),(16,16,8),(17,19,9),(16,16,64)])
def test_real_stream_boundary(shape,transport):
    m,n,k = shape
    rng = np.random.default_rng(k)
    a = rng.integers(-8,9,(m,k)); b = rng.integers(-8,9,(k,n))
    cfg = replace(FabricConfig(),clock_hz=200e6,issue_register=True)
    result = run_gemm(a,b,transport=transport,config=cfg)
    np.testing.assert_array_equal(result.output,reference_gemm(a,b))
    assert not result.report.complete_timing
    assert result.summary()['input_bytes'] > 0
    assert result.phase_cycles['compute'] > 0


def test_plane_transpose_round_trip():
    words = np.random.default_rng(7).integers(0,1<<36,(8,8,8),dtype=np.uint64)
    np.testing.assert_array_equal(unpack_planes(pack_planes(words)),words)


def test_reference_wrap_and_rounding():
    a = np.full((1,512),-128); b = np.full((512,1),-128)
    assert reference_gemm(a,b)[0,0] == -128  # overflow, not positive saturation
    assert reference_gemm([[4]],[[8]])[0,0] == 1
    assert reference_gemm([[-4]],[[8]])[0,0] == 0


def test_qkv_scratch_split():
    plan = plan_gemm(np.zeros((40,64),int),np.zeros((64,192),int))
    assert len(plan.batches) > 1
    assert all(batch['scratch_stop'] <= 999 for batch in plan.batches)
    coords = [xy for stage in plan.stages for xy in stage.outputs]
    assert len(coords) == len(set(coords)) == 36


def test_multitile_repeat_prefetch_calibration():
    plan = plan_gemm(np.zeros((17,9),int),np.zeros((9,19),int))
    compute = next(s.kernel for s in plan.stages if s.phase == 'compute')
    # 91 measured on the io-boost RTL (credit-based fetch queue); 108 before it.
    assert compute.timing(replace(FabricConfig(),issue_register=True)).command_cycles == 91


def test_edge_transport_savings():
    a,b = np.ones((16,8),int),np.ones((8,16),int)
    full,edge = [run_gemm(a,b,transport=t) for t in ('full','edge')]
    assert edge.summary()['input_bytes']*16 == full.summary()['input_bytes']*9
    assert edge.phase_cycles['stage_a'] < full.phase_cycles['stage_a']
    assert edge.phase_cycles['compute'] == full.phase_cycles['compute']


def test_export_and_validation(tmp_path):
    result = run_gemm(np.ones((2,1),int),np.ones((1,3),int))
    export_gemm(result,tmp_path)
    manifest = json.loads((tmp_path/'manifest.json').read_text())
    assert manifest['board_measured'] is False
    assert (tmp_path/'plan.txt').read_text().count('\n') == len(result.plan.stages)
    with pytest.raises(FileExistsError): export_gemm(result,tmp_path)
    with pytest.raises(ValueError): plan_gemm([[128]],[[0]])
    with pytest.raises(ValueError): plan_gemm([[1]],[[1],[2]])
    with pytest.raises(ValueError): plan_gemm(np.zeros((1,512),int),np.zeros((512,1),int))
