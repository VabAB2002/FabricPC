"""Tests for the analytic compute count: how many matrix multiplies one
weight update costs under each algorithm.

SFR-042 (report the theoretical matrix-multiply FLOP count) is covered by
test_flops_count_every_weight_matrix_times_the_batch (a Linear edge costs
2 * batch * fan_in * fan_out) and by the conv tests:
test_fused_conv_pool_nodes_count_the_conv_before_pooling,
test_plain_and_lean_resnet18_count_the_same_flops and
test_fused_pool_on_an_odd_map_counts_the_real_conv_size. That a trial reports
the count is tested in the runner tests.
"""

import pytest

from fabricpc.bench.run.compute import count_compute
from fabricpc.bench.definitions.registry import ROWS

# The MNIST MLP: three weight matrices, 784x256, 256x64, 64x10.
MLP_WEIGHTS = 784 * 256 + 256 * 64 + 64 * 10


def build(row_id, key):
    return ROWS[row_id].model_factory(key)


def test_chain_mlp_matches_the_closed_form_for_pc(rng_key):
    # Sponsor's formula for a chain of D layers with T settling steps:
    # PC costs 2*D*T + D matmuls per update, backprop costs 3*D.
    params, structure = build("mnist-mlp-spc", rng_key)
    c = count_compute(params, structure, batch_size=200, algorithm="spc")
    assert c.weighted_edges == 3
    assert c.infer_steps == 20  # read from the graph's solver
    assert c.matmuls_per_update == 2 * 3 * 20 + 3
    assert c.matmuls_per_update_backprop == 3 * 3
    assert c.pc_to_backprop_ratio == pytest.approx(123 / 9)


def test_backprop_row_has_ratio_one(rng_key):
    params, structure = build("mnist-mlp-backprop", rng_key)
    c = count_compute(params, structure, batch_size=200, algorithm="backprop")
    assert c.matmuls_per_update == 9
    assert c.pc_to_backprop_ratio == 1.0


def test_epc_row_uses_its_own_step_count(rng_key):
    params, structure = build("mnist-mlp-epc", rng_key)
    c = count_compute(params, structure, batch_size=200, algorithm="epc")
    assert c.infer_steps == 5
    assert c.matmuls_per_update == 2 * 3 * 5 + 3


def test_flops_count_every_weight_matrix_times_the_batch(rng_key):
    # One pass over a Linear edge is 2 * batch * fan_in * fan_out flops.
    params, structure = build("mnist-mlp-backprop", rng_key)
    c = count_compute(params, structure, batch_size=200, algorithm="backprop")
    one_pass = 2 * 200 * MLP_WEIGHTS
    assert c.flops_per_pass == one_pass
    assert c.flops_per_update == 3 * one_pass


def test_infer_steps_can_be_overridden(rng_key):
    params, structure = build("mnist-mlp-spc", rng_key)
    c = count_compute(params, structure, batch_size=8, algorithm="spc", infer_steps=1)
    assert c.matmuls_per_update == c.matmuls_per_update_backprop


def test_fused_conv_pool_nodes_count_the_conv_before_pooling(rng_key):
    # The fused layout runs exactly the same convolutions as the plain one;
    # only where the pool sits differs. Their counts must match.
    from fabricpc.core.inference import InferenceSGD
    from fabricpc.graph_initialization import initialize_params
    from fabricpc.models import create_vgg

    counts = []
    for fuse in (False, True):
        structure = create_vgg(
            5,
            input_shape=(32, 32, 3),
            num_classes=10,
            inference=InferenceSGD(eta_infer=0.05, infer_steps=8),
            fuse_pool=fuse,
        )
        params = initialize_params(structure, rng_key)
        counts.append(count_compute(params, structure, batch_size=128, algorithm="spc"))
    plain, fused = counts
    assert fused.flops_per_pass == plain.flops_per_pass
    assert fused.weighted_edges == plain.weighted_edges


def test_plain_and_lean_resnet18_count_the_same_flops(rng_key):
    # The lean layout folds the residual add and the global pool into the
    # last conv of each block. The convolutions are the same ones, so the
    # count must not change. The last block's conv runs on the 4x4 map,
    # not on the pooled (C,) latent.
    plain = count_compute(
        *build("cifar10-resnet18-backprop", rng_key),
        batch_size=16,
        algorithm="backprop",
    )
    lean = count_compute(
        *build("cifar10-resnet18lean-backprop", rng_key),
        batch_size=16,
        algorithm="backprop",
    )
    assert lean.weighted_edges == plain.weighted_edges
    assert lean.flops_per_pass == plain.flops_per_pass


def test_fused_pool_on_an_odd_map_counts_the_real_conv_size(rng_key):
    # Tiny-ImageNet VGG-5: conv4 takes conv3's 7x7 map, its SAME conv makes
    # 7x7 again, and the 2x2 pool rounds that down to 3x3. The conv still
    # runs at all 49 positions, not at the 36 that "3 times 2" would give.
    from fabricpc.bench.run.compute import _flops_one_pass_for_edge

    params, structure = build("tinyimagenet-vgg5-backprop", rng_key)
    assert structure.nodes["conv4"].node_info.shape == (3, 3, 512)
    c = count_compute(params, structure, batch_size=4, algorithm="backprop")
    real_conv_shape = {
        "conv1": (56, 56, 128),
        "conv2": (28, 28, 256),
        "conv3": (14, 14, 512),
        "conv4": (7, 7, 512),
        "class": (200,),
    }
    expected = 0
    for edge_key, edge in structure.edges.items():
        weight = params.nodes[edge.target].weights.get(edge_key)
        if weight is not None:
            expected += _flops_one_pass_for_edge(
                weight, real_conv_shape[edge.target], 4
            )
    assert c.flops_per_pass == expected