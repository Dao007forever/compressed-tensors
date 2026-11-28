# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
import torch.distributed as dist
from compressed_tensors.offload import disable_offloading, set_onload_device
from compressed_tensors.offload.cache import OffloadCache, PassthroughCache
from compressed_tensors.offload.module import (
    offload_module,
    subgraph_offload_modules,
    subgraph_onload_modules,
)
from compressed_tensors.quantization import QuantizationArgs, QuantizationScheme
from compressed_tensors.quantization.lifecycle.initialize import (
    initialize_module_for_quantization,
)
from tests.test_offload.conftest import torchrun
from tests.testing_utils import requires_gpu


DEVICE = torch.accelerator.current_accelerator() or torch.device("cpu")


@pytest.mark.unit
def test_tensors_stay_where_assigned():
    cache = PassthroughCache(DEVICE)
    for device in ("cpu", DEVICE, "meta", "cpu"):
        tensor = torch.ones(4, device=device)
        cache["weight"] = tensor
        assert cache["weight"] is tensor
    cache["weight"] = torch.ones(4, dtype=torch.float16)
    assert cache["weight"].dtype == torch.float16


@pytest.mark.unit
def test_offload_device_is_where_tensors_are():
    cache = PassthroughCache("cpu", offload_device="disk")
    assert cache.offload_device == "cpu"
    cache.onload_device = DEVICE
    assert cache.offload_device == DEVICE
    cache["weight"] = torch.empty(4, device="meta")
    assert cache.offload_device == torch.device("meta")
    cache["weight"] = torch.ones(4, device="cpu")
    assert cache.offload_device == torch.device("cpu")


@pytest.mark.unit
def test_qparams_follow_meta_weights():
    """Quantization parameters of a module whose weights are on meta are created on
    meta too, so that a model with many such modules allocates none of them."""
    linear = _meta_model()[0]
    offload_module(linear, DEVICE, DEVICE, cache_cls=PassthroughCache)
    scheme = QuantizationScheme(
        targets=["Linear"],
        weights=QuantizationArgs(num_bits=4, strategy="group", group_size=4),
    )
    initialize_module_for_quantization(linear, scheme)
    assert linear.weight_scale.is_meta
    assert linear.weight_zero_point.is_meta


@pytest.mark.unit
def test_meta_assignment_replaces():
    cache = PassthroughCache(DEVICE)
    cache["weight"] = torch.empty(4, device="meta")

    materialized = torch.zeros(4, device=DEVICE)
    cache["weight"] = materialized
    assert cache["weight"] is materialized

    # same size and materialized: copied in place, like other caches
    cache["weight"] = torch.ones(4, device=DEVICE)
    assert cache["weight"] is materialized
    assert torch.equal(materialized, torch.ones(4, device=DEVICE))

    cache["weight"] = torch.empty(4, device="meta")
    assert cache["weight"].is_meta


@pytest.mark.unit
def test_meta_assignment_drops_kept_onload():
    cache = PassthroughCache(DEVICE)
    cache["weight"] = torch.ones(4, device=DEVICE)
    with disable_offloading():
        onloaded = cache["weight"]
        assert onloaded in OffloadCache.keep_onloaded_values
        cache["weight"] = torch.empty(4, device="meta")
        assert onloaded not in OffloadCache.keep_onloaded_values
        assert cache["weight"].is_meta


def _meta_model():
    with torch.device("meta"):
        return torch.nn.Sequential(torch.nn.Linear(8, 8), torch.nn.Linear(8, 8))


def _materialize(linear, device):
    linear.weight = torch.nn.Parameter(torch.randn(8, 8, device=device))
    linear.bias = torch.nn.Parameter(torch.randn(8, device=device))


def _check_round_trip_keeps_cache(device, value):
    model = _meta_model()
    offload_module(model[0], device, device, cache_cls=PassthroughCache)
    _materialize(model[1], device)
    set_onload_device(model, device)

    modules = dict(model.named_modules())
    offload_kwargs = subgraph_onload_modules(modules)
    _materialize(model[0], device)
    model[0].weight.data.fill_(value)
    subgraph_offload_modules(modules, offload_kwargs)

    assert isinstance(model[0]._parameters, PassthroughCache)
    assert torch.all(model[0].weight == value)
    model[0].weight = torch.nn.Parameter(torch.empty(8, 8, device="meta"))
    assert model[0].weight.is_meta


@pytest.mark.unit
def test_round_trip_keeps_cache():
    _check_round_trip_keeps_cache(DEVICE, 3.0)


@pytest.mark.unit
@requires_gpu(2)
@torchrun(world_size=2, init_dist=True)
def test_round_trip_keeps_cache_dist():
    _check_round_trip_keeps_cache(DEVICE, float(dist.get_rank()))


def _check_offload_module_keeps_meta_weights(device):
    model = _meta_model()
    offload_module(model[0], device, device, cache_cls=PassthroughCache)
    _materialize(model[1], device)

    set_onload_device(model, device)
    assert isinstance(model[0]._parameters, PassthroughCache)
    assert model[0].weight.is_meta

    _materialize(model[0], device)
    assert model(torch.randn(2, 8, device=device)).shape == (2, 8)


@pytest.mark.unit
def test_offload_module_keeps_meta_weights():
    _check_offload_module_keeps_meta_weights(DEVICE)


@pytest.mark.unit
@requires_gpu(2)
@torchrun(world_size=2, init_dist=True)
def test_offload_module_keeps_meta_weights_dist():
    _check_offload_module_keeps_meta_weights(DEVICE)


@pytest.mark.unit
@requires_gpu(2)
@torchrun(world_size=2, init_dist=True)
def test_assignment_is_rank_local():
    cache = PassthroughCache(DEVICE)
    cache["weight"] = torch.empty(4, device="meta")
    cache["weight"] = torch.full((4,), float(dist.get_rank()), device=DEVICE)
    cache["weight"] = torch.full((4,), float(dist.get_rank() + 10), device=DEVICE)
    assert torch.all(cache["weight"] == dist.get_rank() + 10)
