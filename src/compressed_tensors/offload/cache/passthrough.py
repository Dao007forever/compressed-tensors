# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Hashable
from typing import TYPE_CHECKING, Literal, Optional

import torch
from compressed_tensors.offload.cache.base import OffloadCache


if TYPE_CHECKING:
    from torch._prims_common import DeviceLikeType


class PassthroughCache(OffloadCache):
    """
    Leaves tensors where their owner puts them: offloading and onloading do not move
    them, and nothing is communicated between ranks. This suits modules whose tensors
    are placed by the model itself, such as weights that stay on the meta device until
    the model materializes them for the layer that runs. The device-selected caches
    reject meta tensors and, when distributed, overwrite every rank's tensors with the
    source rank's.

    Assigning a tensor with the size, dtype and device of the current one copies it
    in place, as with other caches; any other tensor, including any meta tensor,
    replaces the current one. The owner must put tensors on the device the module runs
    on. Since nothing is offloaded, `offload_device` is where the module's tensors are,
    so tensors created for the module (such as quantization parameters) are placed
    with them, e.g. on meta until the owner materializes the module. The cache class is
    kept when modules are offloaded again from `get_cache_init_kwargs`.
    """

    def __init__(
        self,
        onload_device: "DeviceLikeType",
        offload_device: Optional["DeviceLikeType | Literal['disk']"] = None,
    ):
        # `offload_device` is accepted for the common cache interface and ignored
        super().__init__(onload_device)

    @property
    def offload_device(self) -> "DeviceLikeType":
        for tensor in self.offloaded_values.values():
            if tensor is not None:
                return tensor.device
        return self.onload_device

    def onload(self, offloaded: torch.Tensor | None) -> torch.Tensor | None:
        return offloaded

    def offload(self, tensor: torch.Tensor | None) -> torch.Tensor | None:
        return tensor

    def stage(
        self,
        offloaded: torch.Tensor | None,
        pin_memory: bool = False,
    ) -> torch.Tensor | None:
        return offloaded

    @torch.no_grad()
    def update_offload(self, offloaded: torch.Tensor, data: torch.Tensor | None):
        if data is not None:
            offloaded.copy_(data)

    def __setitem__(self, key: Hashable, value: torch.Tensor | None):
        offloaded = self.offloaded_values.get(key, None)
        if self.onloading_disabled or _same_placement(offloaded, value):
            super().__setitem__(key, value)
        else:
            self.keep_onloaded_values.pop(offloaded, None)
            self.offloaded_values[key] = value


def _same_placement(a: torch.Tensor | None, b: torch.Tensor | None) -> bool:
    return (
        a is not None
        and b is not None
        and not a.is_meta
        and a.shape == b.shape
        and a.dtype == b.dtype
        and a.device == b.device
    )
