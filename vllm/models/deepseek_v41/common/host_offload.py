# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Move lookup tables to pinned host memory, read by the GPU through UVA.

Embedding tables are gathered a few rows per decode step (and one row per
prefill token), so serving them from host memory over PCIe costs almost
nothing, while their GPU copies hold memory the KV cache could use: on 8x A40
at TP8 the vocab-parallel token embedding is 165 MB per rank and the DSpark
Markov embedding (replicated) 66 MB. Enabled with VLLM_DSV41_HOST_EMBED=1.
"""

import torch
import torch.nn as nn

import vllm.envs as envs
from vllm.logger import init_logger
from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor

logger = init_logger(__name__)


def host_embed_enabled() -> bool:
    return envs.VLLM_DSV41_HOST_EMBED


def move_weight_to_host(module: nn.Module, what: str) -> None:
    """Replace ``module.weight`` (a CUDA tensor) by a UVA view of a pinned
    host copy. The host copy is kept alive on the module."""
    weight = getattr(module, "weight", None)
    if weight is None or not weight.is_cuda or getattr(module, "_host_weight", None) is not None:
        return
    host = torch.empty(weight.shape, dtype=weight.dtype, device="cpu", pin_memory=True)
    host.copy_(weight.data)
    torch.cuda.synchronize(weight.device)
    view = get_accelerator_view_from_cpu_tensor(host)
    assert view.data_ptr() != weight.data_ptr()
    nbytes = weight.numel() * weight.element_size()
    weight.data = view
    # A plain attribute (not a parameter or buffer): pins the host pages for
    # the module's lifetime without entering state_dict or .to() moves.
    object.__setattr__(module, "_host_weight", host)
    torch.cuda.empty_cache()
    logger.info_once(
        "%s moved to pinned host memory (UVA): %s %s, %.1f MiB per rank",
        what,
        tuple(host.shape),
        host.dtype,
        nbytes / 2**20,
    )
