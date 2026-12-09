# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Weight-free GPU checks of the Praxis-1 transformer: block-sparse and dense attention agree."""

import os
from functools import partial

import pytest
import torch
from torch import Tensor

from tests.helpers.mark import hardware_marks
from vllm_omni.diffusion.models.praxis1 import praxis1_transformer as sampler_module
from vllm_omni.diffusion.models.praxis1.action_expert import run_expert_on_taps
from vllm_omni.diffusion.models.praxis1.praxis1_transformer import guidance_combine, seeded_normal, window_time_grid
from vllm_omni.model_extras.praxis1 import SamplerSettings
from vllm_omni.platforms import current_omni_platform

pytestmark = [
    pytest.mark.core_model,
    *hardware_marks(res={"cuda": "L4"}, num_cards=1),
    pytest.mark.diffusion,
    pytest.mark.skipif(not current_omni_platform.is_cuda(), reason="Praxis-1 attention kernels run on CUDA"),
]

TEXT, VIDEO = "TextEncodingTensor", "VideoTensor"
TINY_HW = (2, 4)


def tiny_config(action_dim: int = 10) -> dict:
    """A Praxis-1 transformer config with small dimensions; MoE sizes are multiples of 8."""
    backbone = {
        "dim": 64,
        "timestep_dim": 16,
        "num_registers": 4,
        "dense_ffn_hidden": 96,
        "attention": {"num_heads": 4, "num_kv_heads": 2, "head_dim": 16},
        "rope": {"effective_dim": 8, "base": 26_000_000, "efficient_cache_max": 10**6},
        "moe": {"num_routed_experts": 4, "top_k_routed": 2, "expert_hidden": 32, "routed_scaling_factor": 2.5},
        "encoder": {
            "depth": 3,
            "dense_blocks": [0],
            "tap_blocks": [0, 2],
            "input_projections": {TEXT: {"c_in": 32}, VIDEO: {"c_in": 192}},
        },
        "decoder": {
            "depth": 2,
            "dense_blocks": [0],
            "modulation_dim": 64,
            "unpatch_factor": [1, 2, 2],
            "input_projections": {VIDEO: {"c_in": 48}},
        },
    }
    expert = {
        "dim": 64,
        "num_layers": 4,
        "num_heads": 1,
        "head_dim": 64,
        "trunk_dim": 64,
        "action_patch_dim": 4 * action_dim,
        "proprio_patch_dim": action_dim,
        "num_future_per_chunk": 2,
        "max_chunks": 16,
        "tap_norm": True,
        "clean_only_conditioning": False,
        "rope": {"effective_dim": 64, "base": 26_000_000, "table_size": 10**6},
    }
    return {
        "backbone": backbone,
        "action_expert": expert,
        "chunking": {"n_chunks": 4, "latents_per_chunk": 6},
    }


@pytest.fixture(scope="module")
def vllm_runtime():
    """World-size-1 vLLM state for parallel linears, fused MoE and its workspace."""
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.distributed.parallel_state import (
        cleanup_dist_env_and_memory,
        init_distributed_environment,
        initialize_model_parallel,
    )
    from vllm.v1.worker.workspace import init_workspace_manager

    os.environ.setdefault("MASTER_ADDR", "localhost")
    os.environ.setdefault("MASTER_PORT", "29537")
    config = VllmConfig()
    with set_current_vllm_config(config):
        init_distributed_environment(world_size=1, rank=0, local_rank=0, distributed_init_method="env://")
        initialize_model_parallel()
    init_workspace_manager(torch.device("cuda"))
    yield config
    cleanup_dist_env_and_memory()


def build_transformer(attention_impl: str, dtype: torch.dtype, seed: int = 0, action_dim: int = 10):
    """Build a tiny model with portable dense SDPA and the MoE backend targeted by the tile fixture."""
    from vllm.config import KernelConfig, VllmConfig, set_current_vllm_config
    from vllm.utils.torch_utils import set_default_torch_dtype

    from vllm_omni.diffusion.config import set_current_diffusion_config
    from vllm_omni.diffusion.data import AttentionConfig, AttentionSpec, OmniDiffusionConfig
    from vllm_omni.diffusion.models.praxis1.praxis1_transformer import Praxis1Transformer

    device = torch.device("cuda")
    vllm_config = VllmConfig(kernel_config=KernelConfig(moe_backend="triton"))
    diffusion_config = OmniDiffusionConfig(
        dtype=dtype, diffusion_attention_config=AttentionConfig(default=AttentionSpec(backend="TORCH_SDPA"))
    )
    with (
        set_current_vllm_config(vllm_config),
        set_current_diffusion_config(diffusion_config),
        torch.device(device),
        set_default_torch_dtype(dtype),
    ):
        model = Praxis1Transformer.from_config(tiny_config(action_dim), attention_impl).eval().requires_grad_(False)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.copy_(torch.randn(parameter.shape, generator=generator) * 0.05)
        for name, buffer in model.named_buffers():
            if name.endswith("expert_bias"):
                buffer.copy_(torch.randn(buffer.shape, generator=generator) * 0.01)
            elif name.endswith(("freqs", "phases")):
                buffer.copy_(torch.rand(buffer.shape, generator=generator) * 2 - 1)
    with set_current_vllm_config(vllm_config), torch.device(device):
        for module in model.modules():
            quant_method = getattr(module, "quant_method", None)
            if quant_method is not None and hasattr(quant_method, "process_weights_after_loading"):
                quant_method.process_weights_after_loading(module)
    return model, vllm_config


def sample(model, vllm_config, depth: int, settings, sampler=None):
    from vllm.config import set_current_vllm_config
    from vllm.forward_context import set_forward_context

    device, dtype = torch.device("cuda"), model.dtype
    h, w = TINY_HW
    generator = torch.Generator(device="cpu").manual_seed(1)

    def randn(*shape):
        return torch.randn(shape, generator=generator).to(device, dtype)

    text, uncond, anchor = randn(1, 5, 32), randn(1, 3, 32), randn(1, 192, 1, h, w)
    cleans = [randn(1, 192, 6, h, w) for _ in range(depth)]
    proprio = torch.randn(1, depth + 1, model.config["action_expert"]["proprio_patch_dim"], generator=generator).to(
        device
    )
    with set_current_vllm_config(vllm_config), set_forward_context(None, vllm_config):
        return (sampler or model.sample_window_joint)(text, uncond, anchor, cleans, proprio, seed=7, settings=settings)


@pytest.fixture
def float32_moe_tiles():
    """Fused-MoE tiles that fit float32 activations in an L4's 99 KiB of shared memory.

    vLLM sizes its default tiles for 16-bit activations; above 512 routed tokens
    they need 128 KiB in float32. The pipeline itself only runs bfloat16.
    """
    from vllm.model_executor.layers.fused_moe import override_config

    with override_config({"BLOCK_SIZE_M": 64, "BLOCK_SIZE_N": 64, "BLOCK_SIZE_K": 32, "GROUP_SIZE_M": 8, "SPLIT_K": 1}):
        yield


@pytest.mark.parametrize("depth", [0, 2])
def test_block_sparse_and_dense_attention_agree(vllm_runtime, float32_moe_tiles, depth):
    from vllm_omni.model_extras.praxis1 import SamplerSettings

    settings = SamplerSettings(num_steps=2, t_shift=12.5, cfg_scale=1.5, cfg_video_scale=4.0)
    flex, flex_config = build_transformer("flex", torch.float32)
    video_flex, actions_flex = sample(flex, flex_config, depth, settings)
    assert video_flex.shape == (1, 192, 6, *TINY_HW) and actions_flex.shape == (1, 6, 40)
    assert torch.isfinite(video_flex).all() and torch.isfinite(actions_flex).all()
    video_again, actions_again = sample(flex, flex_config, depth, settings)
    torch.testing.assert_close(video_again, video_flex, rtol=0, atol=0)
    torch.testing.assert_close(actions_again, actions_flex, rtol=0, atol=0)
    del flex
    dense, dense_config = build_transformer("backend", torch.float32)
    video_dense, actions_dense = sample(dense, dense_config, depth, settings)
    torch.testing.assert_close(video_dense, video_flex, rtol=1e-3, atol=2e-3)
    torch.testing.assert_close(actions_dense, actions_flex, rtol=1e-3, atol=2e-3)


def test_bf16_sampler_runs_every_context_depth(vllm_runtime):
    from vllm_omni.model_extras.praxis1 import SamplerSettings

    model, config = build_transformer("flex", torch.bfloat16)
    for depth in range(4):
        video, actions = sample(model, config, depth, SamplerSettings(num_steps=1, cfg_video_scale=1.0))
        assert video.dtype == actions.dtype == torch.float32
        assert torch.isfinite(video).all() and torch.isfinite(actions).all()
    with pytest.raises(ValueError, match="depth"):
        sample(model, config, 4, SamplerSettings(num_steps=1, cfg_video_scale=1.0))


@torch.no_grad()
def sample_full_window_reference(
    self,
    text: Tensor,
    text_uncond: Tensor | None,
    anchor: Tensor,
    cleans: list[Tensor],
    proprio_all: Tensor,
    seed: int,
    settings: SamplerSettings,
) -> tuple[Tensor, Tensor]:
    """Original full-window sampler retained as an independent pruning regression oracle."""
    guided = settings.guided
    if guided and text_uncond is None:
        raise ValueError("text guidance needs the encoded blank caption")
    dev, md = (self.device, self.dtype)
    lat = int(self.config["chunking"]["latents_per_chunk"])
    max_chunks = int(self.config["chunking"]["n_chunks"])
    d = len(cleans)
    kk = d + 1
    if kk > max_chunks:
        raise ValueError(f"depth {d} is out of range for {max_chunks} chunks")
    pro = proprio_all if proprio_all.ndim == 3 else proprio_all[None]
    if pro.shape[:2] != (1, kk):
        raise ValueError(f"proprio_all {tuple(pro.shape)} for {kk} chunks")
    a_dim = int(self.config["action_expert"]["action_patch_dim"])
    c, h, w = (anchor.shape[1], anchor.shape[3], anchor.shape[4])
    xv = seeded_normal((1, c, kk * lat, h, w), seed, 0).to(dev)
    xa = seeded_normal((kk * lat, a_dim), seed, 1).to(dev)
    ts = window_time_grid(settings.num_steps, settings.t_shift)
    anchor_m = anchor.to(dev, md)
    clean = torch.cat([z.to(dev, md) for z in cleans], dim=2) if d else None
    pro = pro.to(dev, torch.float32)
    text_c = text.to(dev, md)
    text_u = None if text_uncond is None else text_uncond.to(dev, md)

    def velocity(
        text_in: Tensor, x_v: Tensor, x_a: Tensor, t_cur: float, decode: bool, predict_actions: bool = True
    ) -> tuple[Tensor | None, Tensor | None]:
        t_trunk = torch.full((1, kk), t_cur, dtype=md, device=dev)
        out = self.backbone.forward_chunk_causal(text_in, anchor_m, clean, x_v.to(md), t_trunk, decode=decode)
        v = None if out.velocity is None else out.velocity.float()
        if not predict_actions:
            return (v, None)
        taps = out.taps
        a = run_expert_on_taps(
            self.action_expert,
            taps.taps,
            taps.embeddings,
            taps.rope_ids,
            noised_span=taps.noised_span,
            clean_span=taps.clean_span,
            n_chunks=kk,
            frames_per_chunk=taps.frames_per_chunk,
            tokens_per_frame=taps.tokens_per_frame,
            noised_actions=x_a[None],
            action_t_per_chunk=torch.full((1, kk), t_cur, device=dev),
            proprio_per_chunk=pro,
        ).float()[0]
        return (v, a)

    decode_uncond = float(settings.cfg_video_scale) != 1.0
    actions_uncond = float(settings.cfg_scale) != 1.0
    for step in range(settings.num_steps):
        t_cur, t_next = (ts[step], ts[step + 1])
        v, a = velocity(text_c, xv, xa, t_cur, True)
        assert v is not None and a is not None
        if guided:
            assert text_u is not None
            v_u, a_u = velocity(text_u, xv, xa, t_cur, decode_uncond, actions_uncond)
            if v_u is not None:
                v = guidance_combine(v, v_u, settings.cfg_video_scale)
            if a_u is not None:
                a = guidance_combine(a, a_u, settings.cfg_scale)
        dt = t_next - t_cur
        xv = xv + dt * v
        xa = xa + dt * a
    return (xv[:, :, d * lat :].contiguous(), xa[d * lat :].contiguous()[None])


def match_full_window_noise(monkeypatch, model, depth):
    """Supply the reference window's current noise to the optimized sampler."""
    lat = model.config["chunking"]["latents_per_chunk"]
    action_dim = model.config["action_expert"]["action_patch_dim"]
    video = seeded_normal((1, 192, (depth + 1) * lat, *TINY_HW), 7, 0)[:, :, depth * lat :]
    actions = seeded_normal(((depth + 1) * lat, action_dim), 7, 1)[depth * lat :]

    def fixed_noise(shape, seed, salt):
        value = (video, actions)[salt]
        assert seed == 7 and tuple(shape) == value.shape
        return value

    monkeypatch.setattr(sampler_module, "seeded_normal", fixed_noise)


@pytest.mark.parametrize("depth", range(4))
@pytest.mark.parametrize("action_dim", [10, 20], ids=["droid", "yam"])
@pytest.mark.parametrize("cfg", [(1.0, 1.0), (1.0, 4.0), (2.0, 1.0), (2.0, 4.0)])
def test_current_chunk_sampler_matches_full_window(
    vllm_runtime, float32_moe_tiles, monkeypatch, depth, action_dim, cfg
):
    """Compare full production forwards and assert that only one noisy chunk is processed."""
    model, config = build_transformer("backend", torch.float32, action_dim=action_dim)
    settings = SamplerSettings(num_steps=2, cfg_scale=cfg[0], cfg_video_scale=cfg[1])
    expected = sample(model, config, depth, settings, sampler=partial(sample_full_window_reference, model))
    match_full_window_noise(monkeypatch, model, depth)
    noised_frames = []
    original = model.backbone.forward_chunk_causal

    def record_forward(text, anchor, clean, noised, timesteps, **kwargs):
        noised_frames.append(noised.shape[2])
        return original(text, anchor, clean, noised, timesteps, **kwargs)

    monkeypatch.setattr(model.backbone, "forward_chunk_causal", record_forward)
    actual = sample(model, config, depth, settings)
    assert noised_frames and set(noised_frames) == {6}
    torch.testing.assert_close(actual[0], expected[0], rtol=1e-4, atol=2e-4)
    torch.testing.assert_close(actual[1], expected[1], rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("depth", range(4))
@pytest.mark.parametrize("action_dim", [10, 20], ids=["droid", "yam"])
def test_bf16_current_chunk_sampler_matches_full_window(vllm_runtime, monkeypatch, depth, action_dim):
    """Exercise BF16 sparse kernels and random MoE routing against the original sampler."""
    model, config = build_transformer("flex", torch.bfloat16, action_dim=action_dim)
    settings = SamplerSettings(num_steps=2)
    expected = sample(model, config, depth, settings, sampler=partial(sample_full_window_reference, model))
    match_full_window_noise(monkeypatch, model, depth)
    actual = sample(model, config, depth, settings)
    if depth == 0:
        for result, reference in zip(actual, expected):
            torch.testing.assert_close(result, reference, rtol=0, atol=0)
    else:
        # Changing token counts changes BF16 kernel rounding, including MoE routing.
        # Video outliers also occur between the original sampler's attention
        # backends; bound aggregate latent error and individual action coordinates.
        assert torch.isfinite(actual[0]).all()
        assert (actual[0] - expected[0]).square().mean().sqrt() < 2e-2
        torch.testing.assert_close(actual[1], expected[1], rtol=1e-2, atol=2e-2)
