from __future__ import annotations

from typing import TYPE_CHECKING, assert_never, cast

import torch
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.kv_cache_interface import FullAttentionSpec, MambaSpec
from vllm.v1.sample.logits_processor import build_logitsprocs
from vllm.v1.worker.gpu_input_batch import InputBatch

import furiosa_opt_engine as engine
from innergate_opt_vllm.cache import assigned
from innergate_opt_vllm.decoder import RELEASED, Decoder
from innergate_opt_vllm.multimodal import Media

if TYPE_CHECKING:
    from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheSpec

    from innergate_opt_vllm.runner import Runner


def describe(runner: Runner) -> dict[str, KVCacheSpec]:
    match runner.model:
        case None:
            raise RuntimeError("load_model must precede cache configuration")
        case Media():
            return {}
        case Decoder(model=loaded):
            if loaded is None:
                raise RuntimeError(RELEASED)
            cache = loaded.cache
        case _:
            assert_never(runner.model)
    config = runner.vllm_config.model_config
    # PyTorch exposes its named dtypes through an untyped module lookup.
    dtype = cast("torch.dtype", getattr(torch, loaded.kv_cache))
    specs: dict[str, KVCacheSpec] = {}
    names = named(cache)
    for at, group in enumerate(cache.groups):
        pool = cache.pools[group.pool]
        match group.kind:
            case engine.decoder.Kind.Paged() if group.window is None:
                spec = FullAttentionSpec(
                    block_size=pool.block,
                    num_kv_heads=config.get_num_kv_heads(runner.vllm_config.parallel_config),
                    head_size=config.get_head_size(),
                    dtype=dtype,
                )
            case engine.decoder.Kind.State():
                spec = state(runner)
            case _:
                raise NotImplementedError(
                    "the plugin pages full-history attention and recurrent state groups only"
                )
        if spec.page_size_bytes != pool.bytes:
            raise ValueError(
                f"the engine pages {pool.bytes} bytes a block, vLLM {spec.page_size_bytes}"
            )
        specs |= {name: spec for name in names[at]}
    # vLLM groups a kind's layers in the order of their names, which this order is.
    return dict(sorted(specs.items(), key=lambda item: int(item[0].removeprefix("layers."))))


def slots(cache: engine.decoder.CacheSpec) -> int | None:
    """Layers per slot when the cache is a uniform-page hybrid, as `CacheSpec::slots` in the engine
    counts them: recurrent state groups beside others, every group as many layers of one page."""
    groups = cache.groups
    if len(groups) < 2 or not any(isinstance(g.kind, engine.decoder.Kind.State) for g in groups):
        return None
    count = len(groups[0].layers)
    bytes_ = cache.pools[groups[0].pool].bytes
    uniform = all(
        len(group.layers) == count and cache.pools[group.pool].bytes == bytes_ for group in groups
    )
    return count if uniform else None


def named(cache: engine.decoder.CacheSpec) -> list[list[str]]:
    """The vLLM layer names of each group's cache layers.

    vLLM splits the n groups of one kind of layer as `layers[i::n]`, so each group's layers get
    the names whose order makes that split return the group: the k-th layer of the g-th group is
    the (k * n + g)-th of their indices. With one group of a kind, each name is its index."""
    names: list[list[str]] = [[] for _ in cache.groups]
    kinds: dict[tuple[object, ...], list[int]] = {}
    for at, group in enumerate(cache.groups):
        kinds.setdefault((type(group.kind), group.pool, group.window), []).append(at)
    for ats in kinds.values():
        sizes = {len(cache.groups[at].layers) for at in ats}
        if len(sizes) != 1:
            raise NotImplementedError("the groups of one kind of layer differ in size")
        indices = sorted(index for at in ats for index in cache.groups[at].layers)
        for g, at in enumerate(ats):
            names[at] = [f"layers.{index}" for index in indices[g :: len(ats)]]
    return names


def state(runner: Runner) -> MambaSpec:
    """A recurrent layer's state as vLLM allocates it: one page a sequence, laid out as the model
    class vLLM registered for the architecture gives it."""
    from vllm.model_executor.models import ModelRegistry

    config = runner.vllm_config
    model, _ = ModelRegistry.resolve_model_cls(
        config.model_config.architectures, model_config=config.model_config
    )
    cache = config.cache_config
    return MambaSpec(
        block_size=cache.mamba_block_size or config.model_config.max_model_len,
        shapes=model.get_mamba_state_shape_from_config(config),
        dtypes=model.get_mamba_state_dtype_from_config(config),
        mamba_type=MambaAttentionBackendEnum.GDN_ATTN,
        mamba_cache_mode=cache.mamba_cache_mode,
    )


def available(runner: Runner) -> int:
    model = runner.model
    if model is None:
        raise RuntimeError("load_model must precede cache configuration")
    spec = describe(runner)
    if not spec:
        return 0
    config = runner.vllm_config.cache_config
    block_bytes = sum(layer.page_size_bytes for layer in spec.values())
    if model.model is not None and (count := slots(model.model.cache)) is not None:
        # Match vLLM's largest hybrid group, without depending on which layer comes first.
        block_bytes = count * max(layer.page_size_bytes for layer in spec.values())
    if (blocks := model.model.cache.blocks) is not None:
        # The decoder owns its pool and reports its fixed capacity; no second cache allocation fits.
        return runner.selection.capacity(blocks) * block_bytes
    device = model.device
    memory = device.available - runner.state.workspace
    if config.kv_cache_memory_bytes is not None:
        if config.kv_cache_memory_bytes > memory:
            raise ValueError("requested KV memory exceeds available memory after workspace")
        memory = config.kv_cache_memory_bytes
    else:
        memory -= int(device.capacity * (1 - config.gpu_memory_utilization))
    # A cache layer addresses its pages by I32 byte offsets.
    max_blocks = min((2**31) // layer.page_size_bytes for layer in spec.values())
    match model:
        case Decoder():
            blocks = min(max(0, memory) // block_bytes, max_blocks)
            return runner.selection.capacity(blocks) * block_bytes
        case Media():
            return max(0, min(memory, max_blocks * block_bytes))
        case _:
            assert_never(model)


def initialize(runner: Runner, config: KVCacheConfig) -> None:
    model = runner.model
    if model is None:
        raise RuntimeError("load_model must precede cache configuration")
    settings = runner.vllm_config.model_config
    scheduler = runner.vllm_config.scheduler_config
    capacity = settings.max_model_len
    blocks = [group.kv_cache_spec.block_size for group in config.kv_cache_groups]
    batch = InputBatch(
        max_num_reqs=scheduler.max_num_seqs,
        max_model_len=capacity,
        max_num_batched_tokens=scheduler.max_num_batched_tokens,
        device=torch.device("cpu"),
        vocab_size=settings.get_vocab_size(),
        block_sizes=blocks,
        kernel_block_sizes=blocks,
        max_num_blocks_per_req=[(capacity + block - 1) // block for block in blocks],
        logitsprocs=build_logitsprocs(
            runner.vllm_config,
            torch.device("cpu"),
            False,
            False,
            custom_logitsprocs=settings.logits_processors or (),
        ),
        logitsprocs_need_output_token_ids=True,
        is_pooling_model=runner.pooler is not None,
        reasoning_config=runner.vllm_config.reasoning_config,
        num_spec_tokens=runner.vllm_config.num_speculative_tokens,
    )
    match model:
        case Media():
            if config.kv_cache_groups:
                raise ValueError("the encoder has no persistent cache")
        case Decoder(model=loaded):
            if loaded is None:
                raise RuntimeError(RELEASED)
            expected = describe(runner)
            # A request names its blocks group by group, as vLLM's block tables list them.
            given = [set(group.layer_names) for group in config.kv_cache_groups]
            wanted = [set(names) for names in named(loaded.cache)]
            if given != wanted:
                raise ValueError(
                    f"vLLM's cache groups differ from the loaded model's: {given} != {wanted}"
                )
            if config.num_blocks <= 0:
                raise ValueError("the scheduler must allocate at least one cache block")
            if any(
                assigned(group, name) != expected[name]
                for group in config.kv_cache_groups
                for name in group.layer_names
            ):
                raise ValueError("vLLM's cache spec differs from the loaded model's")
            runner.cache = engine.decoder.Cache(loaded.cache, config.num_blocks)
        case _:
            assert_never(model)
    runner.input_batch = batch
    runner.selection.allocate(config.num_blocks, runner.requests)
