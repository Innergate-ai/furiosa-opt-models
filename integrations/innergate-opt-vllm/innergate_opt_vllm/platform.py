"""vLLM platform that keeps framework tensors on the host and refuses configurations the plugin
does not serve."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, final

import psutil
import torch
from pydantic import ValidationError
from typing_extensions import override
from vllm.platforms.interface import Platform, PlatformEnum, get_assigned_physical_gpu_ids

from innergate_opt_vllm.additional import Section
from innergate_opt_vllm.admission import (
    CONTRACTS,
    Refused,
    adapters,
    offload,
    options,
    speculative,
    verify_checkpoint,
)

if TYPE_CHECKING:
    from vllm.config import CacheConfig, ModelConfig, SchedulerConfig, VllmConfig
    from vllm.inputs import EngineInput
    from vllm.pooling_params import PoolingParams
    from vllm.sampling_params import SamplingParams
    from vllm.utils.argparse_utils import FlexibleArgumentParser
    from vllm.v1.attention.backends.registry import AttentionBackendEnum
    from vllm.v1.attention.selector import AttentionSelectorConfig


@final
class FuriosaPlatform(Platform):
    """vLLM platform for RNGD: host tensors, the plugin worker and no attention backend."""

    _enum: PlatformEnum = PlatformEnum.OOT
    # vLLM's process groups place their tensors on this torch device; framework tensors are on
    # the host.
    device_name: str = "cpu"
    device_type: str = "furiosa"
    # PyTorch needs a fallback dispatch key because RNGD has no registered backend.
    dispatch_key: str = "CPU"
    ray_device_key: str = ""
    # The runtime's mask of the chips a process may open, which vLLM's local ranks index.
    device_control_env_var: str = "FURIOSA_VISIBLE_CHIPS"
    # Whether the served model's engine draws tokens itself, by temperature, top-p, top-k, min-p, seed and grammar.
    draws: bool = False

    @classmethod
    @override
    def pre_register_and_update(cls, parser: FlexibleArgumentParser | None = None) -> None:
        cls.register_models()

    @classmethod
    def register_models(cls) -> None:
        """vLLM's classes of the recurrent checkpoints and Transformers' Qwen4 configs, in this process:
        the CLI's process registers them before it parses, an engine core spawned from it again
        before it sizes blocks, as a spawned process starts without them."""
        from vllm.model_executor.models import ModelRegistry

        ModelRegistry.register_model("BambaForCausalLM", "innergate_opt_vllm.recurrent:Bamba")
        ModelRegistry.register_model(
            "Qwen4MoeForConditionalGeneration", "innergate_opt_vllm.recurrent:Qwen4Moe"
        )
        ModelRegistry.register_model("Mistral5ForCausalLM", "innergate_opt_vllm.recurrent:Mistral5")
        from transformers import AutoConfig
        from transformers.models.auto.configuration_auto import CONFIG_MAPPING

        if "qwen4_moe" not in CONFIG_MAPPING:
            from innergate_opt_vllm import qwen4_config

            AutoConfig.register("qwen4_moe", qwen4_config.Qwen4MoeConfig)
            AutoConfig.register("qwen4_moe_text", qwen4_config.Qwen4MoeTextConfig)
            AutoConfig.register("qwen4_moe_vision", qwen4_config.Qwen4MoeVisionConfig)
        if "mistral5_text" not in CONFIG_MAPPING:
            from innergate_opt_vllm.mistral5_config import Mistral5TextConfig, name_draft_layer

            AutoConfig.register("mistral5_text", Mistral5TextConfig)
            name_draft_layer()

    @classmethod
    @override
    def get_device_name(cls, device_id: int = 0) -> str:
        return "rngd"

    @classmethod
    @override
    def get_current_memory_usage(cls, device: torch.device | str | int | None = None) -> int:
        # Framework tensors and streamed host sources use process memory. The engine accounts
        # for its NPU allocations separately, on the context owning those chips.
        return psutil.Process().memory_info().rss

    @classmethod
    @override
    def device_id_to_physical_device_id(cls, device_id: int) -> int:
        if get_assigned_physical_gpu_ids() is not None:
            # A worker publishes the chips vLLM assigned its replica, whose ranks index them.
            return super().device_id_to_physical_device_id(device_id)
        # The engine loads once vLLM maps a device, not when vLLM imports the platform.
        import furiosa_opt_engine as engine
        from innergate_opt_vllm.decoder import PES

        return engine.Placement.visible([device_id], PES).chips[0]

    @override
    def uses_host_device_handling(self) -> bool:
        return True

    @classmethod
    @override
    def check_and_update_config(cls, vllm_config: VllmConfig) -> None:
        model_config = vllm_config.model_config
        parallel_config = vllm_config.parallel_config
        if model_config and model_config.hf_text_config.model_type == "mistral5_text":
            from innergate_opt_vllm import mistral5_config

            mistral5_config.guess_ahead(vllm_config)
        if vllm_config.speculative_config is not None:
            # Proposers draft from each step's accepted tokens on the host, so steps never overlap.
            vllm_config.scheduler_config.async_scheduling = False
        try:
            section = Section.parse(vllm_config)
        except ValidationError as error:
            raise Refused(
                "additional_config.furiosa",
                "; ".join(
                    ".".join(map(str, ("additional_config", *detail["loc"]))) + f": {detail['msg']}"
                    for detail in error.errors()
                ),
            ) from None
        offload(vllm_config)
        for contract in CONTRACTS:
            if not contract.accepts(vllm_config):
                raise Refused(contract.option, contract.requirement)
        _ = speculative(vllm_config, section)
        # One process drives every chip of a replica; vLLM would start a process per rank.
        parallel_config.distributed_executor_backend = "uni"
        # Host-side sampling runs torch CPU kernels on OpenMP, whose thread pool does not survive
        # fork: an engine core forked after the parent ran one crashes in its first parallel region.
        os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
        # vLLM's ngram proposer runs numba, whose OpenMP layer resizes that pool to numba's thread
        # count, every CPU by default, on which each later sampling kernel waits for busy cores.
        os.environ.setdefault("NUMBA_NUM_THREADS", str(torch.get_num_threads()))
        if model_config:
            recurrent_state(model_config, vllm_config.cache_config)
            verify_checkpoint(model_config, vllm_config.load_config, "model", options(vllm_config))
            adapters(vllm_config)
        if parallel_config.worker_cls == "auto":
            parallel_config.worker_cls = "innergate_opt_vllm.worker.FuriosaWorker"
        if model_config and model_config.hf_text_config.model_type == "qwen4_moe_text":
            chunked_prompts(vllm_config.scheduler_config)
        if model_config and model_config.hf_text_config.model_type == "mistral5_text":
            from innergate_opt_vllm import mistral5_config, scheduling

            mistral5_config.fit_grammar()
            mistral5_config.free_chat()
            mistral5_config.quick_parsers()
            cls.draws = True
            if vllm_config.cache_config.enable_prefix_caching:
                # A state is a cache block at the end of a page, and the engine saves it there.
                vllm_config.cache_config.mamba_cache_mode = "align"

            asynchronous = vllm_config.scheduler_config.async_scheduling
            vllm_config.scheduler_config.scheduler_cls = (
                scheduling.AsyncMistral5Scheduler if asynchronous else scheduling.Mistral5Scheduler
            )

    @classmethod
    @override
    def update_block_size_for_backend(cls, vllm_config: VllmConfig) -> None:
        if (
            vllm_config.model_config
            and vllm_config.model_config.hf_text_config.model_type in ("bamba", "qwen4_moe_text", "mistral5_text")
        ):
            from vllm.v1.attention.backend import AttentionBackend

            # Indexed rows accept the base backend's unrestricted positive block size.
            cls.register_models()
            cls._align_hybrid_block_size(vllm_config, AttentionBackend)

    @classmethod
    @override
    def support_hybrid_kv_cache(cls) -> bool:
        return True

    @classmethod
    @override
    def get_attn_backend_cls(
        cls,
        selected_backend: AttentionBackendEnum,
        attn_selector_config: AttentionSelectorConfig,
        num_heads: int | None = None,
    ) -> str:
        raise NotImplementedError(
            "innergate-opt-vllm runs attention inside the extension, so vLLM selects no backend"
        )

    @classmethod
    @override
    def get_device_total_memory(cls, device_id: int = 0) -> int:
        raise NotImplementedError(
            "innergate-opt-vllm sizes KV through FuriosaWorker.determine_available_memory"
        )

    @classmethod
    @override
    def is_pin_memory_available(cls) -> bool:
        return False

    @override
    def is_sleep_mode_available(self) -> bool:
        # The worker drops and loads the engine's weights and cache; vLLM's allocator holds neither.
        return True

    @classmethod
    @override
    def num_compute_units(cls, device_id: int = 0) -> int:
        # vLLM's sampler kernels size their grids by this; they run on the host's threads.
        return torch.get_num_threads()

    @classmethod
    @override
    def set_device(cls, device: torch.device) -> None:
        # The model runner opens the device when loading the model.
        pass

    @classmethod
    @override
    def manual_seed_all(cls, seed: int) -> None:
        # The device draws no random numbers; vLLM seeds the host generators that sampling uses.
        pass

    @classmethod
    @override
    def inference_mode(cls) -> torch.autograd.grad_mode.inference_mode:
        return torch.inference_mode(mode=True)

    @classmethod
    @override
    def validate_request(
        cls, processed_inputs: EngineInput, params: SamplingParams | PoolingParams
    ) -> None:
        # The engine's calls take token IDs and return each row's next token, not its scores.
        from vllm.exceptions import VLLMValidationError
        from vllm.sampling_params import SamplingParams

        from innergate_opt_vllm.generation import drawn, greedy

        if isinstance(params, SamplingParams) and not (drawn if cls.draws else greedy)(params):
            # vLLM answers any other exception with an empty HTTP 500.
            raise VLLMValidationError(
                "this model is served with temperature, top-p, top-k, min-p, seed, JSON answers and forced tool calls, but without "
                + "logprobs, penalties or other logit changes"
                if cls.draws
                else "innergate-opt-vllm serves only greedy decoding (temperature 0), without logprobs or "
                + "logit changes, so no forced tool call or JSON answer either",
                parameter="sampling_params",
            )
        if processed_inputs["type"] == "embeds":
            raise Refused("prompt_embeds", "takes token IDs, not prompt embeddings")


def chunked_prompts(scheduler: SchedulerConfig) -> None:
    """End unfinished pieces of a prompt on the engine's chunk boundaries, when a step has room for a
    chunk beside every decoding sequence; with less room such a piece could wait forever."""
    from innergate_opt_vllm import scheduling

    if scheduler.max_num_batched_tokens < scheduling.CHUNK + scheduler.max_num_seqs:
        return
    if scheduler.scheduler_cls is None:
        scheduler.scheduler_cls = (
            scheduling.AsyncChunkedScheduler
            if scheduler.async_scheduling
            else scheduling.ChunkedScheduler
        )


def recurrent_state(model: ModelConfig, cache: CacheConfig) -> None:
    """Refuse recurrent layouts the engine cannot read and pin its float32 state dtypes."""
    if model.hf_text_config.model_type not in (
        "mamba",
        "mamba2",
        "bamba",
        "qwen4_moe_text",
        "mistral5_text",
    ):
        return
    if model.hf_text_config.model_type in ("mamba2", "bamba"):
        from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first

        if is_conv_state_dim_first():
            raise ValueError("recurrent models require the SD SSM conv state layout")
    if any(
        dtype not in ("auto", "float32")
        for dtype in (cache.mamba_cache_dtype, cache.mamba_ssm_cache_dtype)
    ):
        raise ValueError("innergate-opt-vllm requires float32 recurrent state")
    cache.mamba_cache_dtype = "float32"
    cache.mamba_ssm_cache_dtype = "float32"
