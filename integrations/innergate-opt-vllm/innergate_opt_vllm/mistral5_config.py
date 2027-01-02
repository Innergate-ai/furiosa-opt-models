"""The config of NemoChonk Nano's text model as vLLM reads it (innergate, 2026-12-30).

The checkpoint comes with Mistral's `params.json`, which neither Transformers nor this vLLM knows. `config` turns it into a
`config.json`; `python -m innergate_opt_vllm.mistral5_config MODEL_DIR FOLDER` makes a folder with it and links to the
checkpoint's files, which the server loads.
"""

from __future__ import annotations

import inspect
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING

from transformers.configuration_utils import PreTrainedConfig

if TYPE_CHECKING:
    from vllm.config import VllmConfig


class Mistral5TextConfig(PreTrainedConfig):
    model_type = "mistral5_text"

    def __init__(
        self,
        vocab_size: int = 262144,
        hidden_size: int = 3072,
        num_hidden_layers: int = 40,
        num_attention_heads: int = 16,
        num_key_value_heads: int = 1,
        head_dim: int = 256,
        max_position_embeddings: int = 1048576,
        layer_types: list[str] | None = None,
        num_experts: int = 512,
        **kwargs: object,
    ) -> None:
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim
        self.max_position_embeddings = max_position_embeddings
        self.layer_types = layer_types
        self.num_experts = num_experts
        super().__init__(**kwargs)


def config(params: dict) -> dict:
    """`config.json` of a checkpoint's `params.json`. A layer is a mixer with the feed-forward after it, if it has one:
    the pattern's `*` are attentions, its `M` recurrences."""
    mixers = [letter for letter in params["hybrid_layer_pattern"] if letter in "M*"]
    return {
        "architectures": ["Mistral5ForCausalLM"],
        "model_type": Mistral5TextConfig.model_type,
        "dtype": "bfloat16",
        "vocab_size": params["vocab_size"],
        "hidden_size": params["dim"],
        "num_hidden_layers": len(mixers),
        "num_attention_heads": params["n_heads"],
        "num_key_value_heads": params["n_kv_heads"],
        "head_dim": params["head_dim"],
        "max_position_embeddings": params["max_position_embeddings"],
        "layer_types": ["full_attention" if m == "*" else "linear_attention" for m in mixers],
        "num_experts": params["moe"]["num_experts"],
        "bos_token_id": 1,
        "eos_token_id": 2,
        "tie_word_embeddings": params["tied_embeddings"],
        # What the engine reads.
        "hybrid_layer_pattern": params["hybrid_layer_pattern"],
        "max_forget": params["residual"]["wide_residual"]["retention"]["max_forget"],
    }


def folder(model: Path, to: Path) -> None:
    """Makes `to`, or brings it up to date: `config.json`, and links to `model`'s files."""
    text = json.dumps(config(json.loads((model / "params.json").read_text())), indent=1)
    to.mkdir(parents=True, exist_ok=True)
    (to / "config.json").write_text(text)
    # Not `params.json`: vLLM would read it in place of `config.json`, and refuse its quantization.
    names = ["tekken.json", "consolidated.safetensors.index.json"]
    names += sorted(set(json.loads((model / names[1]).read_text())["weight_map"].values()))
    for name in names:
        link = to / name
        if link.is_symlink():
            link.unlink()
        link.symlink_to((model / name).resolve(strict=True))


def fit_grammar() -> None:
    """Lets vLLM 0.31's Mistral parser call mistral-common 1.13, the first that knows this model's reasoning efforts: its
    `get_lark_from_jinja` got a required argument, `force_tool_names`, that vLLM does not give, and no longer takes a named
    tool as the mode. As mistral-common does itself: a named tool is required, alone and by its name; otherwise names are
    not forced. Drop it with a vLLM that gives the argument."""
    from mistral_common.protocol.instruct.tool_calls import ToolChoiceEnum
    from mistral_common.guidance.grammar_factory import GrammarFactory

    given = GrammarFactory.get_lark_from_jinja
    argument = inspect.signature(given).parameters.get("force_tool_names")
    if argument is None or argument.default is not inspect.Parameter.empty:
        return

    def fitted(self, *, mode, tools, force_tool_names: bool = False, **kwargs) -> str:  # noqa: ANN001, ANN003
        if (named := getattr(mode, "function", None)) is not None:
            tools = [tool for tool in tools or [] if tool.function.name == named.name]
            mode, force_tool_names = ToolChoiceEnum.required, True
        return given(self, mode=mode, tools=tools, force_tool_names=force_tool_names, **kwargs)

    GrammarFactory.get_lark_from_jinja = fitted


def quick_parsers() -> None:
    """Lets vLLM 0.31's parsers share the patterns of the tokens they drop. It compiles one for each of a tokenizer's special
    tokens, about 1,000 here, for every parser, and makes two parsers for a chat: 100 ms of the API server's only thread, so
    chats sent together reached the chips one by one. Nothing writes to what is shared."""
    from vllm.parser.engine import streaming_parser_engine as engine

    given = engine._build_drop_info
    made: dict[tuple, tuple] = {}

    def shared(config, tokenizer):  # noqa: ANN001, ANN202
        terminals = tuple((t.name, t.pattern.pattern, t.is_literal, t.literal) for t in config.terminal_defs)
        texts = (config.token_id_terminals.values(), config.terminal_literals, config.preserve_tokens)
        key = (id(tokenizer), terminals, *(frozenset(part) for part in texts))
        if key not in made:
            if len(made) >= 64:
                made.clear()
            # With the tokenizer, so that no other one gets its id.
            made[key] = (given(config, tokenizer), tokenizer)
        return made[key][0]

    engine._build_drop_info = shared


def free_chat() -> None:
    """Lets chat without a grammar where the grammar asks nothing: vLLM's Mistral parser gives every request one, though
    with a free choice of tools and no JSON it takes any text, only shaping the calls the model makes anyway. A grammar
    costs every step some work, and the engine reads all scores for it. Where one stays, its JSON comes on [`one_line`]."""
    from vllm.parser.mistral import MistralParser

    from innergate_opt_vllm.guide import one_line

    given = MistralParser.adjust_request

    def adjust_request(self, request):  # noqa: ANN001, ANN202
        form = getattr(request, "response_format", None)
        free = (
            getattr(request, "structured_outputs", None) is None
            and (form is None or form.type == "text")
            and getattr(request, "tool_choice", None) in (None, "auto", "none")
        )
        request = given(self, request)
        if free and getattr(request, "_grammar_from_parser", False):
            request.structured_outputs = None
        given_rules = getattr(request, "structured_outputs", None)
        if given_rules is not None and given_rules.grammar and getattr(request, "_grammar_from_parser", False):
            given_rules.grammar = one_line(given_rules.grammar)
        return request

    MistralParser.adjust_request = adjust_request


if __name__ == "__main__":
    folder(Path(sys.argv[1]), Path(sys.argv[2]))


def name_draft_layer() -> None:
    """Tells vLLM that NemoChonk's checkpoint has a draft layer: it takes `method: mtp` only for models on a list of its own,
    which it keeps in this function."""
    from vllm.config.speculative import SpeculativeConfig

    known = SpeculativeConfig.hf_config_override

    def override(hf_config: PreTrainedConfig) -> PreTrainedConfig:
        if hf_config.model_type == "mistral5_text":
            # One layer, run once a guess.
            hf_config.model_type = "mtp"
            hf_config.update({"n_predict": 1})
            return hf_config
        return known(hf_config)

    SpeculativeConfig.hf_config_override = staticmethod(override)


def guess_ahead(vllm_config: VllmConfig) -> None:
    """Takes `--speculative-config` over for the engine, whose chips guess tokens and take wrong ones back themselves,
    the recurrent states included. vLLM's scheduler keeps planning one token a call, without drafts: the engine hands
    it the tokens of a step one after the other. Refuses what the engine would not honor."""
    from innergate_opt_vllm.admission import Refused

    settings = vllm_config.speculative_config
    if settings is None:
        return
    if settings.method != "mtp":
        raise Refused("speculative_config.method", "guesses NemoChonk's tokens with its own draft layer only: method=mtp")
    target = vllm_config.model_config
    if settings.model not in (None, target.model, target.model_weights):
        raise Refused("speculative_config.model", "takes no other draft model for NemoChonk than the checkpoint's own layer")
    count = settings.num_speculative_tokens
    if count is None or not 1 <= count <= 3:
        raise Refused("speculative_config.num_speculative_tokens", "guesses 1 to 3 tokens a step for NemoChonk")
    if settings.rejection_sample_method != "standard":
        raise Refused(
            "speculative_config.rejection_sample_method",
            "requires speculative_config.rejection_sample_method=standard",
        )
    if settings.uses_dynamic_speculative_decoding():
        raise Refused(
            "speculative_config.num_speculative_tokens_per_batch_size",
            "takes no num_speculative_tokens_per_batch_size for NemoChonk: the engine guesses with up to 4 users a chip",
        )
    os.environ["NEMO_GUESS_TOKENS"] = str(count)
    vllm_config.speculative_config = None
    count_guesses(count)


def count_guesses(count: int) -> None:
    """vLLM's metrics have the counters of guessed tokens although its scheduler guesses none; `scheduling` fills them."""
    from vllm.v1.metrics.loggers import PrometheusStatLogger
    from vllm.v1.spec_decode.metrics import SpecDecodingProm

    class Guesses(SpecDecodingProm):
        def __init__(self, speculative_config: object, *args: object, **kwargs: object) -> None:
            super().__init__(speculative_config or SimpleNamespace(num_speculative_tokens=count), *args, **kwargs)

    PrometheusStatLogger._spec_decoding_cls = Guesses
