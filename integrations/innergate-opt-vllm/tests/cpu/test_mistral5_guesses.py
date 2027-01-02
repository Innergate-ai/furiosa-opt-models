"""vLLM's `--speculative-config` for NemoChonk: the engine gets the number of guesses, vLLM's scheduler plans none."""

import json
import os
from pathlib import Path

import pytest
from vllm.engine.arg_utils import EngineArgs

from innergate_opt_vllm.mistral5_config import Mistral5TextConfig


@pytest.fixture
def folder(tmp_path: Path, platform_env: None, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The config of the model, without weights; the environment is restored."""
    monkeypatch.setenv("NEMO_GUESS_TOKENS", "")
    config = Mistral5TextConfig(architectures=["Mistral5ForCausalLM"])
    (tmp_path / "config.json").write_text(json.dumps(config.to_dict()))
    return tmp_path


def arguments(folder: Path, settings: dict[str, object]) -> EngineArgs:
    return EngineArgs(
        model=str(folder), skip_tokenizer_init=True, max_model_len=4096, block_size=2048, speculative_config=settings
    )


@pytest.mark.parametrize("count", [1, 2, 3])
def test_engine_guesses(folder: Path, count: int) -> None:
    config = arguments(folder, {"method": "mtp", "num_speculative_tokens": count}).create_engine_config()
    assert os.environ["NEMO_GUESS_TOKENS"] == str(count)
    assert config.speculative_config is None
    assert config.num_lookahead_tokens == 0


@pytest.mark.parametrize(
    "settings",
    [
        {"method": "mtp", "num_speculative_tokens": 4},
        {"method": "ngram", "num_speculative_tokens": 3, "prompt_lookup_max": 3},
    ],
)
def test_refuses_other_guesses(folder: Path, settings: dict[str, object]) -> None:
    with pytest.raises(ValueError, match="NemoChonk"):
        arguments(folder, settings).create_engine_config()
    assert os.environ["NEMO_GUESS_TOKENS"] == ""
