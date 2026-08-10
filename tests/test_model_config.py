"""Issue 10: the tracked model-provider profile configuration.

All tests are deterministic and make no live model call: they resolve profiles from
configuration and exercise the failure boundaries. Provider initialization is proven
to fail cleanly for an unknown provider without importing any provider package.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from livinit_agent.model import (
    DEFAULT_PROFILE,
    ModelConfigError,
    build_chat_model,
    load_profile,
)

_VALID_TOML = """
default = "gemini"

[profiles.openai]
provider = "openai"
model = "gpt-5.5"

[profiles.gemini]
provider = "google_genai"
model = "gemini-3.5-flash-lite"

[profiles.anthropic]
provider = "anthropic"
model = "claude-sonnet-4-6"
"""


@pytest.fixture()
def config_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "llm-providers.toml"
    path.write_text(_VALID_TOML, encoding="utf-8")
    monkeypatch.setenv("LIVINIT_LLM_PROVIDERS_PATH", str(path))
    monkeypatch.delenv("LIVINIT_LLM_PROFILE", raising=False)
    return path


def test_shipped_config_defines_the_three_profiles() -> None:
    # Guards the tracked config/llm-providers.toml (no env override).
    assert load_profile("openai").provider == "openai"
    assert load_profile("gemini").provider == "google_genai"
    assert load_profile("anthropic").provider == "anthropic"


def test_unset_profile_selects_the_default(config_file: Path) -> None:
    profile = load_profile()
    assert profile.name == "gemini"
    assert profile.provider == "google_genai"
    assert profile.model == "gemini-3.5-flash-lite"
    assert DEFAULT_PROFILE == "gemini"


def test_env_selects_each_profile(config_file: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LIVINIT_LLM_PROFILE", "openai")
    assert load_profile().provider == "openai"
    monkeypatch.setenv("LIVINIT_LLM_PROFILE", "anthropic")
    assert load_profile().provider == "anthropic"


def test_unknown_profile_raises_actionable_error(
    config_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LIVINIT_LLM_PROFILE", "does-not-exist")
    with pytest.raises(ModelConfigError) as exc:
        load_profile()
    assert "does-not-exist" in str(exc.value)


def test_missing_config_file_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LIVINIT_LLM_PROVIDERS_PATH", str(tmp_path / "absent.toml"))
    with pytest.raises(ModelConfigError):
        load_profile()


def test_malformed_config_file_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "bad.toml"
    path.write_text("this is = = not valid toml", encoding="utf-8")
    monkeypatch.setenv("LIVINIT_LLM_PROVIDERS_PATH", str(path))
    with pytest.raises(ModelConfigError):
        load_profile()


def test_config_without_profiles_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "empty.toml"
    path.write_text('default = "gemini"\n', encoding="utf-8")
    monkeypatch.setenv("LIVINIT_LLM_PROVIDERS_PATH", str(path))
    with pytest.raises(ModelConfigError):
        load_profile()


def test_provider_initialization_failure_raises_config_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # An unknown provider fails at construction without importing a provider package
    # or making any network/credential call.
    path = tmp_path / "bogus.toml"
    path.write_text(
        'default = "x"\n[profiles.x]\nprovider = "not_a_real_provider"\nmodel = "nope"\n',
        encoding="utf-8",
    )
    monkeypatch.setenv("LIVINIT_LLM_PROVIDERS_PATH", str(path))
    with pytest.raises(ModelConfigError):
        build_chat_model()
