"""Runtime Skills are role-scoped progressive-disclosure prompt packages."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, cast

import pytest
from langchain.agents.middleware import ModelResponse
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import SystemMessage

from livinit_agent.contracts.design import ArtifactProvenance
from livinit_agent.designer import (
    AnswerRequest,
    DesignAnswer,
    LangChainDesigner,
    NewDesignProposal,
    NewDesignRequest,
)
from livinit_agent.runtime_skills import (
    RuntimeSkillRegistry,
    SkillAccessError,
    SkillAdvertisementMiddleware,
    SkillConfigurationError,
    build_runtime_skill_registry,
)

from .factories import in_memory_catalog


def _write_skill(root: Path, directory: str, name: str, description: str, body: str) -> None:
    skill = root / directory / "SKILL.md"
    skill.parent.mkdir(parents=True)
    skill.write_text(
        f"---\nname: {name}\ndescription: {description}\n---\n\n{body}\n",
        encoding="utf-8",
    )


def _registry(tmp_path: Path) -> RuntimeSkillRegistry:
    _write_skill(
        tmp_path,
        "architect/design-brief",
        "design-brief",
        "Turn a room brief into explicit Design Requirements.",
        "Derive stable requirements before making a Design Plan.",
    )
    _write_skill(
        tmp_path,
        "spatial/room-placement",
        "room-placement",
        "Place selected Product Instances inside a trusted Room Model.",
        "Propose placements but do not validate or mint identities.",
    )
    return RuntimeSkillRegistry.from_sources(
        [tmp_path],
        {
            "architect": ("design-brief",),
            "asset_curator": (),
            "spatial_planner": ("room-placement",),
            "design_reviewer": (),
        },
    )


def test_allowed_skill_loads_full_instructions_and_records_a_digest(tmp_path: Path) -> None:
    registry = _registry(tmp_path)
    loader = registry.loader_for("architect")

    assert loader.advertisement() == (
        "Available Skills (load one by exact name only when its guidance is useful):\n"
        "- design-brief: Turn a room brief into explicit Design Requirements."
    )

    instructions = loader.load("design-brief")

    assert "Derive stable requirements" in instructions
    assert "description:" not in instructions
    assert [(skill.name, skill.digest) for skill in loader.loaded_skills] == [
        (
            "design-brief",
            hashlib.sha256(
                (tmp_path / "architect/design-brief/SKILL.md").read_bytes()
            ).hexdigest(),
        )
    ]


@pytest.mark.parametrize("skill_name", ["room-placement", "does-not-exist", "../../.env"])
def test_unknown_or_wrong_role_skill_is_denied_without_filesystem_lookup(
    tmp_path: Path, skill_name: str
) -> None:
    loader = _registry(tmp_path).loader_for("architect")

    with pytest.raises(SkillAccessError):
        loader.load(skill_name)

    assert loader.loaded_skills == ()


def test_load_skill_tool_returns_a_safe_denial_and_records_the_allowed_load(tmp_path: Path) -> None:
    loader = _registry(tmp_path).loader_for("architect")
    load_skill = loader.tool()

    assert "Derive stable requirements" in load_skill.invoke({"name": "design-brief"})
    assert "Skill access denied" in load_skill.invoke({"name": "room-placement"})
    assert [skill.name for skill in loader.loaded_skills] == ["design-brief"]


def test_middleware_advertises_metadata_without_full_instructions(tmp_path: Path) -> None:
    loader = _registry(tmp_path).loader_for("architect")
    middleware = SkillAdvertisementMiddleware(loader)
    seen: list[SystemMessage] = []

    class _Request:
        system_message = SystemMessage(content="Base instructions.")

        def override(self, *, system_message: SystemMessage) -> object:
            seen.append(system_message)
            return self

    request = _Request()
    response = cast(ModelResponse[Any], object())
    assert middleware.wrap_model_call(cast(Any, request), lambda received: response) is response
    advertised = str(seen[0].content)
    assert "design-brief" in advertised
    assert "Derive stable requirements" not in advertised


def test_shipped_project_skills_define_one_allowed_skill_for_each_specialist() -> None:
    registry = build_runtime_skill_registry()

    assert "design-planning" in registry.loader_for("architect").advertisement()
    assert "catalog-curation" in registry.loader_for("asset_curator").advertisement()
    assert "room-placement" in registry.loader_for("spatial_planner").advertisement()
    assert "review-evidence" in registry.loader_for("design_reviewer").advertisement()


def test_designer_adds_only_the_role_bound_loader_to_static_tools(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: list[dict[str, Any]] = []

    class _Agent:
        def __init__(self, response: object) -> None:
            self._response = response

        def invoke(self, payload: object) -> dict[str, object]:
            return {"structured_response": self._response}

    responses = iter(
        [
            DesignAnswer(answer="ok", evidence=[]),
            NewDesignProposal(design_direction="warm"),
        ]
    )

    def fake_create_agent(**kwargs: Any) -> _Agent:
        captured.append(kwargs)
        return _Agent(next(responses))

    monkeypatch.setattr("livinit_agent.designer.create_agent", fake_create_agent)
    designer = LangChainDesigner(cast(BaseChatModel, object()), in_memory_catalog())

    assert designer.answer(AnswerRequest(message="hi", room_summary="empty room")).answer == "ok"
    designer.propose_new_design(NewDesignRequest(message="design", room_summary="empty room"))

    answer_tools = [tool.name for tool in captured[0]["tools"]]
    new_design_tools = [tool.name for tool in captured[1]["tools"]]
    assert answer_tools == ["load_skill"]
    assert new_design_tools == ["search_products", "get_product_details", "load_skill"]


def test_designer_exposes_loaded_skill_digests_for_provenance_and_tracing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _Agent:
        def invoke(self, payload: object) -> dict[str, object]:
            captured_tool.invoke({"name": "design-planning"})
            return {"structured_response": DesignAnswer(answer="ok", evidence=[])}

    captured_tool: Any

    def fake_create_agent(**kwargs: Any) -> _Agent:
        nonlocal captured_tool
        captured_tool = kwargs["tools"][-1]
        return _Agent()

    monkeypatch.setattr("livinit_agent.designer.create_agent", fake_create_agent)
    designer = LangChainDesigner(cast(BaseChatModel, object()), in_memory_catalog())

    designer.answer(AnswerRequest(message="hi", room_summary="empty room"))

    trace = designer.latest_skill_trace
    assert trace is not None
    assert trace.role == "architect"
    assert [skill.name for skill in trace.loaded_skills] == ["design-planning"]
    assert len(trace.loaded_skills[0].digest) == 64
    provenance = ArtifactProvenance(
        run_id="run-1",
        producer="architect",
        attempt=1,
        loaded_skills=list(trace.loaded_skills),
    )
    assert provenance.loaded_skills == list(trace.loaded_skills)


def test_startup_rejects_duplicate_names_missing_allowlist_skills_and_bad_metadata(
    tmp_path: Path,
) -> None:
    _write_skill(tmp_path, "one", "duplicated", "First.", "one")
    _write_skill(tmp_path, "two", "duplicated", "Second.", "two")
    with pytest.raises(SkillConfigurationError, match="duplicate"):
        RuntimeSkillRegistry.from_sources(
            [tmp_path],
            {
                "architect": ("duplicated",),
                "asset_curator": (),
                "spatial_planner": (),
                "design_reviewer": (),
            },
        )

    missing = tmp_path / "missing" / "SKILL.md"
    missing.parent.mkdir(parents=True)
    missing.write_text("---\nname: missing-description\n---\n\nbody\n", encoding="utf-8")
    with pytest.raises(SkillConfigurationError, match="description"):
        RuntimeSkillRegistry.from_sources(
            [missing.parent],
            {"architect": (), "asset_curator": (), "spatial_planner": (), "design_reviewer": ()},
        )

    _write_skill(tmp_path, "valid-skill", "valid-skill", "Valid.", "body")
    with pytest.raises(SkillConfigurationError, match="unknown Skill"):
        RuntimeSkillRegistry.from_sources(
            [tmp_path / "valid-skill"],
            {
                "architect": ("not-loaded",),
                "asset_curator": (),
                "spatial_planner": (),
                "design_reviewer": (),
            },
        )


def test_startup_rejects_a_name_that_does_not_match_its_skill_directory(tmp_path: Path) -> None:
    _write_skill(tmp_path, "directory-name", "other-name", "Description.", "instructions")

    with pytest.raises(SkillConfigurationError, match="parent directory"):
        RuntimeSkillRegistry.from_sources(
            [tmp_path],
            {
                "architect": (),
                "asset_curator": (),
                "spatial_planner": (),
                "design_reviewer": (),
            },
        )
