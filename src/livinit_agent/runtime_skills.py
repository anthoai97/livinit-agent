"""Trusted, role-scoped runtime Skills for LangChain specialists.

This is deliberately a small project-owned progressive-disclosure mechanism. It
parses only local read-only ``SKILL.md`` files at startup, advertises metadata to a
role, and exposes full instructions through one role-bound tool. It is not a
generic Skill platform and never changes an agent's tool authorization.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

from langchain.agents.middleware import AgentMiddleware, ModelRequest, ModelResponse
from langchain_core.messages import SystemMessage
from langchain_core.tools import BaseTool, tool

from livinit_agent.contracts.design import LoadedSkill

SpecialistRole = Literal["architect", "asset_curator", "spatial_planner", "design_reviewer"]
_ROLES: frozenset[SpecialistRole] = frozenset(
    {"architect", "asset_curator", "spatial_planner", "design_reviewer"}
)
_PROJECT_SKILLS_ROOT = Path(__file__).resolve().parents[2] / "skills"
_DEFAULT_ALLOWLISTS: dict[SpecialistRole, tuple[str, ...]] = {
    "architect": ("design-planning",),
    "asset_curator": ("catalog-curation",),
    "spatial_planner": ("room-placement",),
    "design_reviewer": ("review-evidence",),
}
_SKILL_NAME = re.compile(r"[a-z][a-z0-9-]*\Z")


class SkillConfigurationError(ValueError):
    """Project-owned Skill files or role allowlists are invalid at startup."""


class SkillAccessError(ValueError):
    """A specialist requested an unknown or unauthorized Skill name."""


@dataclass(frozen=True)
class RuntimeSkill:
    """Trusted parsed metadata and full instructions for one local ``SKILL.md``."""

    name: str
    description: str
    instructions: str
    digest: str


@dataclass(frozen=True)
class RuntimeSkillTrace:
    """The loaded-Skill evidence from one specialist invocation.

    An Orchestrator can copy ``loaded_skills`` directly into its Design Artifact
    provenance or an observability trace. The record is invocation-local and does
    not persist Skills, prompts, or transcripts.
    """

    role: SpecialistRole
    loaded_skills: tuple[LoadedSkill, ...]


def _frontmatter_and_body(text: str, path: Path) -> tuple[dict[str, str], str]:
    if not text.startswith("---\n"):
        raise SkillConfigurationError(f"Skill {path} must start with YAML frontmatter.")
    header, delimiter, remaining = text[4:].partition("---\n")
    if not delimiter:
        raise SkillConfigurationError(f"Skill {path} must close its YAML frontmatter.")
    metadata: dict[str, str] = {}
    for line in header.splitlines():
        key, separator, value = line.partition(":")
        if not separator or not key or not value.strip():
            raise SkillConfigurationError(f"Skill {path} has invalid metadata.")
        if key in metadata:
            raise SkillConfigurationError(f"Skill {path} defines duplicate metadata {key!r}.")
        parsed_value = value.strip()
        if len(parsed_value) >= 2 and parsed_value[0] == parsed_value[-1] in {"'", '"'}:
            parsed_value = parsed_value[1:-1]
        metadata[key] = parsed_value
    return metadata, remaining.strip()


def _read_skill(path: Path) -> RuntimeSkill:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise SkillConfigurationError(f"Could not read Skill {path}.") from exc
    metadata, instructions = _frontmatter_and_body(text, path)
    name = metadata.get("name")
    description = metadata.get("description")
    if not name:
        raise SkillConfigurationError(f"Skill {path} is missing name metadata.")
    if not _SKILL_NAME.fullmatch(name):
        raise SkillConfigurationError(f"Skill {path} has an invalid name {name!r}.")
    if path.parent.name != name:
        raise SkillConfigurationError(
            f"Skill {path} name {name!r} must match its parent directory."
        )
    if not description:
        raise SkillConfigurationError(f"Skill {path} is missing description metadata.")
    if not instructions:
        raise SkillConfigurationError(f"Skill {path} has no instructions.")
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return RuntimeSkill(
        name=name,
        description=description,
        instructions=instructions,
        digest=digest,
    )


@dataclass(frozen=True)
class RuntimeSkillRegistry:
    """An immutable set of validated local Skills and role allowlists."""

    _skills: Mapping[str, RuntimeSkill]
    _allowlists: Mapping[SpecialistRole, tuple[str, ...]]

    @classmethod
    def from_sources(
        cls,
        sources: Iterable[Path],
        allowlists: Mapping[SpecialistRole, tuple[str, ...]],
    ) -> RuntimeSkillRegistry:
        source_paths = tuple(Path(source).resolve() for source in sources)
        skills: dict[str, RuntimeSkill] = {}
        for source in source_paths:
            if not source.is_dir():
                raise SkillConfigurationError(f"Skill source {source} is not a directory.")
            for path in sorted(source.rglob("SKILL.md")):
                skill = _read_skill(path)
                if skill.name in skills:
                    raise SkillConfigurationError(
                        f"Skill source contains duplicate name {skill.name!r}."
                    )
                skills[skill.name] = skill

        if set(allowlists) != _ROLES:
            raise SkillConfigurationError(
                "Skill allowlists must define every specialist role exactly once."
            )
        validated_allowlists: dict[SpecialistRole, tuple[str, ...]] = {}
        for role, names in allowlists.items():
            if len(names) != len(set(names)):
                raise SkillConfigurationError(f"Skill allowlist for {role} contains duplicates.")
            unknown = set(names) - set(skills)
            if unknown:
                raise SkillConfigurationError(
                    f"Skill allowlist for {role} contains unknown Skill {sorted(unknown)[0]!r}."
                )
            validated_allowlists[role] = tuple(names)
        return cls(_skills=skills, _allowlists=validated_allowlists)

    def loader_for(self, role: SpecialistRole) -> SkillLoader:
        return SkillLoader(role=role, skills=self._skills, allowed_names=self._allowlists[role])


def build_runtime_skill_registry() -> RuntimeSkillRegistry:
    """Load the project's fixed, read-only Skill packages at runtime startup."""
    return RuntimeSkillRegistry.from_sources([_PROJECT_SKILLS_ROOT], _DEFAULT_ALLOWLISTS)


class SkillLoader:
    """One specialist invocation's authorized view and load record."""

    def __init__(
        self,
        *,
        role: SpecialistRole,
        skills: Mapping[str, RuntimeSkill],
        allowed_names: tuple[str, ...],
    ) -> None:
        self._role = role
        self._skills = skills
        self._allowed_names = allowed_names
        self._loaded: list[LoadedSkill] = []

    @property
    def loaded_skills(self) -> tuple[LoadedSkill, ...]:
        return tuple(self._loaded)

    def advertisement(self) -> str:
        """Return only the permitted Skill names and descriptions."""
        if not self._allowed_names:
            return "No runtime Skills are available for this specialist."
        lines = ["Available Skills (load one by exact name only when its guidance is useful):"]
        lines.extend(f"- {name}: {self._skills[name].description}" for name in self._allowed_names)
        return "\n".join(lines)

    def load(self, name: str) -> str:
        """Return trusted full instructions without interpreting names as paths."""
        if name not in self._allowed_names:
            raise SkillAccessError(f"Skill {name!r} is not allowed for {self._role}.")
        skill = self._skills[name]
        loaded = LoadedSkill(name=skill.name, digest=skill.digest)
        if loaded not in self._loaded:
            self._loaded.append(loaded)
        return skill.instructions

    def tool(self) -> BaseTool:
        """Create the one static loader Tool available to this specialist invocation."""

        @tool
        def load_skill(name: str) -> str:
            """Load full instructions for an advertised runtime Skill by exact name."""
            try:
                return self.load(name)
            except SkillAccessError as exc:
                return f"Skill access denied: {exc}"

        return load_skill


class SkillAdvertisementMiddleware(AgentMiddleware):
    """Append role-approved metadata to the system prompt before each model call."""

    def __init__(self, loader: SkillLoader) -> None:
        self._advertisement = loader.advertisement()

    def wrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], ModelResponse],
    ) -> ModelResponse:
        system_message = request.system_message
        if system_message is None:
            raise SkillConfigurationError("The Skill middleware requires a system prompt.")
        content: list[str | dict[Any, Any]] = []
        content.extend(cast(dict[str, Any], block) for block in system_message.content_blocks)
        content.append({"type": "text", "text": self._advertisement})
        system_message = SystemMessage(content=content)
        return handler(request.override(system_message=system_message))
