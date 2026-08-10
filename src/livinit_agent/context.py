"""Bounded projections of the baseline for model-visible context.

The Context Builder sends the model only compact, relevant facts — never the whole
Studio document, raw Product rows, retrieval scores, or credentials (see
``docs/ARCHITECTURE.md``).
"""

from __future__ import annotations

from livinit_agent.contracts.studio import StudioDesignDocument


def room_summary(document: StudioDesignDocument) -> str:
    """A one-line, compact description of the current room and its contents."""
    geometry = document.room.geometry
    width, depth = geometry.room_area
    return (
        f"{width:g}m x {depth:g}m rectangular room, wall height {geometry.wall_height:g}m, "
        f"{len(document.entities)} product instance(s), "
        f"{len(geometry.room_doors)} door(s), {len(geometry.room_windows)} window(s)"
    )
