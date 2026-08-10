"""Deterministic top-down Preview of a verified Candidate Design.

Ordinary Python (no seam, no model): it renders the Candidate's Room outline and each
Product Instance footprint as a top-down SVG and returns it as a self-contained
``data:`` image reference. The output depends only on the Candidate's facts, and
Product Instances are drawn in a canonical id order so the source ordering of the
entities never changes the rendered layout. The graph runs this only after factual
Validation, the operation diff, and replay verification succeed, and treats any
failure as non-blocking evidence (see ``docs/ARCHITECTURE.md``).
"""

from __future__ import annotations

import base64

from livinit_agent.contracts.io import PreviewResult
from livinit_agent.contracts.studio import StudioDesignDocument
from livinit_agent.domain.geometry import footprint

_SCALE = 100.0  # pixels per metre


def _render_svg(candidate: StudioDesignDocument) -> str:
    width, depth = candidate.room.geometry.room_area
    w_px = width * _SCALE
    h_px = depth * _SCALE
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w_px:.2f} {h_px:.2f}">',
        f'<rect x="0" y="0" width="{w_px:.2f}" height="{h_px:.2f}" '
        f'fill="#ffffff" stroke="#222222" stroke-width="2"/>',
    ]
    # Canonical id order: the source ordering of entities never affects the render.
    for entity_id in sorted(candidate.entities):
        entity = candidate.entities[entity_id]
        polygon = footprint(
            entity.transform.position,
            entity.transform.rotation,
            entity.transform.scale,
            width=entity.asset_snapshot.width,
            depth=entity.asset_snapshot.depth,
        )
        # Flip Y so +Y (room "up") renders toward the top of the image.
        points = " ".join(
            f"{x * _SCALE:.2f},{(depth - y) * _SCALE:.2f}" for x, y in polygon
        )
        parts.append(f'<polygon points="{points}" fill="#cfd8dc" stroke="#37474f"/>')
    parts.append("</svg>")
    return "".join(parts)


def top_down_preview(candidate: StudioDesignDocument) -> PreviewResult:
    """Render the verified Candidate as a deterministic top-down ``data:`` image."""
    svg = _render_svg(candidate)
    encoded = base64.b64encode(svg.encode("utf-8")).decode("ascii")
    return PreviewResult(status="ok", image_ref=f"data:image/svg+xml;base64,{encoded}")
