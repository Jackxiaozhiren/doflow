"""Conditionally bundle the built SPA without breaking clean editable installs.

Editable installs must succeed in a fresh clone where ``frontend/dist`` does not
exist. Standard wheel/sdist builds inject the directory only when present; release
builds can set ``DOFLOW_REQUIRE_WEB_DIST=1`` to fail fast if the frontend was not
built.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from hatchling.builders.hooks.plugin.interface import BuildHookInterface

REQUIRE_ENV = "DOFLOW_REQUIRE_WEB_DIST"


class CustomBuildHook(BuildHookInterface):
    """Hatch hook that adds frontend/dist only for standard builds."""

    def initialize(self, version: str, build_data: dict[str, Any]) -> None:
        if version != "standard":
            return
        root = Path(self.root)
        dist_dir = root / "frontend" / "dist"
        destination = "doflow/web_dist" if self.target_name == "wheel" else "frontend/dist"
        if not dist_dir.is_dir():
            if os.environ.get(REQUIRE_ENV) == "1":
                raise FileNotFoundError(
                    f"{dist_dir} is missing; run `npm run build` in frontend/ before "
                    f"packaging, or unset {REQUIRE_ENV}."
                )
            return
        force_include = build_data.setdefault("force_include", {})
        force_include[str(dist_dir)] = destination
