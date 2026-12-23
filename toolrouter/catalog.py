"""Tool definitions and a catalog that holds them."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Iterator


@dataclass(frozen=True)
class Tool:
    """One tool an agent can call.

    ``name`` must be unique in a catalog. ``description`` is what a retriever
    reads, so it should say what the tool does and when to use it.
    ``tags`` and ``owner`` are optional metadata used by the linter and reports.
    """

    name: str
    description: str
    tags: tuple[str, ...] = field(default_factory=tuple)
    owner: str | None = None

    def search_text(self) -> str:
        """Text a retriever indexes: name words, description and tags."""
        name_words = self.name.replace("_", " ").replace("-", " ").replace(".", " ")
        return " ".join([name_words, self.description, " ".join(self.tags)])


class ToolCatalog:
    """An ordered, name-unique collection of tools."""

    def __init__(self, tools: Iterable[Tool] = ()) -> None:
        self._tools: dict[str, Tool] = {}
        for tool in tools:
            self.add(tool)

    def add(self, tool: Tool) -> None:
        if tool.name in self._tools:
            raise ValueError(f"duplicate tool name: {tool.name!r}")
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool:
        return self._tools[name]

    def __contains__(self, name: object) -> bool:
        return name in self._tools

    def __iter__(self) -> Iterator[Tool]:
        return iter(self._tools.values())

    def __len__(self) -> int:
        return len(self._tools)

    @classmethod
    def from_json(cls, path: str | Path) -> "ToolCatalog":
        """Load a catalog from a JSON list of ``{name, description, tags?, owner?}``."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        tools = [
            Tool(
                name=item["name"],
                description=item["description"],
                tags=tuple(item.get("tags", ())),
                owner=item.get("owner"),
            )
            for item in data
        ]
        return cls(tools)
