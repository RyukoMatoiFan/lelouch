"""Parse natural language requests into structured HarvestRequest objects."""

from __future__ import annotations

import math
import json
from typing import TYPE_CHECKING

from ..models.harvest import HarvestRequest

if TYPE_CHECKING:
    from ..llm_client import LLMClient

PARSE_SYSTEM_PROMPT = """\
You are a request parser for a video harvesting tool. Parse the user's natural \
language request into structured data.

Extract:
- target_duration: number of seconds of footage wanted. Convert minutes to seconds \
(e.g. "5 minutes" -> 300). If no duration is specified, default to 60.
- content_criteria: list of visual/content characteristics to search and match against. \
Be specific - split compound descriptions into separate criteria.
- style_criteria: technical requirements like resolution, quality, aspect ratio (object, \
can be empty).
- constraints: any other constraints like platform preference, max single video length, \
etc. (object, can be empty).

Return ONLY valid JSON, no markdown fences:
{
    "target_duration": 150.0,
    "content_criteria": ["2D anime", "blonde girls"],
    "style_criteria": {},
    "constraints": {}
}"""


class RequestParser:
    """Parse natural language requests into HarvestRequest via LLM."""

    def __init__(self, llm_client: LLMClient):
        self.llm = llm_client

    def parse(self, user_input: str) -> HarvestRequest:
        """Parse natural speech into a structured HarvestRequest.

        Examples of user input:
          "I want 150 seconds of 2D anime blonde girls"
          "get me 60s of drone footage over mountains, at least 720p"
          "find 5 minutes of funny cat compilation videos"
        """
        try:
            data = self.llm.generate_json(user_input, system_prompt=PARSE_SYSTEM_PROMPT)
        except json.JSONDecodeError:
            data = {}
        if not isinstance(data, dict):
            data = {}
        value = data.get("target_duration")
        try:
            duration = float(str(value).strip().lower().removesuffix("s"))
        except ValueError:
            duration = 60.0
        criteria = data.get("content_criteria")
        style = data.get("style_criteria")
        constraints = data.get("constraints")

        return HarvestRequest(
            description=user_input,
            target_duration=duration if math.isfinite(duration) and duration > 0 else 60.0,
            content_criteria=[c for c in criteria if isinstance(c, str)] if isinstance(criteria, list) else [],
            style_criteria=style if isinstance(style, dict) else {},
            constraints=constraints if isinstance(constraints, dict) else {},
        )
