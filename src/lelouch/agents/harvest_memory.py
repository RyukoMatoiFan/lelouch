"""Persistent state and memory for the harvest agent loop."""

from __future__ import annotations

import json
import os
import tempfile
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List

from ..models.harvest import ClipResult, VideoCandidate
from .search import canonicalize_url


@dataclass
class HarvestMemory:
    """Tracks state across harvest iterations to inform future decisions."""

    tried_queries: List[str] = field(default_factory=list)
    found_candidates: List[VideoCandidate] = field(default_factory=list)
    accepted_clips: List[ClipResult] = field(default_factory=list)
    rejected: Dict[str, str] = field(default_factory=dict)  # url -> reason
    _query_to_clips: Dict[str, int] = field(default_factory=dict)  # query -> accepted count
    iteration: int = 0
    total_duration: float = 0.0

    def add_accepted(self, clip: ClipResult, source_query: str = "") -> None:
        """Record an accepted clip."""
        clip.source_url = canonicalize_url(clip.source_url)
        clip.query = source_query or clip.query
        self.accepted_clips.append(clip)
        self.total_duration += clip.duration
        if source_query:
            self._query_to_clips[source_query] = (
                self._query_to_clips.get(source_query, 0) + 1
            )

    def add_rejected(self, url: str, reason: str) -> None:
        """Record a rejected candidate."""
        self.rejected[canonicalize_url(url)] = reason

    def is_url_seen(self, url: str) -> bool:
        """Check if we already tried this URL."""
        return canonicalize_url(url) in self.seen_urls

    @property
    def seen_urls(self) -> set[str]:
        return ({c.url for c in self.found_candidates}
                | set(self.rejected) | {c.source_url for c in self.accepted_clips})

    def add_candidates(self, candidates: List[VideoCandidate]) -> None:
        """Track candidates we've seen."""
        for candidate in candidates:
            candidate.url = canonicalize_url(candidate.url)
            self.found_candidates.append(candidate)

    def export_dataset(self, path: Path) -> None:
        """Append missing clips, including any saved just before an interruption."""
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a+", encoding="utf-8") as stream:
            stream.seek(0)
            existing = {json.loads(line)["clip_path"] for line in stream if line.strip()}
            for clip in self.accepted_clips:
                if clip.clip_path not in existing:
                    stream.write(json.dumps(asdict(clip), ensure_ascii=False) + "\n")
                    existing.add(clip.clip_path)

    def successful_queries(self) -> List[str]:
        """Queries that led to at least one accepted clip."""
        return [q for q, count in self._query_to_clips.items() if count > 0]

    def common_rejection_reasons(self, top_n: int = 5) -> List[str]:
        """Most frequent rejection reasons."""
        counter = Counter(self.rejected.values())
        return [reason for reason, _ in counter.most_common(top_n)]

    def get_llm_context(self) -> str:
        """Format memory state as context for LLM query generation."""
        lines = [
            f"Iteration: {self.iteration}",
            f"Total footage collected: {self.total_duration:.1f}s",
            f"Candidates evaluated: {len(self.found_candidates)}",
            f"Clips accepted: {len(self.accepted_clips)}",
            f"Clips rejected: {len(self.rejected)}",
        ]

        if self.tried_queries:
            lines.append(f"\nPrevious queries tried: {self.tried_queries}")

        successful = self.successful_queries()
        if successful:
            lines.append(f"Queries that found good content: {successful}")

        reasons = self.common_rejection_reasons(3)
        if reasons:
            lines.append(f"Common rejection reasons: {reasons}")
            lines.append("Avoid queries likely to produce similar rejected content.")

        return "\n".join(lines)

    # ── Persistence ──────────────────────────────────────────────────

    def save(self, path: str | Path) -> None:
        """Persist memory to a JSON file."""
        data = {
            "found_candidates": [asdict(c) for c in self.found_candidates],
            "tried_queries": self.tried_queries,
            "accepted_clips": [asdict(c) for c in self.accepted_clips],
            "rejected": self.rejected,
            "query_to_clips": self._query_to_clips,
            "iteration": self.iteration,
            "total_duration": self.total_duration,
        }
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        stream = tempfile.NamedTemporaryFile(
            mode="w", dir=path.parent, encoding="utf-8", delete=False
        )
        temp = Path(stream.name)
        try:
            with stream:
                json.dump(data, stream, indent=2, ensure_ascii=False)
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)

    @classmethod
    def load(cls, path: str | Path) -> HarvestMemory:
        """Load memory from a JSON file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        raw = json.loads(path.read_text(encoding="utf-8"))
        mem = cls()
        mem.tried_queries = raw.get("tried_queries", [])
        mem.add_candidates([VideoCandidate(**c) for c in raw.get("found_candidates", [])])
        for clip in raw.get("accepted_clips", []):
            mem.add_accepted(ClipResult(**clip))
        for url, reason in raw.get("rejected", {}).items():
            mem.add_rejected(url, reason)
        mem._query_to_clips = raw.get("query_to_clips", {})
        mem.iteration = raw.get("iteration", 0)
        mem.total_duration = raw.get("total_duration", mem.total_duration)
        return mem
