"""DuckDuckGo text search filtered for video platform URLs."""

from __future__ import annotations

import logging
import re
import time
from contextlib import nullcontext
from typing import List
from urllib.parse import parse_qs, parse_qsl, urlencode, urlparse

from ddgs import DDGS
from ddgs.exceptions import RatelimitException, TimeoutException

from ..config import SAFESEARCH, SEARCH_REGION
from ..models.harvest import VideoCandidate

logger = logging.getLogger(__name__)

# Domains that host downloadable video content (yt-dlp supported)
_VIDEO_DOMAINS = {
    "youtube.com", "www.youtube.com", "m.youtube.com", "youtu.be",
    "vimeo.com", "www.vimeo.com",
    # dailymotion excluded — consistently gives connection errors
    "rutube.ru", "www.rutube.ru",
    "vkvideo.ru", "www.vkvideo.ru", "vk.com",
    "bilibili.com", "www.bilibili.com",
    "tiktok.com", "www.tiktok.com",
    "twitch.tv", "www.twitch.tv",
    "streamable.com",
    "rumble.com", "www.rumble.com",
    "odysee.com", "www.odysee.com",
    "nicovideo.jp", "www.nicovideo.jp",
    "peertube.tv",
}

# Paths that indicate non-video pages (channels, playlists, categories)
_REJECT_PATH_PATTERNS = [
    re.compile(r"^/@"),                     # channel pages (@username)
    re.compile(r"/playlist\b"),             # youtube playlists
    re.compile(r"/plst/"),                  # rutube playlists
    re.compile(r"/channel/"),              # youtube channels
    re.compile(r"/c/"),                    # youtube custom channels
    re.compile(r"/user/"),                 # youtube user pages
    re.compile(r"/results\b"),             # search results pages
    re.compile(r"/hashtag/"),              # hashtag pages
    re.compile(r"/trending"),              # trending pages
    re.compile(r"/feed"),                  # feed pages
    re.compile(r"/music$"),                # vkvideo /music
    re.compile(r"/discover/"),             # tiktok discover/category pages
    re.compile(r"/tag/"),                  # tiktok/other tag pages
    re.compile(r"/search"),               # search pages
    re.compile(r"/embed"),                # embedded player pages
    re.compile(r"/shorts$"),              # youtube shorts listing
    re.compile(r"/live$"),                # live stream listings
]


def _domain(host: str) -> str:
    host = host.removeprefix("www.").removeprefix("m.")
    return "youtube.com" if host == "music.youtube.com" else host


def canonicalize_url(url: str) -> str:
    """Return a stable identity for a video, preserving unrelated query fields."""
    parsed = urlparse(url.strip())
    if not parsed.hostname or parsed.scheme not in ("http", "https"):
        return url
    host = _domain(parsed.hostname)
    path = parsed.path
    netloc = parsed.netloc
    query = parse_qsl(parsed.query, keep_blank_values=True)
    if host in {"youtube.com", "youtu.be"}:
        netloc = "www.youtube.com"
        video_id = None
        if host == "youtu.be":
            video_id = path.strip("/").split("/")[0]
        elif path.rstrip("/") == "/watch":
            video_id = next((v for k, v in query if k == "v" and v.strip()), None)
        if video_id:
            return "https://www.youtube.com/watch?" + urlencode({"v": video_id})
    elif host in {"vk.com", "vkvideo.ru", "tiktok.com"}:
        netloc = host
    tracking = {"si", "feature", "t", "pp"}
    if path.startswith(("/shorts/", "/live/", "/video", "/clip")) or "/video/" in path:
        tracking.add("list")
    query = [(k, v) for k, v in query if not k.lower().startswith("utm_")
             and k.lower() not in tracking]
    return parsed._replace(scheme="https", netloc=netloc, path=path,
                           query=urlencode(query), fragment="").geturl()


def _is_video_url(url: str) -> bool:
    """Check if a URL points to a video page on a known platform."""
    try:
        parsed = urlparse(url)
        bare = _domain(parsed.hostname or "")
    except ValueError:
        return False
    path = parsed.path
    if parsed.scheme not in ("http", "https") or bare not in _VIDEO_DOMAINS or not path.strip("/"):
        return False
    for pattern in _REJECT_PATH_PATTERNS:
        if pattern.search(path):
            if pattern.pattern == r"^/@" and bare == "tiktok.com" and "/video/" in path:
                continue
            return False
    if bare == "youtu.be":
        return bool(re.fullmatch(r"/[\w-]+/?", path))
    if bare == "youtube.com" and path.rstrip("/") == "/watch":
        return any(v.strip() for v in parse_qs(parsed.query).get("v", []))
    if bare in {"vk.com", "vkvideo.ru"}:
        return bool(re.fullmatch(r"/(?:video|clip)-?\d+_\d+/?", path))
    return True


def _detect_platform(url: str) -> str:
    """Extract platform name from URL."""
    try:
        host = _domain(urlparse(url).hostname or "")
    except ValueError:
        return "unknown"
    return {"youtu.be": "youtube", "vkvideo.ru": "vk"}.get(host, host.split(".")[0] or "unknown")


def _parse_duration(duration_str: str | None) -> float | None:
    """Parse a duration string like '3:45' or '1:02:30' into seconds."""
    if not duration_str:
        return None
    try:
        parts = duration_str.strip().split(":")
        parts = [int(p) for p in parts]
        if len(parts) == 3:
            return parts[0] * 3600 + parts[1] * 60 + parts[2]
        if len(parts) == 2:
            return parts[0] * 60 + parts[1]
        if len(parts) == 1:
            return float(parts[0])
    except (ValueError, IndexError):
        pass
    return None


class VideoSearcher:
    """Search for videos using DuckDuckGo text search."""

    def __init__(self):
        self._last_request_time = 0.0
        self._min_delay = 2.0  # seconds between DDG requests
        self._max_retries = 3

    def search(self, query: str, max_results: int = 10, *,
               seen_urls: set[str] | None = None) -> List[VideoCandidate]:
        """Text-search DDG, filter results for video platform URLs."""
        # Request more results than needed since we filter non-video URLs
        seen = {canonicalize_url(url) for url in seen_urls or ()}
        fetch_count = max_results * 4 + len(seen)

        for attempt in range(self._max_retries):
            self._rate_limit()
            try:
                client = DDGS()
                with client if hasattr(client, "__enter__") else nullcontext(client) as ddgs:
                    results = list(ddgs.text(
                        query, safesearch=SAFESEARCH, region=SEARCH_REGION, max_results=fetch_count,
                    ))
                break
            except Exception as e:
                err_str = str(e).lower()
                if "no results found" in err_str:
                    return []
                transient = isinstance(e, (TimeoutException, RatelimitException, TimeoutError, ConnectionError))
                if transient or any(word in err_str for word in (
                    "ratelimit", "rate limit", "429", "timeout", "timed out", "connection",
                )):
                    if attempt + 1 < self._max_retries:
                        time.sleep(self._min_delay * 2 ** attempt)
                    continue
                logger.warning("Search failed for %r: %s", query, e)
                return []
        else:
            logger.warning("All retries exhausted for %r", query)
            return []

        # Filter for video URLs and convert
        candidates = []
        for r in results:
            url = r.get("href", "")
            if _is_video_url(url):
                url = canonicalize_url(url)
                if url in seen:
                    continue
                seen.add(url)
                candidates.append(VideoCandidate(
                    duration=_parse_duration(str(r.get("duration") or "")),
                    url=url,
                    title=r.get("title", "Untitled"),
                    description=r.get("body"),
                    platform=_detect_platform(url),
                    source_query=query,
                ))
                if len(candidates) >= max_results:
                    break

        logger.info("Search %r: %d results -> %d video candidates",
                     query, len(results), len(candidates))
        return candidates

    def _rate_limit(self) -> None:
        """Enforce minimum delay between requests."""
        now = time.monotonic()
        elapsed = now - self._last_request_time
        if elapsed < self._min_delay:
            time.sleep(self._min_delay - elapsed)
        self._last_request_time = time.monotonic()
