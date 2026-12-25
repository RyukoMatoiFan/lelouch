"""Tests for video search utilities."""

from unittest.mock import patch

import pytest
from ddgs.exceptions import DDGSException, TimeoutException

from lelouch.agents.search import (
    VideoSearcher, _detect_platform, _is_video_url, _parse_duration, canonicalize_url,
)


class TestParseDuration:
    def test_mm_ss(self):
        assert _parse_duration("3:45") == 225.0

    def test_hh_mm_ss(self):
        assert _parse_duration("1:02:30") == 3750.0

    def test_seconds_only(self):
        assert _parse_duration("90") == 90.0

    def test_none(self):
        assert _parse_duration(None) is None

    def test_empty(self):
        assert _parse_duration("") is None

    def test_invalid(self):
        assert _parse_duration("abc") is None

    def test_with_whitespace(self):
        assert _parse_duration("  2:30  ") == 150.0

@pytest.mark.parametrize("host, platform", [
    ("music.youtube.com", "youtube"), ("m.youtube.com", "youtube"),
    ("youtu.be", "youtube"), ("vkvideo.ru", "vk"), ("www.vk.com", "vk"),
    ("www.mysite.com", "mysite"),
])
def test_platform(host, platform):
    assert _detect_platform("https://" + host) == platform


@pytest.mark.parametrize("path", [
    "youtu.be/", "youtu.be/playlist", "youtube.com/watch", "youtube.com/watch?v=",
    "vk.com/videos-123", "vkvideo.ru/video", "vk.com/video123",
])
def test_listing(path):
    assert not _is_video_url("https://" + path)


def test_canonical():
    for path in ["youtu.be/abc?si=1", "m.youtube.com/watch?t=2&v=abc&pp=x&list=y",
                 "music.youtube.com/watch?v=abc&feature=share"]:
        assert _is_video_url("http://" + path)
        assert canonicalize_url("http://" + path) == "https://www.youtube.com/watch?v=abc"
    for path in ["vk.com/video-1_2", "vkvideo.ru/clip1_2", "tiktok.com/@a/video/1"]:
        assert _is_video_url("https://" + path)
        assert canonicalize_url("http://m." + path + "?utm_source=x") == "https://" + path


@patch("lelouch.agents.search.time.sleep")
@patch("lelouch.agents.search.DDGS")
def test_retry_and_seen(ddgs, sleep):
    search = ddgs.return_value.__enter__.return_value.text
    search.side_effect = [TimeoutException("failed"), [
        {"href": "https://youtu.be/abc"}, {"href": "https://youtu.be/xyz", "duration": "1:23"},
    ]]
    results = VideoSearcher().search("q", 1, seen_urls={"https://youtube.com/watch?v=abc"})
    assert sleep.called and search.call_count == 2
    assert results[0].url.endswith("v=xyz") and results[0].duration == 83


@patch("lelouch.agents.search.DDGS")
def test_no_results(ddgs, caplog):
    search = ddgs.return_value.__enter__.return_value.text
    search.side_effect = DDGSException("No results found.")
    assert VideoSearcher().search("q") == []
    assert search.call_count == 1 and not caplog.records
