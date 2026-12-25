"""Tests for the VideoHarvester prefilter and result building."""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from lelouch.models.harvest import ContentAnalysis

from lelouch.agents.harvester import VideoHarvester
from lelouch.config import Config
from lelouch.models.harvest import HarvestRequest, VideoCandidate


def _make_candidate(url: str, duration: float = 30.0) -> VideoCandidate:
    return VideoCandidate(url=url, title=f"Video {url}", duration=duration)


class FakeLLM:
    """Minimal stub for LLMClient."""

    def generate(self, prompt, system_prompt=None):
        return '["test query"]'

    def generate_json(self, prompt, system_prompt=None):
        return ["test query"]

    def generate_with_images(self, prompt, image_paths, system_prompt=None):
        return '{"matches": false, "confidence": 0.0, "reason": "stub"}'


class TestPrefilter:
    def setup_method(self):
        self.config = Config()
        self.harvester = VideoHarvester(self.config, FakeLLM())

    def test_removes_duplicates(self):
        candidates = [
            _make_candidate("http://a.com"),
            _make_candidate("http://a.com"),
            _make_candidate("http://b.com"),
        ]
        filtered = self.harvester._prefilter(candidates)
        urls = [c.url for c in filtered]
        assert urls == ["https://a.com", "https://b.com"]

    def test_removes_seen_urls(self):
        self.harvester.memory.add_rejected("http://a.com", "bad")
        candidates = [
            _make_candidate("http://a.com"),
            _make_candidate("http://b.com"),
        ]
        filtered = self.harvester._prefilter(candidates)
        assert len(filtered) == 1
        assert filtered[0].url == "https://b.com"

    @patch("lelouch.agents.harvester.MIN_CLIP_DURATION", 5.0)
    def test_removes_short_videos(self):
        self.harvester = VideoHarvester(self.config, FakeLLM())
        candidates = [
            _make_candidate("http://a.com", duration=2.0),
            _make_candidate("http://b.com", duration=10.0),
        ]
        filtered = self.harvester._prefilter(candidates)
        assert len(filtered) == 1
        assert filtered[0].url == "https://b.com"

    def test_skips_empty_urls(self):
        candidates = [
            _make_candidate(""),
            _make_candidate("http://b.com"),
        ]
        filtered = self.harvester._prefilter(candidates)
        assert len(filtered) == 1

    @patch("lelouch.agents.harvester.MAX_CANDIDATES_PER_ITERATION", 2)
    def test_respects_max_candidates(self):
        self.harvester = VideoHarvester(self.config, FakeLLM())
        candidates = [_make_candidate(f"http://{i}.com") for i in range(10)]
        filtered = self.harvester._prefilter(candidates)
        assert len(filtered) == 2


class TestBuildResult:
    def test_build_result_empty(self):
        config = Config()
        harvester = VideoHarvester(config, FakeLLM())
        request = HarvestRequest(
            description="test", target_duration=60.0, content_criteria=["test"]
        )
        result = harvester._build_result(request)
        assert result.total_duration == 0.0
        assert result.clips == []
        assert result.request is request

def response(*calls):
    tools = [
        SimpleNamespace(id=str(i), function=SimpleNamespace(name=name, arguments=json.dumps(args)))
        for i, (name, args) in enumerate(calls)
    ]
    message = SimpleNamespace(content=None, tool_calls=tools, internal=True)
    return SimpleNamespace(choices=[SimpleNamespace(message=message)])


@pytest.fixture
def agent(tmp_path, monkeypatch):
    monkeypatch.setattr("lelouch.agents.harvester.check_ffmpeg", Mock())
    h = VideoHarvester(Config(), Mock(), Mock())
    h.searcher.search = Mock(return_value=[
        VideoCandidate("http://youtu.be/abc", "Клип", platform="youtube", source_query="лес")
    ])
    h.clipper.get_video_info = Mock(return_value={"duration": 30})
    h.clipper.download_video = Mock(return_value=str(tmp_path / "input.mp4"))
    h.clipper.get_duration = Mock(side_effect=RuntimeError())
    h.clipper.clip = Mock(side_effect=lambda src, dest, *_: Path(dest).write_bytes(b"clip"))
    h.analyzer.extract_keyframes = Mock(return_value=["frame"])
    h.analyzer.analyze = Mock(return_value=ContentAnalysis(True, .8, "ok", [(0, 5), (10, 20)], "лес"))
    return h


def test_agent_resume(agent, tmp_path):
    for i in range(2):
        (tmp_path / f"clip_{i:04d}.mp4").write_bytes(b"old")
    req = HarvestRequest("лес", 9, ["деревья"], output_dir=str(tmp_path))
    agent.llm.generate_with_tools.return_value = response(
        ("search_videos", {"query": "лес"}),
        ("process_video", {"url": "https://youtube.com/watch?v=abc&t=1"}),
        ("process_video", {"url": "https://youtu.be/xyz"}),
    )
    result = agent.harvest(req)
    assert result.total_duration == 9
    assert agent.clipper.download_video.call_count == 1
    assert (tmp_path / "clip_0000.mp4").read_bytes() == b"old"
    assert (tmp_path / "clip_0002.mp4").exists()
    agent.emit.assert_any_call("iteration_start", 1)
    agent.emit.assert_any_call("clipping", 10, 14, 4)
    history = agent.llm.generate_with_tools.call_args.args[0]
    assert set(history[2]) == {"role", "content", "tool_calls"}
    assert json.loads(history[-1]["content"])["reason"] == "target_reached"
    assert (tmp_path / "harvest_state.json").exists()
    req.target_duration = 14
    result = agent.harvest(req, resume=True)
    assert result.total_duration == 14 and agent.clipper.download_video.call_count == 2
    rows = [json.loads(line) for line in (tmp_path / "dataset.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(rows) == len({row["clip_path"] for row in rows}) == 3
    assert rows[0]["description"] == rows[0]["query"] == "лес"
    assert rows[0]["criteria"] == ["деревья"] and rows[0]["platform"] == "youtube"


@pytest.mark.parametrize("error, downloaded", [
    ("page message image storage geometry", True), ("age-restricted", False),
    ("geo blocked", False), ("sign in to confirm your age", False),
])
def test_download_classification(agent, tmp_path, error, downloaded):
    agent.clipper.get_video_info.side_effect = RuntimeError(error)
    agent._request = HarvestRequest("q", 6, output_dir=str(tmp_path))
    agent._tool_process_video("https://youtu.be/abc")
    assert agent.clipper.download_video.called == downloaded
    assert json.loads(agent._tool_process_video("http://youtube.com/watch?v=abc"))["skipped"]
    assert agent.clipper.clip.call_count == int(downloaded)


def test_tool_inputs(agent):
    agent._execute_tool("adjust_confidence", {"min_confidence": "0.5"})
    agent._execute_tool("set_download_options", {"timeout": "90", "retries": "2"})
    agent._execute_tool("adjust_frame_sampling", {"num_frames": None})
    assert (agent._effective_confidence, agent._effective_timeout, agent._effective_retries) == (.5, 90, 2)
    assert agent.analyzer.num_frames == 12
    agent.memory.add_rejected("a", "no trees found")
    agent.memory.add_rejected("b", "page message")
    assert set(json.loads(agent._tool_get_rejection_analysis())["categories"]) == {"content_mismatch", "other"}


@pytest.mark.parametrize("first", [True, False])
def test_cleanup_on_error(agent, tmp_path, first):
    agent._run_legacy_loop = Mock()
    agent.llm.generate_with_tools.side_effect = (
        [RuntimeError("tool execution failed")] if first else
        [response(("check_progress", {})), RuntimeError("tools not supported")]
    )
    with pytest.raises(RuntimeError):
        agent.harvest(HarvestRequest("q", 6, output_dir=str(tmp_path)))
    agent._run_legacy_loop.assert_not_called()
    assert not (tmp_path / ".lelouch_temp").exists()


def test_unsupported_tools(agent, tmp_path):
    agent.llm.generate_with_tools.side_effect = RuntimeError("model does not support tools")
    result = agent.harvest(HarvestRequest("q", 5, output_dir=str(tmp_path)))
    assert result.total_duration == 5

def test_resume_after_interrupt(agent, tmp_path):
    request = HarvestRequest("q", 5, output_dir=str(tmp_path))
    agent.llm.generate_with_tools.return_value = response(
        ("process_video", {"url": "https://youtu.be/first"}),
        ("process_video", {"url": "https://youtu.be/second"}),
    )
    agent.clipper.get_video_info.side_effect = [
        RuntimeError("private video"), KeyboardInterrupt(), {"duration": 30},
    ]
    with pytest.raises(KeyboardInterrupt):
        agent.harvest(request)
    assert not (tmp_path / ".lelouch_temp").exists()
    state = json.loads((tmp_path / "harvest_state.json").read_text(encoding="utf-8"))
    assert [c["url"] for c in state["found_candidates"]] == ["https://www.youtube.com/watch?v=first"]
    assert agent.harvest(request, resume=True).total_duration == 5
    assert agent.clipper.get_video_info.call_count == 3
    assert agent.clipper.download_video.call_args.args[0].endswith("v=second")
