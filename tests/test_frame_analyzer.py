import json
from unittest.mock import Mock, patch

import cv2
import numpy as np
import pytest

from lelouch.agents.frame_analyzer import FrameAnalyzer


@pytest.mark.parametrize("value", [False, "false"])
def test_json_first(value):
    analyzer = FrameAnalyzer(None, accept_on_refusal=True)
    analyzer._is_refusal = Mock(side_effect=AssertionError)
    result = analyzer._parse_response(json.dumps({
        "matches": value, "reason": "I cannot see it", "confidence": None,
    }), 10)
    assert not result.matches and result.confidence == 0


def test_refusal():
    text = "I'm sorry, I cannot assist"
    result = FrameAnalyzer(None)._parse_response(text, 10)
    assert not result.matches and result.confidence == 0 and result.reason == "vlm_refusal"
    accepted = FrameAnalyzer(None, accept_on_refusal=True)._parse_response(text, 10)
    assert accepted.matches and accepted.confidence == .75


def test_timestamps():
    a = FrameAnalyzer(None)
    assert not a._parse_response("[]", 10).matches
    assert a._timestamps_to_segments(["0:10", "0:20", "-1:00", None], 10) == []
    assert a._timestamps_to_segments(["0:05", "4:00"], 10) == [(0, 10)]
    assert not a._parse_response('{"matches":true,"relevant_timestamps":["bad"]}', 10).matches
    result = a._parse_response('{"matches":"true","confidence":"bad"}', 10)
    assert result.matches and result.confidence == 0


def test_unicode_portrait(tmp_path):
    path = tmp_path / "видео.avi"
    source = tmp_path / "source.avi"
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"MJPG"), 25, (90, 160))
    try:
        assert writer.isOpened()
        for i in range(32):
            writer.write(np.full((160, 90, 3), i * 6, np.uint8))
    finally:
        writer.release()
    source.rename(path)
    analyzer = FrameAnalyzer(None, str(tmp_path / "кадры"))
    capture = cv2.VideoCapture
    failed = Mock()
    failed.isOpened.return_value = False

    def open_video(name):
        if name == str(path):
            return failed
        assert name.isascii()
        return capture(name)

    for opener in (capture, open_video):
        with patch.object(cv2, "VideoCapture", side_effect=opener):
            grid, = analyzer.extract_keyframes(str(path), 24)
        image = cv2.imdecode(np.fromfile(grid, dtype=np.uint8), cv2.IMREAD_COLOR)
        assert 0 < image.shape[1] < image.shape[0] <= 2048
    failed.release.assert_called()
    path.unlink()


@patch("cv2.VideoCapture")
def test_nan_fps_and_release(factory, tmp_path):
    cap = factory.return_value
    cap.get.side_effect = [10, float("nan")]
    cap.read.return_value = True, np.zeros((20, 20, 3), np.uint8)
    with patch("cv2.imencode", return_value=(False, None)):
        with pytest.raises(RuntimeError, match="encode"):
            FrameAnalyzer(None, str(tmp_path)).extract_keyframes("test.avi")
    cap.release.assert_called_once()
    cap.get.side_effect = ValueError()
    with pytest.raises(ValueError):
        FrameAnalyzer(None).extract_keyframes("test.avi")
    assert cap.release.call_count == 2
