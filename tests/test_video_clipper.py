from pathlib import Path
from subprocess import CompletedProcess
from unittest.mock import patch

import pytest

from lelouch.agents.video_clipper import VideoClipper, check_ffmpeg


@pytest.mark.parametrize("missing", ["ffmpeg", "ffprobe"])
def test_preflight(missing):
    with patch("shutil.which", side_effect=lambda name: name != missing):
        with pytest.raises(RuntimeError, match=missing):
            check_ffmpeg()


@patch("yt_dlp.YoutubeDL")
def test_download_options(factory, tmp_path):
    client = factory.return_value.__enter__.return_value
    options = []
    factory.side_effect = lambda opts: options.append(opts) or factory.return_value

    def download(urls):
        Path(options[-1]["outtmpl"] % {"ext": "webm"}).write_bytes(b"ok")

    client.download.side_effect = download
    c = VideoClipper()
    c.get_video_info("url", timeout=45)
    for _ in range(2):
        assert c.download_video("url", str(tmp_path / "video"), timeout=45).endswith(".webm")
    for opts in options:
        assert opts["noplaylist"] and opts["no_color"] and opts["socket_timeout"] == 45
        assert "no_check_certificates" not in opts
    assert options[1]["outtmpl"] != options[2]["outtmpl"]
    with patch("time.monotonic", return_value=float("inf")), pytest.raises(TimeoutError):
        options[1]["progress_hooks"][0]({})


def test_partial_download(tmp_path):
    for suffix in [".mp4.part", ".ytdl", ".jpg", ".temp.mp4"]:
        (tmp_path / ("dl" + suffix)).write_bytes(b"x")
    with pytest.raises(RuntimeError):
        VideoClipper._find_downloaded_file(str(tmp_path / "dl"))


@patch("subprocess.run")
def test_fallback(run):
    c = VideoClipper()
    for start, end in [(-1, 5), (1, 1), (2, 1), (0, float("nan"))]:
        with pytest.raises(ValueError):
            c.clip("a", "b", start, end)
    run.assert_not_called()
    run.side_effect = [
        CompletedProcess([], 1, stderr="codec"), CompletedProcess([], 0),
        CompletedProcess([], 0, stdout='{"format":{"duration":"3"}}'),
    ]
    assert c.clip("a.webm", "out.mp4", 2, 5) == "out.mp4"
    assert c.get_duration("out.mp4") == 3
    copy, encode, probe = run.call_args_list
    assert "copy" in copy.args[0]
    assert {"libx264", "veryfast", "aac", "23"} <= set(encode.args[0])
    for call in run.call_args_list:
        assert call.kwargs["encoding"] == "utf-8" and call.kwargs["errors"] == "replace"
        assert call.kwargs["timeout"] == (60 if call == probe else 180)
