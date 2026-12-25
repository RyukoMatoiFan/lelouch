from unittest.mock import patch

import pytest
import questionary

from lelouch import cli
from lelouch.config import Config


def test_utf8(tmp_path):
    path = tmp_path / "настройки.yml"
    cfg = Config()
    cfg.llm.model = "текст"
    cfg.save_to_file(path)
    assert "текст" in path.read_text(encoding="utf-8")
    assert Config.load_from_file(path) == cfg


@pytest.mark.parametrize("exit_action", [KeyboardInterrupt(), "_done"])
def test_settings_exit(tmp_path, monkeypatch, exit_action):
    monkeypatch.chdir(tmp_path)
    prompt = object.__new__(questionary.Question)
    monkeypatch.setattr(questionary, "select", lambda *args, **kwargs: prompt)
    with patch.object(questionary.Question, "unsafe_ask", side_effect=[
        "settings", "agentic_mode", exit_action, "exit",
    ]), patch.object(Config, "save_to_file") as save:
        cli.main()
    if exit_action == "_done":
        save.assert_called_once_with("settings.yaml")
    else:
        save.assert_not_called()
