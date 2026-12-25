import json
from unittest.mock import Mock

import pytest

from lelouch.agents.request_parser import RequestParser


@pytest.mark.parametrize("value, expected", [
    ("90s", 90), (None, 60), ([], 60), ("nan", 60), (-10, 60), (15, 15),
])
def test_duration(value, expected):
    llm = Mock()
    llm.generate_json.return_value = {"target_duration": value, "content_criteria": None}
    request = RequestParser(llm).parse("test")
    assert request.target_duration == expected and request.content_criteria == []


def test_malformed():
    llm = Mock()
    llm.generate_json.side_effect = [[], None, json.JSONDecodeError("bad", "", 0)]
    for _ in range(3):
        assert RequestParser(llm).parse("test").target_duration == 60
