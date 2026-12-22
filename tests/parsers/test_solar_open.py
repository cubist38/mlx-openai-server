"""Tests for the Solar Open parser."""

import pytest

from app.parsers import get_tool_parser
from app.parsers.solar_open import (
    CONTENT_RESPONSE_TOKEN,
    TOOL_ARGS_PREFIX,
    TOOL_CLOSE,
    TOOL_NAME_PREFIX,
    TOOL_OPEN,
)


@pytest.mark.parametrize("tool_open,tool_close", [(TOOL_OPEN, TOOL_CLOSE), ("[call]", "[/call]")])
def test_streaming_emits_complete_call_and_keeps_partial_call(
    tool_open: str, tool_close: str
) -> None:
    """Emit the first call promptly and the second when its remaining text arrives."""
    parser_type = get_tool_parser("solar_open")
    first = f'{tool_open}0{TOOL_NAME_PREFIX}lookup{TOOL_ARGS_PREFIX}{{"key": "cedar"}}{tool_close}'
    second = f'{tool_open}1{TOOL_NAME_PREFIX}count{TOOL_ARGS_PREFIX}{{"limit": 4}}{tool_close}'
    first_call = {"name": "lookup", "arguments": '{"key": "cedar"}'}
    second_call = {"name": "count", "arguments": '{"limit": 4}'}

    for split in range(len(tool_open), len(second)):
        parser = parser_type(tool_open=tool_open, tool_close=tool_close)
        result, complete = parser.extract_tool_calls_streaming(first + " and " + second[:split])
        assert complete, split
        assert result == {"tool_calls": [first_call], "content": " and "}, split

        result, complete = parser.extract_tool_calls_streaming(second[split:] + " done")
        assert complete, split
        assert result == {"tool_calls": [second_call], "content": " done"}, split
        assert parser.extract_tool_calls_streaming("") == (None, False), split


@pytest.mark.parametrize("tool_open,tool_close", [(TOOL_OPEN, TOOL_CLOSE), ("[call]", "[/call]")])
def test_streaming_preserves_literal_tail_without_complete_opener(
    tool_open: str, tool_close: str
) -> None:
    """Preserve text, including terminal proper prefixes of the opener."""
    parser_type = get_tool_parser("solar_open")
    frame = f"{tool_open}0{TOOL_NAME_PREFIX}lookup{TOOL_ARGS_PREFIX}{{}}{tool_close}"
    call = {"name": "lookup", "arguments": "{}"}

    for split in range(len(tool_open)):
        parser = parser_type(tool_open=tool_open, tool_close=tool_close)
        text = " 1 " + tool_open[:split]
        assert parser.extract_tool_calls_streaming(frame + text) == (
            {"tool_calls": [call], "content": text},
            True,
        )
        assert parser.extract_tool_calls_streaming(" 2") == (None, False)
        assert parser.extract_tool_calls_streaming("") == (None, False)


def test_streaming_preserves_complete_calls_and_content_mode() -> None:
    """Keep complete calls in one chunk and calls in separate chunks working."""
    parser_type = get_tool_parser("solar_open")
    frame = f"{TOOL_OPEN}0{TOOL_NAME_PREFIX}lookup{TOOL_ARGS_PREFIX}{{}}{TOOL_CLOSE}"
    call = {"name": "lookup", "arguments": "{}"}

    parser = parser_type()
    assert parser.extract_tool_calls_streaming(frame + frame + " done") == (
        {"tool_calls": [call, call], "content": " done"},
        True,
    )

    parser = parser_type()
    for _ in range(2):
        assert parser.extract_tool_calls_streaming(frame) == (
            {"tool_calls": [call], "content": None},
            True,
        )

    parser = parser_type()
    assert parser.extract_tool_calls_streaming(CONTENT_RESPONSE_TOKEN + "plain ") == (
        {"content": "plain "},
        True,
    )
    assert parser.extract_tool_calls_streaming("text") == ({"content": "text"}, True)


def test_streaming_closer_inside_custom_opener() -> None:
    """Start searching for the closer after reading the custom opener and arguments."""
    parser_type = get_tool_parser("solar_open")
    tool_open, tool_close = "[call]", "]"
    frame = f"{tool_open}0{TOOL_NAME_PREFIX}lookup{TOOL_ARGS_PREFIX}{{}}{tool_close}"
    call = {"name": "lookup", "arguments": "{}"}
    complete = {"tool_calls": [call], "content": None}, True

    parser = parser_type(tool_open=tool_open, tool_close=tool_close)
    assert parser.extract_tool_calls(frame + frame) == {"tool_calls": [call, call], "content": None}
    assert parser.extract_tool_calls_streaming(frame + frame) == (
        {"tool_calls": [call, call], "content": None},
        True,
    )

    parser = parser_type(tool_open=tool_open, tool_close=tool_close)
    for _ in range(2):
        assert parser.extract_tool_calls_streaming(frame) == complete

    parser = parser_type(tool_open=tool_open, tool_close=tool_close)
    assert parser.extract_tool_calls_streaming(frame + tool_open) == complete
    assert parser.extract_tool_calls_streaming(frame[len(tool_open) :]) == complete

    parser = parser_type(tool_open=tool_open, tool_close=tool_close)
    assert parser.extract_tool_calls_streaming(tool_open) == (None, False)
    assert parser.extract_tool_calls_streaming(frame[len(tool_open) :]) == complete


@pytest.mark.parametrize("tool_open,tool_close", [(TOOL_OPEN, TOOL_CLOSE), ("[call]", "]")])
def test_closed_malformed_frame_remains_visible(tool_open: str, tool_close: str) -> None:
    """Preserve the visible fallback once a structurally closed frame cannot be parsed."""
    parser = get_tool_parser("solar_open")(tool_open=tool_open, tool_close=tool_close)
    incomplete = tool_open + "missing required markers"
    malformed = incomplete + tool_close

    assert parser.extract_tool_calls(incomplete) == {"tool_calls": [], "content": incomplete}
    assert parser.extract_tool_calls(malformed) == {"tool_calls": [], "content": malformed}
    assert parser.extract_tool_calls_streaming(malformed) == (
        {"tool_calls": [], "content": malformed},
        True,
    )
    assert parser.extract_tool_calls_streaming("") == (None, False)
    assert parser.extract_tool_calls_streaming(incomplete) == (None, False)
    assert parser.extract_tool_calls_streaming(tool_close) == (
        {"tool_calls": [], "content": malformed},
        True,
    )

    frame = f"{tool_open}0{TOOL_NAME_PREFIX}lookup{TOOL_ARGS_PREFIX}{{}}{tool_close}"
    expected = {
        "tool_calls": [{"name": "lookup", "arguments": "{}"}],
        "content": " and " + malformed,
    }
    assert parser.extract_tool_calls(frame + " and " + malformed) == expected
    assert parser.extract_tool_calls_streaming(frame + " and " + malformed) == (expected, True)
