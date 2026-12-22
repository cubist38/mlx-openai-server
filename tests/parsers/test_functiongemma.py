"""Tests for the FunctionGemma parser."""

import json

import pytest

from app.parsers.functiongemma import FunctionGemmaToolParser


def test_functiongemma_tool_parsing_streaming() -> None:
    """Test streaming parsing of tool calls."""
    parser = FunctionGemmaToolParser()

    chunks = [
        "I will call a function",
        "<start_function_call>call:",
        "get_weather",
        "{param:<escape>value<escape>}",
        "<end_function_call>",
        "\n\n",
        "I will call another function",
        "<start_function_call>call:get_time{}<end_function_call>",
    ]
    tool_call_results = []
    is_complete_flags = []

    for chunk in chunks:
        tool_calls, is_complete = parser.extract_tool_calls_streaming(chunk)
        if tool_calls:
            tool_call_results.append(tool_calls)
            is_complete_flags.append(is_complete)

    # Verify tool parser extracted content correctly
    assert len(tool_call_results) > 0
    # Find the complete tool call results
    complete_tool_calls = []
    for result in tool_call_results:
        if isinstance(result, dict) and "tool_calls" in result:
            complete_tool_calls.extend(result["tool_calls"])

    assert len(complete_tool_calls) == 2
    # Verify first tool call
    assert complete_tool_calls[0]["name"] == "get_weather"
    assert json.loads(complete_tool_calls[0]["arguments"]) == {"param": "value"}
    # Verify second tool call
    assert complete_tool_calls[1]["name"] == "get_time"
    assert json.loads(complete_tool_calls[1]["arguments"]) == {}


@pytest.mark.parametrize(
    "model_output",
    [
        "Plain text",
        "<start_function_call>call:get_time",
        "<start_function_call>call:get_time{",
        "<start_function_call>call:get_time{}",
        "<start_function_call>call:get_time{<end_function_call>",
    ],
)
def test_functiongemma_preserves_content_without_complete_call(model_output: str) -> None:
    """Return the original output when it contains no complete call."""
    assert FunctionGemmaToolParser().extract_tool_calls(model_output) == {"content": model_output}


@pytest.mark.parametrize("partial_first", [False, True])
@pytest.mark.parametrize("partial_arguments", ["", "city:<escape>unfinished"])
def test_functiongemma_extracts_complete_calls_next_to_truncated_call(
    partial_first: bool, partial_arguments: str
) -> None:
    """Extract complete calls in order despite an adjacent truncated call."""
    first = "<start_function_call>call:get_time{}<end_function_call>"
    second = "<start_function_call>call:get_weather{city:<escape>Athens<escape>}<end_function_call>"
    partial = "<start_function_call>call:partial{" + partial_arguments
    model_output = partial + first + second if partial_first else first + second + partial

    assert FunctionGemmaToolParser().extract_tool_calls(model_output) == {
        "tool_calls": [
            {"name": "get_time", "arguments": "{}"},
            {"name": "get_weather", "arguments": '{"city": "Athens"}'},
        ],
    }


def test_functiongemma_streaming_finalization_requires_closing_brace() -> None:
    """Finalize a frame missing its brace as content and parse the next valid call."""
    parser = FunctionGemmaToolParser()
    partial = "<start_function_call>call:get_time{"
    close = "<end_function_call>"

    assert parser.extract_tool_calls_streaming(partial) == (None, False)
    assert parser.extract_tool_calls_streaming(close) == ({"content": partial + close}, True)
    assert parser.extract_tool_calls_streaming(partial + "}" + close) == (
        {"tool_calls": [{"name": "get_time", "arguments": "{}"}]},
        True,
    )


@pytest.mark.parametrize("marker", ["<start_function_call>", "<end_function_call>"])
def test_functiongemma_preserves_escaped_markers(marker: str) -> None:
    """Preserve literal frame markers inside escaped argument values."""
    value = f"before{marker}after"
    model_output = f"<start_function_call>call:one{{x:<escape>{value}<escape>}}<end_function_call>"
    expected = {"tool_calls": [{"name": "one", "arguments": json.dumps({"x": value})}]}
    parser = FunctionGemmaToolParser()

    assert parser.extract_tool_calls(model_output) == expected
    assert parser.extract_tool_calls_streaming(model_output) == (expected, True)


def test_functiongemma_preserves_escaped_open_marker_across_chunks() -> None:
    """Preserve an escaped open marker when the frame arrives one character at a time."""
    value = "before<start_function_call>after"
    model_output = f"<start_function_call>call:one{{x:<escape>{value}<escape>}}<end_function_call>"
    expected = {"tool_calls": [{"name": "one", "arguments": json.dumps({"x": value})}]}
    parser = FunctionGemmaToolParser()

    for char in model_output[:-1]:
        assert parser.extract_tool_calls_streaming(char) == (None, False)
    assert parser.extract_tool_calls_streaming(model_output[-1]) == (expected, True)


if __name__ == "__main__":
    test_functiongemma_tool_parsing_streaming()
