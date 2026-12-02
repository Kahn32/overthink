
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

Message = dict[str, Any]


@dataclass(frozen=True)
class Fixture:
    name: str
    messages: list[Message]
    tools: list[dict[str, Any]] | None = None
    add_generation_prompt: bool = True
    notes: str = ""
    tags: tuple[str, ...] = field(default_factory=tuple)

    @property
    def mode(self) -> str:
        return "finetuning" if self.messages[-1]["role"] == "assistant" else "test"


def think(text: str, closed: bool = True) -> dict[str, Any]:
    return {"type": "thinking", "thinking": text, "closed": closed}


def txt(text: str) -> dict[str, str]:
    return {"type": "text", "text": text}


U = lambda c: {"role": "user", "content": c}
A = lambda c, **kw: {"role": "assistant", "content": c, **kw}
S = lambda c: {"role": "system", "content": c}

WEATHER_TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the weather for a city.",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    },
}
CALL = {
    "id": "abc123def",
    "type": "function",
    "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'},
}

OFFICIAL_SYSTEM_TEXT = "Think step by step."

FIXTURES: list[Fixture] = [

    Fixture("single_turn", [U("What is 2+3?")], tags=("basic",)),
    Fixture("single_turn_no_gen_prompt", [U("What is 2+3?")], add_generation_prompt=False, tags=("basic",)),
    Fixture("system_string", [S("You are terse."), U("What is 2+3?")], tags=("basic", "system")),
    Fixture(
        "system_with_thinking_chunk",
        [S([txt("Think like this:"), think("scratch work"), txt("Then answer.")]), U("Hi")],
        tags=("system", "reasoning"),
    ),
    Fixture(
        "multi_turn_plain",
        [U("Hi"), A("Hello!"), U("What is 2+3?")],
        tags=("basic", "multi"),
    ),
    Fixture(
        "multi_turn_with_system",
        [S("Be brief."), U("Hi"), A("Hello!"), U("2+3?")],
        tags=("system", "multi"),
    ),

    Fixture(
        "reasoning_chunks_normal",
        [U("2+3?"), A([think("Add them: 5."), txt("5")])],
        add_generation_prompt=False,
        tags=("reasoning",),
    ),
    Fixture(
        "reasoning_chunks_empty_string",
        [U("2+3?"), A([think(""), txt("5")])],
        add_generation_prompt=False,
        tags=("reasoning", "edge"),
    ),
    Fixture(
        "reasoning_chunks_whitespace_only",
        [U("2+3?"), A([think(" \n"), txt("5")])],
        add_generation_prompt=False,
        tags=("reasoning", "edge"),
    ),
    Fixture(
        "reasoning_chunks_multiparagraph",
        [U("2+3?"), A([think("First idea.\n\nSecond idea.\n\n- bullet\n- bullet"), txt("5")])],
        add_generation_prompt=False,
        tags=("reasoning",),
    ),
    Fixture(
        "reasoning_chunks_contains_literal_think_tag",
        [U("Explain tags."), A([think("The user wrote [THINK] literally, so I must not stop."), txt("ok")])],
        add_generation_prompt=False,
        tags=("reasoning", "edge"),
    ),
    Fixture(
        "reasoning_chunks_unclosed",
        [U("2+3?"), A([think("Still thinking", closed=False)])],
        add_generation_prompt=False,
        tags=("reasoning", "edge"),
    ),

    Fixture(
        "reasoning_field_normal",
        [U("2+3?"), A("5", reasoning_content="Add them: 5.")],
        add_generation_prompt=False,
        tags=("reasoning", "field"),
    ),
    Fixture(
        "reasoning_field_empty_string",
        [U("Hi"), A("Hello!", reasoning_content=""), U("How are you?")],
        notes="mistral-common issue #505 (closed 2026-12-01 by PR #506, fix on main only).",
        tags=("reasoning", "field", "edge", "issue-505"),
    ),
    Fixture(
        "reasoning_field_none",
        [U("Hi"), A("Hello!", reasoning_content=None), U("How are you?")],
        tags=("reasoning", "field", "edge"),
    ),
    Fixture(
        "reasoning_field_whitespace_only",
        [U("2+3?"), A("5", reasoning_content="  ")],
        add_generation_prompt=False,
        tags=("reasoning", "field", "edge"),
    ),
    Fixture(
        "reasoning_field_alias_reasoning",
        [U("2+3?"), A("5", reasoning="Add them: 5.")],
        add_generation_prompt=False,
        tags=("reasoning", "field"),
    ),
    Fixture(
        "reasoning_field_contains_literal_think_tag",
        [U("Explain tags."), A("ok", reasoning_content="I saw [/THINK] inside the question.")],
        add_generation_prompt=False,
        tags=("reasoning", "field", "edge"),
    ),

    Fixture(
        "multi_turn_earlier_reasoning_chunks",
        [
            U("2+3?"),
            A([think("Add: 5."), txt("5")]),
            U("And times 4?"),
        ],
        tags=("reasoning", "multi"),
    ),
    Fixture(
        "multi_turn_earlier_reasoning_field",
        [U("2+3?"), A("5", reasoning_content="Add: 5."), U("And times 4?")],
        tags=("reasoning", "multi", "field"),
    ),
    Fixture(
        "multi_turn_system_and_reasoning",
        [
            S("Be brief."),
            U("2+3?"),
            A([think("Add: 5."), txt("5")]),
            U("And times 4?"),
            A([think("5*4=20."), txt("20")]),
            U("Thanks"),
        ],
        tags=("reasoning", "multi", "system"),
    ),

    Fixture(
        "tool_call_no_reasoning",
        [
            U("Weather in Paris?"),
            A(None, tool_calls=[CALL]),
            {"role": "tool", "tool_call_id": "abc123def", "content": "18C, cloudy"},
        ],
        tools=[WEATHER_TOOL],
        tags=("tools",),
    ),
    Fixture(
        "tool_call_with_reasoning_chunks",
        [
            U("Weather in Paris?"),
            A([think("I should call the tool.")], tool_calls=[CALL]),
            {"role": "tool", "tool_call_id": "abc123def", "content": "18C, cloudy"},
        ],
        tools=[WEATHER_TOOL],
        tags=("tools", "reasoning"),
    ),
    Fixture(
        "tool_result_then_final_answer_with_reasoning",
        [
            U("Weather in Paris?"),
            A(None, tool_calls=[CALL]),
            {"role": "tool", "tool_call_id": "abc123def", "content": "18C, cloudy"},
            A([think("It is 18C."), txt("It is 18C and cloudy.")]),
            U("Thanks"),
        ],
        tools=[WEATHER_TOOL],
        tags=("tools", "reasoning", "multi"),
    ),

    Fixture("french", [U("Quelle est la capitale de la France ? Réponds en français.")], tags=("unicode",)),
    Fixture("chinese", [U("请计算 12 乘以 13 等于多少？")], tags=("unicode",)),
    Fixture(
        "emoji",
        [U("Say hi 👋🏽 and a flag 🇨🇦"), A("Hi 👋🏽 🇨🇦")],
        add_generation_prompt=False,
        tags=("unicode",),
    ),
    Fixture(
        "latex_in_reasoning",
        [U("Solve $x^2=4$."), A([think("We need \\( x = \\pm 2 \\)."), txt("$x=\\pm 2$ \\boxed{2}")])],
        add_generation_prompt=False,
        tags=("unicode", "reasoning"),
    ),

    Fixture(
        "assistant_trailing_space",
        [U("Hi"), A("Hello! "), U("Bye")],
        tags=("edge", "issue-424"),
    ),
    Fixture(
        "assistant_trailing_space_after_reasoning",
        [U("Hi"), A([think("greet"), txt("Hello! ")]), U("Bye")],
        tags=("edge", "reasoning", "issue-427"),
    ),
    Fixture(
        "user_text_contains_literal_think_tags",
        [U("What does [THINK] and [/THINK] mean in your prompt?")],
        tags=("edge",),
    ),
]

BY_NAME = {f.name: f for f in FIXTURES}
assert len(BY_NAME) == len(FIXTURES), "duplicate fixture name"
