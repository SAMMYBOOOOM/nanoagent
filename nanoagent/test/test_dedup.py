from __future__ import annotations

import copy
import json
from typing import Any

import pytest

from nanoagent.core import dedup
from nanoagent.core.agent import Agent, Reply, ToolCall
from nanoagent.core.dedup import LEGEND, Bloom, Dedup, signature, similarity
from nanoagent.core.tool import Tool


def _edge(src: str, dst: str, relation: str = "IN_INDUSTRY") -> dict[str, str]:
    return {"id": f"{src}-{relation}-{dst}", "source": src, "relation": relation, "target": dst}


def _expand(text: str, earlier: dict[str, list[dict[str, Any]]]) -> Any:
    """Read a compressed result back the way the model is told to: references become the earlier items."""
    body = text.partition("\n")[2] if text.startswith("Note:") else text
    index = {(call, item["id"]): item for call, items in earlier.items() for item in items}

    def item(entry: Any) -> Any:
        if isinstance(entry, str) and entry.startswith("="):
            call, _, label = entry[1:].partition(":")
            return index[(call, label)]
        if isinstance(entry, dict) and "__like__" in entry:
            call, _, label = entry["__like__"].partition(":")
            return {**index[(call, label)], **{k: v for k, v in entry.items() if k != "__like__"}}
        return entry

    value = json.loads(body)
    return {k: [item(e) for e in v] if isinstance(v, list) else v for k, v in value.items()}


def test_bloom_has_no_false_negatives_and_few_false_positives() -> None:
    bloom = Bloom()
    added = [dedup.digest(f"item-{n}") for n in range(1000)]
    for value in added:
        bloom.add(value)
    assert all(value in bloom for value in added)
    assert sum(dedup.digest(f"other-{n}") in bloom for n in range(10000)) == 0


def test_minhash_estimates_jaccard() -> None:
    a = "x" * 5 + "".join(chr(97 + n % 26) for n in range(200))
    b = a[:150] + "QQQQQQ" + a[156:]
    assert similarity(signature(a), signature(a)) == 1.0
    assert 0.8 <= similarity(signature(a), signature(b)) <= 1.0
    assert similarity(signature(a), signature("0123456789" * 20)) < 0.1


def test_an_item_seen_before_becomes_a_reference() -> None:
    d = Dedup(0.8)
    first = [_edge("company:amplitude", f"industry:t{n}") for n in range(4)]
    one = json.dumps({"edges": first})
    assert d.compress("call-1", one) == one  # nothing seen yet: untouched
    second = first[:3] + [_edge("company:heap", "industry:t9")]
    two = json.dumps({"edges": second})
    out = d.compress("call-2", two)
    assert out.startswith(LEGEND + "\n")
    assert len(out) < len(two)
    assert json.loads(out.partition("\n")[2])["edges"][:3] == [f"=call-1:{edge['id']}" for edge in first[:3]]
    assert _expand(out, {"call-1": first}) == {"edges": second}


def test_a_near_duplicate_is_written_as_a_difference() -> None:
    d = Dedup(0.7)

    def card(n: int, batch: str) -> dict[str, str]:
        return {"id": f"co{n}", "name": f"Company {n}", "batch": batch, "city": "San Francisco", "country": "USA", "industry": "Fintech", "sub": "Crypto"}

    d.compress("call-1", json.dumps({"cards": [card(n, "Winter 2012") for n in range(4)]}))
    out = d.compress("call-2", json.dumps({"cards": [card(n, "Summer 2013") for n in range(4)]}))
    entries = json.loads(out.partition("\n")[2])["cards"]
    assert entries[0] == {"__like__": "call-1:co0", "batch": "Summer 2013"}
    assert _expand(out, {"call-1": [card(n, "Winter 2012") for n in range(4)]}) == {"cards": [card(n, "Summer 2013") for n in range(4)]}


def test_a_dissimilar_item_is_kept() -> None:
    d = Dedup(0.9)
    a = {"id": "a", "text": "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu"}
    b = {"id": "b", "text": "completely different words about something else entirely, nothing shared"}
    d.compress("call-1", json.dumps([a, a]))
    text = json.dumps([b, b])
    assert d.compress("call-2", text) == text


@pytest.mark.parametrize("text", ["", "plain text", "12", '"a string"', "[1, 2", '{"a": 1}', "[]"])
def test_text_that_has_nothing_to_replace_is_left_alone(text: str) -> None:
    d = Dedup(0.5)
    assert d.compress("call-1", text) == text
    assert d.compress("call-2", text) == text


def test_a_result_is_never_longer_than_it_was() -> None:
    d = Dedup(0.5)
    items = [_edge("a", f"b{n}") for n in range(3)]
    text = json.dumps(items)
    d.compress("call-1", text)
    # One repeated item does not pay for the legend, so the result stays as it is.
    mixed = json.dumps([items[0]] + [_edge("c", f"d{n}") for n in range(6)])
    assert d.compress("call-2", mixed) == mixed


def test_items_that_were_replaced_are_not_referenced_later() -> None:
    d = Dedup(0.8)
    first = [_edge("a", f"b{n}") for n in range(6)]
    d.compress("call-1", json.dumps(first))
    d.compress("call-2", json.dumps(first))  # all references to call-1
    out = d.compress("call-3", json.dumps(first))
    assert all(f":{edge['id']}" in out and "call-1" in out for edge in first[:1]) and "call-2" not in out


def test_tau_must_be_a_probability() -> None:
    for tau in (0.0, -1.0, 1.5):
        with pytest.raises(ValueError):
            Dedup(tau)


class Neighbors(Tool):
    """Edges of a node."""

    NAME = "neighbors"
    PARAMETERS = {"type": "object", "properties": {"node": {"type": "string"}}, "required": ["node"]}

    def run(self, node: str) -> str:
        edges = [_edge(f"company:c{n}", "industry:analytics") for n in range(6)]
        return json.dumps({"node": node, "edges": edges})


class Scripted:
    def __init__(self, *replies: Reply) -> None:
        self.replies = list(replies)
        self.requests: list[list[dict[str, Any]]] = []

    async def query(self, messages, tools, on_delta=None, **_):
        self.requests.append(copy.deepcopy(messages))
        return self.replies.pop(0)


def _calls(*ids: str) -> Reply:
    return Reply(content=None, tool_calls=[ToolCall(i, "neighbors", json.dumps({"node": i})) for i in ids])


async def test_the_agent_sends_the_model_the_compressed_result_and_logs_the_original() -> None:
    model = Scripted(_calls("c1"), _calls("c2"), Reply(content="Done."))
    result = await Agent(model, [Neighbors()], system_prompt="s", dedup=0.8).run("go")
    tool_messages = [m for m in model.requests[-1] if m["role"] == "tool"]
    assert tool_messages[1]["content"].startswith(LEGEND)
    assert len(tool_messages[1]["content"]) < len(tool_messages[0]["content"])
    assert [row["output"] for row in result.tool_calls] == [Neighbors().run("c1"), Neighbors().run("c2")]
    assert tool_messages[0]["content"] == Neighbors().run("c1")


async def test_off_by_default_the_transcript_is_unchanged() -> None:
    model = Scripted(_calls("c1"), _calls("c2"), Reply(content="Done."))
    await Agent(model, [Neighbors()], system_prompt="s").run("go")
    contents = [m["content"] for m in model.requests[-1] if m["role"] == "tool"]
    assert contents == [Neighbors().run("c1"), Neighbors().run("c2")]


class Once:
    """Calls ``neighbors`` when no tool result is in the transcript yet, then answers."""

    def __init__(self) -> None:
        self.seen: list[str] = []

    async def query(self, messages, tools, on_delta=None, **_):
        results = [m["content"] for m in messages if m["role"] == "tool"]
        if not results:
            return _calls("c1")
        self.seen.extend(results)
        return Reply(content="Done.")


async def test_concurrent_runs_of_one_agent_do_not_share_what_they_have_seen() -> None:
    import asyncio

    model = Once()
    agent = Agent(model, [Neighbors()], system_prompt="s", dedup=0.8)
    await asyncio.gather(agent.run("a"), agent.run("b"))
    assert len(model.seen) == 2
    assert not any(content.startswith(LEGEND) for content in model.seen)
