from __future__ import annotations

import json
from types import TracebackType
from typing import Any, Iterator, AsyncIterator, cast
from typing_extensions import Self, TypeVar, assert_type

import httpx2
import pytest
from inline_snapshot import snapshot

from openai import OpenAI, Stream, AsyncOpenAI, AsyncStream
from tests.respx2 import MockRouter
from openai._types import omit
from openai._utils import assert_signatures_in_sync
from openai._models import construct_type_unchecked
from openai.types.responses import (
    Response,
    ResponseStreamEvent as RawResponseStreamEvent,
    ResponseCreatedEvent,
    ResponseOutputItemAddedEvent,
    response_create_params,
)
from openai.lib._parsing._responses import parse_response
from openai.lib.streaming.responses import ResponseStream, AsyncResponseStream
from openai.lib.streaming.responses._responses import ResponseStreamState

from ...conftest import base_url
from ..snapshots import make_snapshot_request

_T = TypeVar("_T")

# all the snapshots in this file are auto-generated from the live API
#
# you can update them with
#
# `OPENAI_LIVE=1 pytest --inline-snapshot=fix -p no:xdist -o addopts=""`


@pytest.mark.respx2(base_url=base_url)
def test_output_text(client: OpenAI, respx2_mock: MockRouter) -> None:
    response = make_snapshot_request(
        lambda c: c.responses.create(
            model="gpt-4o-mini",
            input="What's the weather like in SF?",
        ),
        content_snapshot=snapshot(
            '{"id": "resp_689a0b2545288193953c892439b42e2800b2e36c65a1fd4b", "object": "response", "created_at": 1754925861, "status": "completed", "background": false, "error": null, "incomplete_details": null, "instructions": null, "max_output_tokens": null, "max_tool_calls": null, "model": "gpt-4o-mini-2024-07-18", "output": [{"id": "msg_689a0b2637b08193ac478e568f49e3f900b2e36c65a1fd4b", "type": "message", "status": "completed", "content": [{"type": "output_text", "annotations": [], "logprobs": [], "text": "I can\'t provide real-time updates, but you can easily check the current weather in San Francisco using a weather website or app. Typically, San Francisco has cool, foggy summers and mild winters, so it\'s good to be prepared for variable weather!"}], "role": "assistant"}], "parallel_tool_calls": true, "previous_response_id": null, "prompt_cache_key": null, "reasoning": {"effort": null, "summary": null}, "safety_identifier": null, "service_tier": "default", "store": true, "temperature": 1.0, "text": {"format": {"type": "text"}, "verbosity": "medium"}, "tool_choice": "auto", "tools": [], "top_logprobs": 0, "top_p": 1.0, "truncation": "disabled", "usage": {"input_tokens": 14, "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0}, "output_tokens": 50, "output_tokens_details": {"reasoning_tokens": 0}, "total_tokens": 64}, "user": null, "metadata": {}}'
        ),
        path="/responses",
        mock_client=client,
        respx2_mock=respx2_mock,
    )

    assert response.output_text == snapshot(
        "I can't provide real-time updates, but you can easily check the current weather in San Francisco using a weather website or app. Typically, San Francisco has cool, foggy summers and mild winters, so it's good to be prepared for variable weather!"
    )


@pytest.mark.respx2(base_url=base_url)
@pytest.mark.parametrize("client,async_client", [(False, False)], indirect=True)  # default loose validation
@pytest.mark.parametrize("sync", [True, False], ids=["sync", "async"])
@pytest.mark.parametrize(
    "text_fields,expected",
    [
        pytest.param([{"text": "hello"}, {"text": None}, {"text": " world"}], "hello world", id="mixed-null"),
        pytest.param([{"text": None}, {"text": None}], "", id="all-null"),
        pytest.param([{}, {"text": "hello"}], "hello", id="missing"),
        pytest.param([{"text": "hello"}, {"text": " world"}], "hello world", id="strings"),
        pytest.param([{"text": ""}], "", id="empty-string"),
        pytest.param([], "", id="empty-content"),
    ],
)
async def test_output_text_with_nullable_content(
    client: OpenAI,
    async_client: AsyncOpenAI,
    respx2_mock: MockRouter,
    sync: bool,
    text_fields: list[dict[str, str | None]],
    expected: str,
) -> None:
    content: list[dict[str, object]] = [{"type": "output_text", "annotations": [], **fields} for fields in text_fields]
    output: list[dict[str, object]] = [{"type": "message", "role": "assistant", "content": content}]
    respx2_mock.post("/responses").respond(json={"output": output})

    if sync:
        response = client.responses.create(model="gpt-4o-mini", input="Say hello")
    else:
        response = await async_client.responses.create(model="gpt-4o-mini", input="Say hello")

    assert response.to_dict()["output"] == output
    assert response.output_text == expected
    assert response.to_dict()["output"] == output


@pytest.mark.parametrize(
    "item",
    [
        {
            "id": "prog_123",
            "call_id": "call_123",
            "code": "return 42",
            "fingerprint": "fp_123",
            "type": "program",
        },
        {
            "id": "prog_out_123",
            "call_id": "call_123",
            "result": "42",
            "status": "completed",
            "type": "program_output",
        },
    ],
)
def test_parse_response_preserves_program_items(item: dict[str, object]) -> None:
    response = construct_type_unchecked(type_=Response, value={"output": [item]})

    parsed = parse_response(text_format=omit, input_tools=omit, response=response)

    assert parsed.output[0].to_dict() == item


@pytest.mark.respx2(base_url=base_url)
@pytest.mark.parametrize("client,async_client", [(False, False)], indirect=True)
@pytest.mark.parametrize("sync", [True, False], ids=["sync", "async"])
async def test_responses_helpers_forward_image_options(
    client: OpenAI, async_client: AsyncOpenAI, respx2_mock: MockRouter, sync: bool
) -> None:
    image: response_create_params.Image = {"context_compression": "disabled"}
    route = respx2_mock.post("/responses").respond(json={"output": []})

    if sync:
        client.responses.parse(model="test-model", input="test", image=image)
    else:
        await async_client.responses.parse(model="test-model", input="test", image=image)

    route.respond(content="data: [DONE]\n\n", headers={"content-type": "text/event-stream"})
    if sync:
        with client.responses.stream(model="test-model", input="test", image=image) as stream:
            assert list(stream) == []
    else:
        async with async_client.responses.stream(model="test-model", input="test", image=image) as stream:
            assert [event async for event in stream] == []

    assert [json.loads(call.request.content)["image"] for call in route.calls] == [image, image]


@pytest.mark.respx2(base_url=base_url)
@pytest.mark.parametrize("client,async_client", [(False, False)], indirect=True)
@pytest.mark.parametrize("sync", [True, False], ids=["sync", "async"])
@pytest.mark.parametrize("explicit_options", [False, True], ids=["omitted", "explicit"])
async def test_responses_helpers_forward_background_options(
    client: OpenAI, async_client: AsyncOpenAI, respx2_mock: MockRouter, sync: bool, explicit_options: bool
) -> None:
    parse_options: response_create_params.BackgroundOptions = {"completion_window": "8h", "continuation_id": "workflow"}
    stream_options: response_create_params.BackgroundOptions = {"completion_window": "soonest"}
    route = respx2_mock.post("/responses").respond(json={"status": "queued", "output": []})

    if sync:
        parsed = client.responses.parse(
            model="test-model",
            input="test",
            background=True,
            background_options=parse_options if explicit_options else omit,
        )
    else:
        parsed = await async_client.responses.parse(
            model="test-model",
            input="test",
            background=True,
            background_options=parse_options if explicit_options else omit,
        )
    assert parsed.status == "queued"

    route.respond(content="data: [DONE]\n\n", headers={"content-type": "text/event-stream"})
    if sync:
        with client.responses.stream(
            model="test-model",
            input="test",
            background=True,
            background_options=stream_options if explicit_options else omit,
        ) as stream:
            assert list(stream) == []
    else:
        async with async_client.responses.stream(
            model="test-model",
            input="test",
            background=True,
            background_options=stream_options if explicit_options else omit,
        ) as stream:
            assert [event async for event in stream] == []

    parse_request, stream_request = [json.loads(call.request.content) for call in route.calls]
    assert stream_request["stream"] is True
    if explicit_options:
        assert parse_request["background_options"] == parse_options
        assert stream_request["background_options"] == stream_options
    else:
        assert "background_options" not in parse_request
        assert "background_options" not in stream_request


@pytest.mark.parametrize("sync", [True, False], ids=["sync", "async"])
def test_stream_method_definition_in_sync(sync: bool, client: OpenAI, async_client: AsyncOpenAI) -> None:
    checking_client: OpenAI | AsyncOpenAI = client if sync else async_client

    assert_signatures_in_sync(
        checking_client.responses.create,
        checking_client.responses.stream,
        exclude_params={"stream", "tools"},
    )


@pytest.mark.parametrize("sync", [True, False], ids=["sync", "async"])
def test_parse_method_in_sync(sync: bool, client: OpenAI, async_client: AsyncOpenAI) -> None:
    checking_client: OpenAI | AsyncOpenAI = client if sync else async_client

    assert_signatures_in_sync(
        checking_client.responses.create,
        checking_client.responses.parse,
        exclude_params={"stream", "tools"},
    )


@pytest.mark.parametrize("sync", [True, False], ids=["sync", "async"])
def test_parse_method_definition_in_sync(sync: bool, client: OpenAI, async_client: AsyncOpenAI) -> None:
    checking_client: OpenAI | AsyncOpenAI = client if sync else async_client

    assert_signatures_in_sync(
        checking_client.responses.create,
        checking_client.responses.parse,
        exclude_params={"tools"},
    )


def test_parse_response_with_null_output() -> None:
    response = construct_type_unchecked(type_=Response, value={"output": None})

    parsed = parse_response(text_format=omit, input_tools=omit, response=response)

    assert parsed.output == []


def test_stream_state_ignores_output_item_added_with_null_item() -> None:
    state: ResponseStreamState[object] = ResponseStreamState(text_format=omit, input_tools=[])

    created = construct_type_unchecked(
        type_=ResponseCreatedEvent,
        value={
            "type": "response.created",
            "sequence_number": 0,
            "response": {
                "id": "resp_123",
                "object": "response",
                "created_at": 0,
                "status": "in_progress",
                "background": False,
                "error": None,
                "incomplete_details": None,
                "instructions": None,
                "max_output_tokens": None,
                "max_tool_calls": None,
                "model": "gpt-4o-mini",
                "output": [],
                "parallel_tool_calls": True,
                "previous_response_id": None,
                "prompt_cache_key": None,
                "reasoning": {"effort": None, "summary": None},
                "safety_identifier": None,
                "service_tier": "default",
                "store": True,
                "temperature": 1.0,
                "text": {"format": {"type": "text"}, "verbosity": "medium"},
                "tool_choice": "auto",
                "tools": [],
                "top_logprobs": 0,
                "top_p": 1.0,
                "truncation": "disabled",
                "usage": None,
                "user": None,
                "metadata": {},
            },
        },
    )
    state.handle_event(created)

    added = construct_type_unchecked(
        type_=ResponseOutputItemAddedEvent,
        value={
            "type": "response.output_item.added",
            "sequence_number": 1,
            "output_index": 0,
            "item": None,
        },
    )

    events = state.handle_event(added)

    assert events == []
    assert state.accumulate_event(added).output == []


class _WrappedResponseStream:
    def __init__(self, inner: Stream[RawResponseStreamEvent]) -> None:
        self._inner = inner
        self.response = inner.response
        self.close_calls = 0
        self.exit_calls: list[tuple[type[BaseException] | None, BaseException | None, TracebackType | None]] = []

    def __iter__(self) -> Iterator[RawResponseStreamEvent]:
        return iter(self._inner)

    def __next__(self) -> RawResponseStreamEvent:
        return next(self._inner)

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.exit_calls.append((exc_type, exc, exc_tb))
        self._inner.__exit__(exc_type, exc, exc_tb)

    def close(self) -> None:
        self.close_calls += 1
        self._inner.close()


class _WrappedAsyncResponseStream:
    def __init__(self, inner: AsyncStream[RawResponseStreamEvent]) -> None:
        self._inner = inner
        self.response = inner.response
        self.close_calls = 0
        self.exit_calls: list[tuple[type[BaseException] | None, BaseException | None, TracebackType | None]] = []

    def __aiter__(self) -> AsyncIterator[RawResponseStreamEvent]:
        return self._inner.__aiter__()

    async def __anext__(self) -> RawResponseStreamEvent:
        return await self._inner.__anext__()

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.exit_calls.append((exc_type, exc, exc_tb))
        await self._inner.__aexit__(exc_type, exc, exc_tb)

    async def close(self) -> None:
        self.close_calls += 1
        await self._inner.close()


@pytest.mark.respx2(base_url=base_url)
@pytest.mark.parametrize("sync", [True, False], ids=["sync", "async"])
async def test_response_stream_exposes_response_property(
    client: OpenAI, async_client: AsyncOpenAI, respx2_mock: MockRouter, sync: bool
) -> None:
    respx2_mock.post("/responses").respond(
        status_code=200,
        content="data: [DONE]\n\n",
        headers={"content-type": "text/event-stream", "x-request-id": "req_response_stream_123"},
    )

    if sync:
        with client.responses.stream(model="gpt-4o-mini", input="hello") as stream:
            assert_type(stream.response, httpx2.Response)
            assert isinstance(stream.response, httpx2.Response)
            assert stream.response is stream._response
            assert stream.response.status_code == 200
            assert stream.response.headers["x-request-id"] == "req_response_stream_123"
            assert list(stream) == []
        assert stream.response.is_closed
    else:
        async with async_client.responses.stream(model="gpt-4o-mini", input="hello") as async_stream:
            assert_type(async_stream.response, httpx2.Response)
            assert isinstance(async_stream.response, httpx2.Response)
            assert async_stream.response is async_stream._response
            assert async_stream.response.status_code == 200
            assert async_stream.response.headers["x-request-id"] == "req_response_stream_123"
            assert [event async for event in async_stream] == []
        assert async_stream.response.is_closed


@pytest.mark.respx2(base_url=base_url)
@pytest.mark.parametrize("sync", [True, False], ids=["sync", "async"])
async def test_response_stream_close_delegates_to_raw_stream(
    client: OpenAI, async_client: AsyncOpenAI, respx2_mock: MockRouter, sync: bool
) -> None:
    respx2_mock.post("/responses").respond(
        status_code=200,
        content="data: [DONE]\n\n",
        headers={"content-type": "text/event-stream"},
    )

    if sync:
        raw_stream = client.responses.create(model="gpt-4o-mini", input="hello", stream=True)
        wrapped = _WrappedResponseStream(raw_stream)
        stream: ResponseStream[object] = ResponseStream(
            raw_stream=cast(Stream[RawResponseStreamEvent], wrapped),
            text_format=omit,
            input_tools=omit,
            starting_after=None,
        )
        assert stream.response is raw_stream.response
        stream.close()
        assert wrapped.close_calls == 1
        assert wrapped.exit_calls == []
        assert stream.response.is_closed
    else:
        async_raw_stream = await async_client.responses.create(model="gpt-4o-mini", input="hello", stream=True)
        async_wrapped = _WrappedAsyncResponseStream(async_raw_stream)
        async_stream: AsyncResponseStream[object] = AsyncResponseStream(
            raw_stream=cast(AsyncStream[RawResponseStreamEvent], async_wrapped),
            text_format=omit,
            input_tools=omit,
            starting_after=None,
        )
        assert async_stream.response is async_raw_stream.response
        await async_stream.close()
        assert async_wrapped.close_calls == 1
        assert async_wrapped.exit_calls == []
        assert async_stream.response.is_closed


@pytest.mark.respx2(base_url=base_url)
@pytest.mark.parametrize("sync", [True, False], ids=["sync", "async"])
@pytest.mark.parametrize("use_manager", [True, False], ids=["manager", "direct"])
@pytest.mark.parametrize("raise_exc", [False, True], ids=["normal-exit", "exception-exit"])
async def test_response_stream_exit_forwards_exc_info_to_raw_stream(
    client: OpenAI,
    async_client: AsyncOpenAI,
    respx2_mock: MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    sync: bool,
    use_manager: bool,
    raise_exc: bool,
) -> None:
    respx2_mock.post("/responses").respond(
        status_code=200,
        content="data: [DONE]\n\n",
        headers={"content-type": "text/event-stream"},
    )

    boom = RuntimeError("response stream boom")

    if sync:
        wrapped_holder: list[_WrappedResponseStream] = []
        orig_create = client.responses.create

        def wrapped_create(*args: Any, **kwargs: Any) -> Any:
            res = orig_create(*args, **kwargs)
            wrapped = _WrappedResponseStream(res)
            wrapped_holder.append(wrapped)
            return wrapped

        monkeypatch.setattr(client.responses, "create", wrapped_create)

        if use_manager:
            ctx: Any = client.responses.stream(model="gpt-4o-mini", input="hello")
        else:
            raw = client.responses.create(model="gpt-4o-mini", input="hello", stream=True)
            ctx = ResponseStream(raw_stream=raw, text_format=omit, input_tools=omit, starting_after=None)

        if raise_exc:
            with pytest.raises(RuntimeError, match="response stream boom"):
                with ctx:
                    raise boom
            assert len(wrapped_holder) == 1
            assert len(wrapped_holder[0].exit_calls) == 1
            exc_type, exc_val, exc_tb = wrapped_holder[0].exit_calls[0]
            assert exc_type is RuntimeError
            assert exc_val is boom
            assert isinstance(exc_tb, TracebackType)
        else:
            with ctx:
                pass
            assert len(wrapped_holder) == 1
            assert wrapped_holder[0].exit_calls == [(None, None, None)]

        assert wrapped_holder[0].close_calls == 0
        assert wrapped_holder[0].response.is_closed
    else:
        async_wrapped_holder: list[_WrappedAsyncResponseStream] = []
        orig_async_create = async_client.responses.create

        async def wrapped_async_create(*args: Any, **kwargs: Any) -> Any:
            res = await orig_async_create(*args, **kwargs)
            wrapped = _WrappedAsyncResponseStream(res)
            async_wrapped_holder.append(wrapped)
            return wrapped

        monkeypatch.setattr(async_client.responses, "create", wrapped_async_create)

        if use_manager:
            async_ctx: Any = async_client.responses.stream(model="gpt-4o-mini", input="hello")
        else:
            async_raw = await async_client.responses.create(model="gpt-4o-mini", input="hello", stream=True)
            async_ctx = AsyncResponseStream(
                raw_stream=async_raw, text_format=omit, input_tools=omit, starting_after=None
            )

        if raise_exc:
            with pytest.raises(RuntimeError, match="response stream boom"):
                async with async_ctx:
                    raise boom
            assert len(async_wrapped_holder) == 1
            assert len(async_wrapped_holder[0].exit_calls) == 1
            exc_type, exc_val, exc_tb = async_wrapped_holder[0].exit_calls[0]
            assert exc_type is RuntimeError
            assert exc_val is boom
            assert isinstance(exc_tb, TracebackType)
        else:
            async with async_ctx:
                pass
            assert len(async_wrapped_holder) == 1
            assert async_wrapped_holder[0].exit_calls == [(None, None, None)]

        assert async_wrapped_holder[0].close_calls == 0
        assert async_wrapped_holder[0].response.is_closed
