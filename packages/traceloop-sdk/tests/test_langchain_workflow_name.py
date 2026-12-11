"""LangChain spans inside @workflow/@task keep the decorator's workflow name and path (#4836)."""

import pytest
from langchain_core.language_models.fake import FakeListLLM
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.tools import tool
from opentelemetry.semconv_ai import SpanAttributes
from traceloop.sdk.decorators import aworkflow, atask, task, workflow

WORKFLOW_NAME = SpanAttributes.TRACELOOP_WORKFLOW_NAME
ENTITY_NAME = SpanAttributes.TRACELOOP_ENTITY_NAME
ENTITY_PATH = SpanAttributes.TRACELOOP_ENTITY_PATH


def _simple_chain():
    prompt = PromptTemplate.from_template("Tell me about {topic}")
    return prompt | FakeListLLM(responses=["fake answer"]) | StrOutputParser()


def _nested_chain():
    prompt = PromptTemplate.from_template("Tell me about {topic}")
    inner = (prompt | FakeListLLM(responses=["fake answer"])).with_config(run_name="inner_chain")
    return (inner | StrOutputParser()).with_config(run_name="outer_chain")


def _langchain_spans(exporter):
    spans = exporter.get_finished_spans()
    lc_spans = [s for s in spans if s.instrumentation_scope.name.endswith("langchain")]
    assert lc_spans, f"no langchain spans exported: {[s.name for s in spans]}"
    return lc_spans


def _span(spans, name):
    """Find a span by span name, or by LangChain entity name for chain spans."""
    matches = [s for s in spans if s.name == name or s.attributes.get(ENTITY_NAME) == name]
    assert matches, f"{name} not found in {[s.name for s in spans]}"
    return matches[0]


def _assert_workflow_name(spans, expected):
    got = {s.name: s.attributes.get(WORKFLOW_NAME) for s in spans}
    assert all(v == expected for v in got.values()), f"expected workflow name {expected!r}, got {got}"


def _assert_nested_paths_under(spans, prefix):
    """Root chain path = decorator path; descendants continue it; own name never appended."""
    outer = _span(spans, "outer_chain")
    assert outer.attributes.get(ENTITY_PATH) == prefix
    assert _span(spans, "inner_chain").attributes.get(ENTITY_PATH) == prefix
    llm = _span(spans, "FakeListLLM.completion")
    assert llm.attributes.get(ENTITY_PATH) == f"{prefix}.inner_chain"


# --- control: standalone behaviour stays as today ---------------------------------


def test_standalone_chain_keeps_langchain_workflow_name(exporter):
    _nested_chain().invoke({"topic": "otel"})
    spans = _langchain_spans(exporter)
    _assert_workflow_name(spans, "outer_chain")
    assert _span(spans, "outer_chain").attributes.get(ENTITY_PATH) == ""
    assert _span(spans, "FakeListLLM.completion").attributes.get(ENTITY_PATH) == "inner_chain"


# --- @workflow ------------------------------------------------------------------


def test_chain_inside_workflow_keeps_workflow_name(exporter):
    @workflow(name="my_workflow")
    def run():
        return _simple_chain().invoke({"topic": "otel"})

    run()
    _assert_workflow_name(_langchain_spans(exporter), "my_workflow")


@pytest.mark.asyncio
async def test_chain_inside_async_workflow_keeps_workflow_name(exporter):
    @aworkflow(name="my_workflow")
    async def run():
        return await _simple_chain().ainvoke({"topic": "otel"})

    await run()
    _assert_workflow_name(_langchain_spans(exporter), "my_workflow")


def test_nested_chain_inside_workflow_keeps_workflow_name_and_nesting(exporter):
    @workflow(name="my_workflow")
    def run():
        return _nested_chain().invoke({"topic": "otel"})

    run()
    spans = _langchain_spans(exporter)
    _assert_workflow_name(spans, "my_workflow")
    # Same paths as standalone: the root chain is the workflow-kind span.
    assert _span(spans, "outer_chain").attributes.get(ENTITY_PATH) == ""
    assert _span(spans, "inner_chain").attributes.get(ENTITY_PATH) == ""
    assert _span(spans, "FakeListLLM.completion").attributes.get(ENTITY_PATH) == "inner_chain"


# --- @task ----------------------------------------------------------------------


def test_nested_chain_inside_task_continues_decorator_path(exporter):
    @task(name="my_task")
    def step():
        return _nested_chain().invoke({"topic": "otel"})

    @workflow(name="my_workflow")
    def run():
        return step()

    run()
    spans = _langchain_spans(exporter)
    _assert_nested_paths_under(spans, "my_task")
    _assert_workflow_name(spans, "my_workflow")


@pytest.mark.asyncio
async def test_nested_chain_inside_async_task_continues_decorator_path(exporter):
    @atask(name="my_task")
    async def step():
        return await _nested_chain().ainvoke({"topic": "otel"})

    @aworkflow(name="my_workflow")
    async def run():
        return await step()

    await run()
    spans = _langchain_spans(exporter)
    _assert_nested_paths_under(spans, "my_task")
    _assert_workflow_name(spans, "my_workflow")


def test_bare_llm_call_inside_task_keeps_decorator_values(exporter):
    @task(name="my_task")
    def step():
        return FakeListLLM(responses=["fake answer"]).invoke("hi")

    @workflow(name="my_workflow")
    def run():
        return step()

    run()
    llm = _span(_langchain_spans(exporter), "FakeListLLM.completion")
    assert llm.attributes.get(ENTITY_PATH) == "my_task"
    assert llm.attributes.get(WORKFLOW_NAME) == "my_workflow"


def test_bare_tool_call_inside_task_keeps_decorator_values(exporter):
    @tool
    def lookup(query: str) -> str:
        """Look something up."""
        return f"result for {query}"

    @task(name="my_task")
    def step():
        return lookup.invoke({"query": "otel"})

    @workflow(name="my_workflow")
    def run():
        return step()

    run()
    tool_span = _span(_langchain_spans(exporter), "lookup")
    assert tool_span.attributes.get(ENTITY_PATH) == "my_task"
    assert tool_span.attributes.get(WORKFLOW_NAME) == "my_workflow"
