import json
from typing import Any

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from agent.demo_loop import run_tool_calling_loop
from agent.lc_tools import make_tools
from agent.store import ResultStore
from tests.fakes import ScriptedModel, call


def test_tools_return_compact_json(synthetic_dataset):
    store = ResultStore(str(synthetic_dataset))
    tools = {t.name: t for t in make_tools(store)}
    out = json.loads(tools["inspect_dataset_structure"].invoke({}))
    assert out["total_valid_images"] == 30 and out["num_corrupted"] == 1
    q = json.loads(tools["analyze_image_quality"].invoke({}))
    assert "records" not in q and q["flag_counts"]["blurry"] >= 1
    assert store.quality is not None and len(store.quality.records) == 30  # full data kept in store


def test_recommend_requires_prerequisites(synthetic_dataset):
    store = ResultStore(str(synthetic_dataset))
    tools = {t.name: t for t in make_tools(store)}
    out = json.loads(tools["recommend_preprocessing"].invoke({}))
    assert "missing_tools" in out and len(out["missing_tools"]) == 4
    for n in ("inspect_dataset_structure", "analyze_image_quality", "find_duplicates", "analyze_dimensions"):
        tools[n].invoke({})
    plan = json.loads(tools["recommend_preprocessing"].invoke({"target_input_size": 224}))
    assert plan["suggested_input_size"] == 224 and "No operation has been executed" in plan["note"]


def test_cache_on_identical_call(synthetic_dataset):
    store = ResultStore(str(synthetic_dataset))
    t = {x.name: x for x in make_tools(store)}["find_duplicates"]
    t.invoke({}); second = json.loads(t.invoke({}))
    assert second["cached"] is True
    assert [h.status for h in store.history] == ["ok", "cached"]
    t.invoke({"hamming_threshold": 2})                      # different args -> recompute
    assert store.history[-1].status == "ok"


def test_invalid_args_and_errors_do_not_crash(synthetic_dataset):
    store = ResultStore(str(synthetic_dataset))
    tools = {t.name: t for t in make_tools(store)}
    with pytest.raises(Exception):
        tools["find_duplicates"].invoke({"hamming_threshold": 99})   # schema rejects
    with pytest.raises(FileNotFoundError):
        ResultStore("/nope")


def test_loop_runs_tools_then_answers(synthetic_dataset):
    store = ResultStore(str(synthetic_dataset))
    llm = ScriptedModel(script=[call("inspect_dataset_structure"),
                                call("find_duplicates", cid="2"),
                                AIMessage(content=[{"type": "text", "text": "Done."}])])
    res = run_tool_calling_loop(llm, make_tools(store), "check it", store, verbose=False)
    assert res.final_text == "Done." and not res.hit_step_limit and res.steps == 3
    assert [h.tool for h in store.history] == ["inspect_dataset_structure", "find_duplicates"]


def test_loop_step_limit_and_unknown_tool(synthetic_dataset):
    store = ResultStore(str(synthetic_dataset))
    llm = ScriptedModel(script=[call("does_not_exist")])             # repeats forever
    res = run_tool_calling_loop(llm, make_tools(store), "x", store, max_steps=3, verbose=False)
    assert res.hit_step_limit and res.steps == 3
    assert "Unknown tool" in res.messages[-1].content


def test_gemini_wrapper_builds_and_binds(synthetic_dataset):
    from agent.llm import get_llm
    llm = get_llm(api_key="dummy-key-for-construction-only")        # no network call here
    bound = llm.bind_tools(make_tools(ResultStore(str(synthetic_dataset))))
    assert bound is not None
