import json

import cv2
import numpy as np
import pytest
from langchain_core.messages import AIMessage

from agent.graph import run_visionlab
from agent.nodes import heuristic_request_plan, normalize_plan
from agent.report_builder import report_to_markdown
from agent.reporting import save_report
from agent.routing import limits_hit, route_after_decision, route_after_evaluation
from schemas.report_schema import ReportNarrative, RequestIntent
from tests.fakes import ScriptedModel, call

ALL_TOOLS = {"inspect_dataset_structure", "analyze_image_quality", "find_duplicates", "analyze_dimensions"}


def test_full_run_without_llm(synthetic_dataset):
    res = run_visionlab("Is my dataset ready for CNN training?", str(synthetic_dataset), llm=None, verbose=False)
    r = res.report
    assert set(r.analyses_run) == ALL_TOOLS and not r.analyses_not_run
    assert r.recommended_preprocessing and r.narrative_source == "fallback"
    assert r.operations_executed == []                                  # recommendations never executed
    used = [h["tool"] for h in r.tool_history]
    assert "recommend_preprocessing" in used and used.count("find_duplicates") == 1
    levels = {i.aspect: i.level for i in r.readiness}
    assert levels["Duplicate images"] == "problem"                      # cross-class near duplicate
    assert levels["Class distribution"] == "ok" and levels["Dataset organization"] == "problem"  # empty class
    assert "wrong" not in r.executive_summary.lower()
    # state stays compact and JSON-serializable (no arrays)
    st = {k: v for k, v in res.state.items() if k != "messages"}
    assert len(json.dumps(st, default=str)) < 60_000


def test_narrow_request_skips_unneeded_tools(synthetic_dataset):
    res = run_visionlab("Are there any duplicate images?", str(synthetic_dataset), llm=None, verbose=False)
    r = res.report
    assert r.analyses_run == ["find_duplicates"]
    assert r.recommended_preprocessing is None and r.quality_statistics is None
    assert "analyze_image_quality" in r.analyses_not_run
    assert "recommend_preprocessing" not in [h["tool"] for h in r.tool_history]
    assert {i.aspect: i.level for i in r.readiness}["Image quality"] == "not_analyzed"


def test_scripted_llm_decides_and_narrates(synthetic_dataset):
    llm = ScriptedModel(
        script=[call("inspect_dataset_structure", cid="a"), call("find_duplicates", {"hamming_threshold": 3}, "b"),
                AIMessage(content="Done.")],
        structured={"RequestIntent": RequestIntent(needs_structure=True, needs_duplicates=True, focus="structure+dups"),
                    "ReportNarrative": ReportNarrative(executive_summary="LLM summary.", direct_answer="LLM answer.")})
    res = run_visionlab("Check class balance and duplicates", str(synthetic_dataset), llm=llm, verbose=False)
    r = res.report
    assert r.request_plan.source == "llm" and r.narrative_source == "llm"
    assert r.executive_summary == "LLM summary."
    assert [h["tool"] for h in r.tool_history] == ["inspect_dataset_structure", "find_duplicates"]
    assert res.store._last_args["find_duplicates"]["hamming_threshold"] == 3
    assert res.state["step_count"] == 3


def test_step_limit_prevents_infinite_loop(synthetic_dataset):
    llm = ScriptedModel(script=[call("find_duplicates")],               # model repeats forever
                        structured={"RequestIntent": RequestIntent(needs_duplicates=True),
                                    "ReportNarrative": ReportNarrative(executive_summary="s", direct_answer="a")})
    res = run_visionlab("duplicates?", str(synthetic_dataset), llm=llm, max_steps=3, verbose=False)
    assert res.state["step_count"] == 3 and res.report.analyses_run == ["find_duplicates"]
    statuses = [h["status"] for h in res.report.tool_history]
    assert statuses[0] == "ok" and set(statuses[1:]) == {"cached"}


def test_llm_failure_falls_back(synthetic_dataset):
    llm = ScriptedModel(fail=True, structured={"RequestIntent": RuntimeError("quota"),
                                               "ReportNarrative": RuntimeError("quota")})
    res = run_visionlab("Prepare my dataset for CNN training", str(synthetic_dataset), llm=llm, verbose=False)
    r = res.report
    assert set(r.analyses_run) == ALL_TOOLS and r.recommended_preprocessing
    assert r.request_plan.source == "heuristic" and r.narrative_source == "fallback"
    assert len(res.state["errors"]) >= 3


def test_agent_skipping_required_tool_is_filled_by_graph(synthetic_dataset):
    llm = ScriptedModel(script=[AIMessage(content="I think we are done.")],     # model never calls tools
                        structured={"RequestIntent": RequestIntent(needs_quality=True, needs_duplicates=True),
                                    "ReportNarrative": ReportNarrative(executive_summary="s", direct_answer="a")})
    res = run_visionlab("quality and duplicates", str(synthetic_dataset), llm=llm, verbose=False)
    assert set(res.report.analyses_run) == {"analyze_image_quality", "find_duplicates"}
    assert all("[run by graph finalize step]" in h["message"] for h in res.report.tool_history)


def test_target_size_from_request(synthetic_dataset):
    res = run_visionlab("Full assessment, I want a 224 px input size", str(synthetic_dataset), llm=None, verbose=False)
    assert res.report.suggested_cnn_input["input_size"] == 224


def test_intent_heuristics():
    assert heuristic_request_plan("any blurry images?").needs_quality
    p = normalize_plan(heuristic_request_plan("preprocess my data"))
    assert p.needs_recommendations and p.needs_structure and p.needs_dimensions
    vague = normalize_plan(heuristic_request_plan("hello"))
    assert vague.needs_recommendations                                   # vague -> everything


def test_routing_functions():
    plan = {"needs_duplicates": True}
    s = {"request_plan": plan, "messages": [call("find_duplicates")], "step_count": 1, "max_steps": 3, "errors": []}
    assert route_after_decision(s) == "tools"
    s["messages"] = [AIMessage(content="done")]
    assert route_after_decision(s) == "finalize"                         # required analysis missing
    s["duplicate_results"] = {"x": 1}
    assert route_after_decision(s) == "report"
    assert route_after_evaluation(s) == "decide"
    s["step_count"] = 3
    assert limits_hit(s) and route_after_evaluation(s) == "report"
    s2 = dict(s, step_count=0, errors=["e"] * 4)
    assert limits_hit(s2)


def test_markdown_and_save(synthetic_dataset, tmp_path):
    res = run_visionlab("full assessment", str(synthetic_dataset), llm=None, verbose=False)
    md = report_to_markdown(res.report)
    for section in ("## 2. Images per class", "## 5. Duplicate detection", "## 8. Recommended preprocessing (NOT yet executed)",
                    "## 10. Warnings and limitations", "## Tool execution history"):
        assert section in md
    j, m = save_report(res.report, tmp_path)
    assert json.loads(j.read_text())["dataset_dir"] and m.read_text().startswith("# VisionLab")


def test_downscale_recommended_for_uniform_large_images(tmp_path):
    from config.settings import PreprocessingConfig
    from preprocessing.pipeline import config_from_plan
    rng = np.random.default_rng(1)
    for c in ("x", "y"):
        (tmp_path / c).mkdir()
        for i in range(6):
            cv2.imwrite(str(tmp_path / c / f"{i}.png"), rng.integers(0, 255, (512, 512, 3), dtype=np.uint8))
    res = run_visionlab("full assessment", str(tmp_path), llm=None, verbose=False)
    recs = {r.operation: r for r in res.report.recommended_preprocessing}
    assert recs["resize_to_fixed_input_size"].status == "not_needed"
    assert recs["downscale_for_model_input"].status == "recommended"
    cfg = config_from_plan(res.store.plan, {"downscale_for_model_input"}, input_size=224)
    assert cfg.resize and cfg.input_size == 224


def test_user_target_size_forces_resize_recommendation(tmp_path):
    rng = np.random.default_rng(2)
    for c in ("x", "y"):
        (tmp_path / c).mkdir()
        for i in range(6):
            cv2.imwrite(str(tmp_path / c / f"{i}.png"), rng.integers(0, 255, (300, 300, 3), dtype=np.uint8))
    res = run_visionlab("Full assessment, I will use 224 px input", str(tmp_path), llm=None, verbose=False)
    recs = {r.operation: r for r in res.report.recommended_preprocessing}
    assert recs["resize_to_fixed_input_size"].status == "recommended"
    assert "224" in recs["resize_to_fixed_input_size"].rationale
    assert "downscale_for_model_input" not in recs
    levels = {i.aspect: i.level for i in res.report.readiness}
    assert levels["Required preprocessing"] == "warning"           # resize is a non-routine necessary step


def test_no_pointless_downscale_for_300px(tmp_path):
    rng = np.random.default_rng(3)
    for c in ("x", "y"):
        (tmp_path / c).mkdir()
        for i in range(6):
            cv2.imwrite(str(tmp_path / c / f"{i}.png"), rng.integers(0, 255, (300, 300, 3), dtype=np.uint8))
    res = run_visionlab("full assessment", str(tmp_path), llm=None, verbose=False)
    ops = {r.operation for r in res.report.recommended_preprocessing}
    assert "downscale_for_model_input" not in ops
    assert {i.aspect: i.level for i in res.report.readiness}["Required preprocessing"] == "ok"


def test_agent_on_index_matches_direct_and_emits_events(synthetic_dataset):
    from core.scan import scan_dataset
    direct = run_visionlab("full assessment", str(synthetic_dataset), llm=None, verbose=False)
    events = []
    fast = run_visionlab("full assessment", str(synthetic_dataset), llm=None, verbose=False,
                         index=scan_dataset(synthetic_dataset), on_event=events.append)
    a, b = direct.report.model_dump(), fast.report.model_dump()
    for k in ("generated_utc", "tool_history"):
        a.pop(k); b.pop(k)
    a["duplicate_results"].pop("notes"); b["duplicate_results"].pop("notes")   # legacy O(n^2) note
    assert a == b                                              # same report, fast engine
    nodes = [e["node"] for e in events]
    assert nodes[0] == "request_understanding" and nodes[-1] == "report_generation"
    assert {"agent_decision", "tool_execution", "result_evaluation"} <= set(nodes)


def test_ui_thresholds_reach_the_tools(synthetic_dataset):
    from config.settings import DuplicateConfig, QualityConfig
    res = run_visionlab("full assessment", str(synthetic_dataset), llm=None, verbose=False,
                        quality_cfg=QualityConfig(mode="absolute"), dup_cfg=DuplicateConfig(hamming_threshold=1))
    assert res.report.quality_statistics["mode_used"] == "absolute"
    assert res.report.duplicate_results["hamming_threshold"] == 1


def test_pipeline_parallel_equals_sequential(synthetic_dataset, tmp_path):
    import hashlib
    from config.settings import PreprocessingConfig
    from preprocessing.pipeline import PipelineCancelled, run_pipeline
    cfg = PreprocessingConfig(input_size=32, clahe=True)
    ev = []
    a = run_pipeline(synthetic_dataset, tmp_path / "a", cfg, workers=1)
    b = run_pipeline(synthetic_dataset, tmp_path / "b", cfg, workers=4, progress=ev.append)
    h = lambda root: {str(p.relative_to(root)): hashlib.md5(p.read_bytes()).hexdigest()
                      for p in sorted(root.rglob("*.png"))}
    assert h(tmp_path / "a") == h(tmp_path / "b") and a.operation_counts == b.operation_counts
    assert ev[-1]["done"] == ev[-1]["total"] == 31 and ev[-1]["unreadable"] == 1   # 30 ok + 1 corrupted
    import pytest
    with pytest.raises(PipelineCancelled):
        run_pipeline(synthetic_dataset, tmp_path / "c", cfg, cancel=lambda: True)
