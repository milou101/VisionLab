import matplotlib
matplotlib.use("Agg")

from agent.graph import run_visionlab
from agent.nodes import extract_target_size
from agent.reporting import save_html_report
from visualization.plots import make_all_plots


def test_make_all_plots_and_html(synthetic_dataset, tmp_path):
    res = run_visionlab("full assessment", str(synthetic_dataset), llm=None, verbose=False)
    paths = make_all_plots(res.store, tmp_path / "figs")
    for name in ("class_distribution", "brightness_distribution", "blur_distribution",
                 "dimension_distribution", "blur_extremes", "duplicate_examples"):
        assert paths[name].exists() and paths[name].stat().st_size > 2000, name
    html = save_html_report(res.report, paths, tmp_path / "r.html").read_text()
    assert "data:image/png;base64" in html and "<table>" in html and "Images per class" in html


def test_partial_analysis_skips_charts(synthetic_dataset, tmp_path):
    res = run_visionlab("any duplicate images?", str(synthetic_dataset), llm=None, verbose=False)
    paths = make_all_plots(res.store, tmp_path)
    assert set(paths) == {"duplicate_examples"}


def test_extract_target_size():
    assert extract_target_size("I plan to use 224 px input") == 224
    assert extract_target_size("resize to 128x128 please") == 128
    assert extract_target_size("input size of 256") == 256
    assert extract_target_size("640x480 images") is None
    assert extract_target_size("my text is fine, 500 images") is None
