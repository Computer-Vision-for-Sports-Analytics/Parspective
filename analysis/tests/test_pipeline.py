"""Pipeline after pose extraction, result schema, config and CLI (no model needed)."""

import json
import sys
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError
from synthetic import StrokeSpec, make_sequence
from typer.testing import CliRunner

import parspective
from parspective.cli import _review, app, format_report
from parspective.config import AnalysisConfig, default_config_path, load_config
from parspective.pipeline import analyze_pose
from parspective.result import AnalysisResult


def test_bundled_yaml_matches_code_defaults():
    # Keeps metrics.yaml and the pydantic defaults from drifting apart.
    assert load_config() == AnalysisConfig()


def test_unknown_config_key_is_rejected(tmp_path):
    data = yaml.safe_load(default_config_path().read_text(encoding="utf-8"))
    data["tempo"]["target_ration"] = 2.0  # typo
    bad = tmp_path / "metrics.yaml"
    bad.write_text(yaml.safe_dump(data), encoding="utf-8")
    with pytest.raises(ValidationError):
        load_config(bad)


def test_result_shape_and_json_round_trip():
    specs = [StrokeSpec(900, 450), StrokeSpec(850, 440), StrokeSpec(920, 450)]
    seq, _ = make_sequence(specs, fps=60)
    result = analyze_pose(seq, "right", filename="synthetic.mp4")

    assert result.schema_version == parspective.SCHEMA_VERSION
    assert result.provisional is True
    assert [s.index for s in result.strokes] == [1, 2, 3]
    for s in result.strokes:
        p = s.phases
        assert p.address.time_ms <= p.takeaway.time_ms < p.top.time_ms < p.impact.time_ms
        assert p.takeaway.frame < p.top.frame < p.impact.frame
        expected = s.tempo.backswing_ms / s.tempo.forward_swing_ms
        assert s.tempo.ratio == pytest.approx(expected, abs=1e-2)
    assert result.tempo_summary.stroke_count == 3
    assert result.tempo_summary.consistency == "consistent"
    assert not any("fps" in w for w in result.warnings)  # 60 fps: no low-fps warning

    data = json.loads(result.model_dump_json())
    assert AnalysisResult.model_validate(data) == result


def test_low_fps_warning():
    seq, _ = make_sequence([StrokeSpec(900, 450)], fps=30)
    result = analyze_pose(seq, "right")
    assert any("60 fps" in w for w in result.warnings)


def test_report_mentions_each_stroke_and_summary():
    seq, _ = make_sequence([StrokeSpec(900, 450), StrokeSpec(700, 500)], fps=60)
    report = format_report(analyze_pose(seq, "right", filename="x.mp4"))
    assert "x.mp4" in report
    assert "Variable" in report or "Consistent" in report
    assert report.count(":1") >= 4


def _fake_run(calls):
    seq, _ = make_sequence([StrokeSpec(900, 450)], fps=60)

    def run(video, **kwargs):
        calls.append(kwargs)
        return analyze_pose(seq, "right", filename=video.name)

    return run


def test_cli_writes_to_results_folder_by_default(tmp_path, monkeypatch):
    video = tmp_path / "alex_right_01.mp4"
    video.write_bytes(b"")
    calls = []
    monkeypatch.setattr("parspective.pipeline.analyze", _fake_run(calls))
    monkeypatch.chdir(tmp_path)

    out = CliRunner().invoke(app, ["analyze", str(video)])

    assert out.exit_code == 0, out.output
    folder = tmp_path / "results" / "alex_right_01"
    assert AnalysisResult.model_validate_json((folder / "result.json").read_text()).strokes
    assert calls[0]["overlay_path"] == Path("results") / "alex_right_01" / "overlay.mp4"


def test_cli_no_overlay_and_custom_out_dir(tmp_path, monkeypatch):
    video = tmp_path / "putt.mp4"
    video.write_bytes(b"")
    calls = []
    monkeypatch.setattr("parspective.pipeline.analyze", _fake_run(calls))

    out_dir = tmp_path / "elsewhere"
    result = CliRunner().invoke(
        app, ["analyze", str(video), "--out-dir", str(out_dir), "--no-overlay"]
    )

    assert result.exit_code == 0, result.output
    assert (out_dir / "result.json").is_file()
    assert calls[0]["overlay_path"] is None


def test_cli_help_lists_analyze():
    out = CliRunner().invoke(app, ["--help"])
    assert out.exit_code == 0
    assert "analyze" in out.output


def test_tempo_and_shoulder_tilt_from_one_run():
    import numpy as np

    seq, _ = make_sequence(
        [StrokeSpec(900, 450), StrokeSpec(900, 450)],
        fps=60,
        tilt_deg=lambda t: np.full_like(t, 4.0),
    )
    result = analyze_pose(seq, "right")
    assert len(result.strokes) == 2
    for s in result.strokes:
        assert s.tempo.ratio == pytest.approx(2.0, abs=0.15)
        assert s.shoulder_tilt.address_deg == pytest.approx(4.0, abs=0.1)
        assert s.shoulder_tilt.change_deg == pytest.approx(0.0, abs=0.1)
        assert s.shoulder_tilt.rating == "steady"
    summary = result.shoulder_tilt_summary
    assert summary.mean_abs_deg == pytest.approx(4.0, abs=0.1)
    assert summary.over_threshold_pct == 0
    assert summary.steady_count == 2
    report = format_report(result)
    assert "Shoulder tilt" in report
    assert "steady" in report


@pytest.mark.parametrize("hand", ["right", "left"])
def test_shoulder_rock_is_positive_for_either_hand(hand):
    import numpy as np

    # The lead shoulder drops 6 degrees during the backswing and comes back by impact.
    _, (truth,) = make_sequence([StrokeSpec(900, 450)], fps=60)
    events = [0.0, truth.takeaway_ms, truth.top_ms, truth.impact_ms]
    seq, _ = make_sequence(
        [StrokeSpec(900, 450)],
        fps=60,
        hand=hand,
        tilt_deg=lambda t: np.interp(t, events, [0.0, 0.0, 6.0, 0.0]),
    )
    tilt = analyze_pose(seq, hand).strokes[0].shoulder_tilt
    assert tilt.rock_deg == pytest.approx(6.0, abs=1.0)
    assert tilt.change_deg == pytest.approx(0.0, abs=1.0)
    assert tilt.rating == "steady"


def _fake_capture(video_path):
    def capture(out, seconds, camera_index):
        video_path.write_bytes(b"")
        capture.args = (out, seconds, camera_index)
        return video_path

    return capture


def test_cli_record_records_analyzes_and_reviews(tmp_path, monkeypatch):
    video = tmp_path / "my_putt.mp4"
    capture = _fake_capture(video)
    reviewed = []
    monkeypatch.setattr("parspective.camera.ask_permission", lambda: True)
    monkeypatch.setattr("parspective.camera.capture_putt", capture)
    monkeypatch.setattr("parspective.pipeline.analyze", _fake_run([]))
    monkeypatch.setattr("parspective.cli._review", lambda *args: reviewed.append(args))
    monkeypatch.chdir(tmp_path)

    out = CliRunner().invoke(
        app, ["record", "--video", str(video), "--seconds", "12", "--camera", "1"]
    )

    assert out.exit_code == 0, out.output
    assert capture.args == (video, 12.0, 1)
    assert "Shoulder tilt" in out.output
    assert (tmp_path / "results" / "my_putt" / "result.json").is_file()
    ((result, overlay),) = reviewed
    assert len(result.strokes) == 1
    assert overlay == Path("results") / "my_putt" / "overlay.mp4"


def test_review_plays_the_video_when_the_server_is_not_installed(monkeypatch):
    opened = []
    monkeypatch.setitem(sys.modules, "app.review", None)  # makes the import fail
    monkeypatch.setattr("parspective.cli._open_file", opened.append)
    seq, _ = make_sequence([StrokeSpec(900, 450)], fps=60)
    _review(analyze_pose(seq, "right"), Path("overlay.mp4"))
    assert opened == [Path("overlay.mp4")]


def test_cli_review_needs_the_overlay(tmp_path):
    video = tmp_path / "putt.mp4"
    video.write_bytes(b"")
    out = CliRunner().invoke(app, ["analyze", str(video), "--review", "--no-overlay"])
    assert out.exit_code == 2


def test_cli_record_stops_without_permission(monkeypatch):
    monkeypatch.setattr("parspective.camera.ask_permission", lambda: False)
    out = CliRunner().invoke(app, ["record"])
    assert out.exit_code == 0
    assert "Nothing was recorded" in out.output


def test_cli_record_quit_does_not_analyze(monkeypatch):
    calls = []
    monkeypatch.setattr("parspective.camera.ask_permission", lambda: True)
    monkeypatch.setattr("parspective.camera.capture_putt", lambda *a: None)
    monkeypatch.setattr("parspective.pipeline.analyze", _fake_run(calls))
    out = CliRunner().invoke(app, ["record"])
    assert out.exit_code == 0
    assert "Quit" in out.output
    assert calls == []
