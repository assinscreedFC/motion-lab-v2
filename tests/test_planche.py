import shutil
import subprocess

import planche
import pytest


def test_sample_times_inside_the_part_shown():
    plan = {"de": 2.0, "a": 4.0, "t0": 1.0}
    times = planche.sample_times(plan, frames=150)
    assert times[0] == pytest.approx(1.0)
    assert times[2] == pytest.approx(3.0 - planche.END_MARGIN)
    assert times[1] == pytest.approx((times[0] + times[2]) / 2)


def test_sample_times_clamped_to_file_length():
    times = planche.sample_times({"de": 0.0, "a": 10.0}, frames=30)  # fichier de 1 s, tenu ensuite
    assert times[2] == pytest.approx(1.0 - planche.END_MARGIN)


def test_label_text():
    plan = {"de": 0.9, "a": 2.75, "mode": "plein", "scene": "scenes/s01-tall.mp4"}
    assert planche.label(3, plan) == "PLAN 3 · PLEIN · 0.90-2.75 s · s01-tall.mp4"


def test_label_escapes_drawtext_specials():
    assert planche.escape_drawtext("a:b'c%") == "a\\:b\u2019c\\%"


def test_scene_plans_keeps_order_and_numbers():
    plans = [{"mode": "visage"}, {"mode": "A", "scene": "s1"}, {"mode": "plein", "scene": "s2"}]
    assert [(n, p["scene"]) for n, p in planche.scene_plans(plans)] == [(2, "s1"), (3, "s2")]


def test_main_without_scene(tmp_path, capsys):
    (tmp_path / "montage.json").write_text('{"plans": [{"de": 0, "a": 1, "mode": "visage"}]}', encoding="utf-8")
    assert planche.main([str(tmp_path)]) == 0
    assert "aucune scène" in capsys.readouterr().out


def test_main_missing_montage(tmp_path, capsys):
    assert planche.main([str(tmp_path)]) == 1
    assert "montage.json" in capsys.readouterr().err


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg absent")
def test_build_sheet(tmp_path):
    scenes = tmp_path / "scenes"
    scenes.mkdir()
    for name, size in (("s01-tall.mp4", "1080x1920"), ("s02-wide.mp4", "1080x960")):
        subprocess.run(
            ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"testsrc=size={size}:rate=30:duration=1",
             "-pix_fmt", "yuv420p", str(scenes / name)],
            check=True,
        )
    (tmp_path / "montage.json").write_text(
        '{"plans": [{"de": 0, "a": 1, "mode": "plein", "scene": "scenes/s01-tall.mp4"},'
        ' {"de": 1, "a": 2, "mode": "A", "scene": "scenes/s02-wide.mp4"}]}',
        encoding="utf-8",
    )
    assert planche.main([str(tmp_path)]) == 0
    out = tmp_path / "work" / "planche.png"
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "stream=width,height", "-of", "csv=p=0", str(out)],
        capture_output=True, text=True, check=True,
    )
    width, height = map(int, probe.stdout.strip().split(","))
    assert height == 2 * (planche.THUMB_H + planche.LABEL_H)
    assert width >= 3 * planche.THUMB_H * 1080 // 960
