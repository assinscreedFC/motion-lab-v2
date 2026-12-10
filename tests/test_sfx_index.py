import shutil
import subprocess

import pytest
import sfx_index

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg absent")


def make_tone(path, delay_ms: int = 0, seconds: float = 1.0, volume: float = 0.5) -> None:
    """Sinus stéréo à `volume`, silence de `delay_ms` en tête : l'attaque mesurée doit tomber sur ce silence."""
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"sine=frequency=440:duration={seconds}",
         "-af", f"adelay={delay_ms}|{delay_ms},volume={volume}", "-ac", "2", str(path)],
        check=True,
    )


def test_slug_keeps_readable_ascii_ids():
    assert (
        sfx_index.slug("Cinematic Sound Design - Interface & Infographics")
        == "Cinematic-Sound-Design-Interface-Infographics"
    )
    assert sfx_index.slug("impactWood_heavy_002") == "impactWood_heavy_002"


def test_tags_come_from_folder_and_file_name():
    tags = sfx_index.tags_for("kenney-impact", "impactWood_heavy_002.ogg")
    assert {"impact", "wood", "heavy"} <= set(tags)
    assert "002" not in tags and "ogg" not in tags


@needs_ffmpeg
def test_measure_reads_duration_peak_and_attack(tmp_path):
    src = tmp_path / "clip.wav"
    make_tone(src, delay_ms=200, seconds=1.0, volume=0.5)
    mesure = sfx_index.mesure(src)
    assert mesure["duree"] == pytest.approx(1.2, abs=0.05)
    assert mesure["pic_dbfs"] == pytest.approx(-27.1, abs=0.3)  # volumedetect de ffmpeg sur ce même fichier
    assert mesure["attaque"] == pytest.approx(0.2, abs=0.01)
    assert mesure["rms_dbfs"] < mesure["pic_dbfs"]


@needs_ffmpeg
def test_build_index_lists_each_audio_file_with_stable_id(tmp_path):
    make_tone(tmp_path / "kenney-impact" / "impactWood_heavy_002.wav", delay_ms=50)
    (tmp_path / "kenney-impact" / "notes.txt").write_text("pas un son", encoding="utf-8")
    entries, errors = sfx_index.build_index(tmp_path)
    assert errors == []
    assert [e["id"] for e in entries] == ["kenney-impact/impactWood_heavy_002"]
    assert entries[0]["chemin"] == "kenney-impact/impactWood_heavy_002.wav"
    assert {"impact", "wood"} <= set(entries[0]["tags"])


@needs_ffmpeg
def test_build_index_reports_unreadable_file_without_stopping(tmp_path):
    make_tone(tmp_path / "ok" / "bon.wav")
    (tmp_path / "ok" / "casse.wav").write_bytes(b"pas du tout un wav")
    entries, errors = sfx_index.build_index(tmp_path)
    assert [e["id"] for e in entries] == ["ok/bon"]
    assert len(errors) == 1 and "casse.wav" in errors[0]


@needs_ffmpeg
def test_build_index_gives_distinct_ids_to_same_stem_with_other_extension(tmp_path):
    make_tone(tmp_path / "pack" / "clic.wav")
    make_tone(tmp_path / "pack" / "clic.mp3")
    entries, errors = sfx_index.build_index(tmp_path)
    ids = [e["id"] for e in entries]
    assert errors == [] and len(set(ids)) == 2
    assert all(i.startswith("pack/clic") for i in ids)


@needs_ffmpeg
def test_build_index_reports_silent_file_as_error(tmp_path):
    silence = tmp_path / "vide" / "silence.wav"
    silence.parent.mkdir(parents=True)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo",
                    "-t", "0.5", str(silence)], check=True)
    entries, errors = sfx_index.build_index(tmp_path)
    assert entries == [] and "silence" in errors[0]


def test_write_index_writes_json_next_to_sounds(tmp_path):
    out = tmp_path / "index.json"
    sfx_index.write_index([{"id": "a/b"}], ["c.wav : erreur"], out)
    assert '"a/b"' in out.read_text(encoding="utf-8") and "c.wav" in out.read_text(encoding="utf-8")


def test_ids_distincts_quand_deux_noms_donnent_le_meme_slug(tmp_path):
    """« a b » et « a-b » donnent le même slug : les deux ids doivent rester distincts."""
    fichiers = [tmp_path / "pack" / "a b.wav", tmp_path / "pack" / "a-b.wav"]
    ids = sfx_index._ids(fichiers, tmp_path)
    assert len(set(ids.values())) == 2


def test_slug_ne_produit_jamais_de_segment_relatif():
    for brut in ("..", ".", "a..b", "..."):
        morceau = sfx_index.slug(brut)
        assert ".." not in morceau and morceau not in ("", ".", "..")


def test_write_index_garde_l_ancien_fichier_si_l_ecriture_echoue(tmp_path, monkeypatch):
    out = tmp_path / "index.json"
    out.write_text("ancien", encoding="utf-8")

    def casse(src, dst):
        raise OSError("disque plein")

    monkeypatch.setattr(sfx_index.os, "replace", casse)
    with pytest.raises(OSError):
        sfx_index.write_index([{"id": "a/b"}], [], out)
    assert out.read_text(encoding="utf-8") == "ancien"


def test_decodage_ffmpeg_a_un_delai_maximum(tmp_path, monkeypatch):
    appels = []

    def faux(args, **kwargs):
        appels.append(kwargs)
        return subprocess.CompletedProcess(args, 0, stdout=b"", stderr=b"")

    monkeypatch.setattr(sfx_index.subprocess, "run", faux)
    with pytest.raises(ValueError):
        sfx_index._decode(tmp_path / "x.wav")
    assert appels[0].get("timeout") == sfx_index.DELAI_FFMPEG_S
