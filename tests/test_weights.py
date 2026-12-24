from pathlib import Path

from lora_zellige.weights import WEIGHTS_FILE, find

REL = Path("outputs/r32_s2000/step_2000")


def make_weights(folder: Path) -> Path:
    folder.mkdir(parents=True)
    (folder / WEIGHTS_FILE).write_bytes(b"x")
    return folder


def test_find_prefers_grid_backup(tmp_path):
    drive = tmp_path / "drive"
    expected = make_weights(drive / "phase4" / REL)
    make_weights(drive / "ailleurs" / "r32_s2000" / "step_2000")
    assert find(REL, drive) == expected


def test_find_searches_whole_drive_folder(tmp_path):
    drive = tmp_path / "drive"
    elsewhere = make_weights(drive / "outputs_phase4" / "r32_s2000" / "step_2000")
    assert find(REL, drive) == elsewhere


def test_find_returns_none_when_missing(tmp_path):
    drive = tmp_path / "drive"
    drive.mkdir()
    make_weights(drive / "r32_s2000" / "step_500")        # autre étape : ne doit pas convenir
    assert find(REL, drive) is None
