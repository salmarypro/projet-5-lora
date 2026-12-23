import pandas as pd
import pytest

from lora_zellige.compare import paired_differences


def make_run(style: list[float], order=None) -> pd.DataFrame:
    df = pd.DataFrame({
        "category": "in_domain",
        "prompt_id": ["p0", "p0", "p1", "p1"],
        "seed": [0, 1, 0, 1],
        "clip_t": 28.0,
        "style_sim": style,
        "ref_sim": float("nan"),
        "max_train_sim": 0.5,
    })
    return df if order is None else df.iloc[order]


def test_paired_differences_matches_prompt_and_seed():
    ref = make_run([0.1, 0.2, 0.3, 0.4])
    other = make_run([0.2, 0.3, 0.4, 0.5], order=[3, 1, 0, 2])   # ordre des lignes indifférent
    out = paired_differences(ref, other).set_index("metric")
    assert out.loc["style_sim", "diff"] == pytest.approx(0.1)
    assert out.loc["style_sim", "beyond_noise"]          # même hausse partout : hors du bruit
    assert not out.loc["clip_t", "beyond_noise"]         # aucun écart
    assert "ref_sim" not in out.index                    # métrique absente de la catégorie


def test_paired_differences_inconsistent_prompts_are_noise():
    out = paired_differences(make_run([0.3] * 4), make_run([0.5, 0.5, 0.2, 0.2])).set_index("metric")
    assert not out.loc["style_sim", "beyond_noise"]      # un prompt monte, l'autre baisse
