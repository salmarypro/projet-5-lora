import pandas as pd

from lora_zellige.analysis import pareto_mask, select, with_deltas


def summary(rows):
    cols = ["run_name", "rank", "steps", "train_seconds", "style_sim_in_domain",
            "style_sim_test_captions", "ref_sim_test_captions", "style_sim_transfer",
            "clip_t_in_domain", "clip_t_out_of_domain", "style_sim_out_of_domain",
            "max_train_sim_in_domain", "seed_sim_in_domain"]
    return pd.DataFrame(rows, columns=cols)


BASE = ["baseline", 0, 0, 0, 0.50, 0.50, 0.50, 0.20, 28.0, 26.0, 0.01, 0.60, 0.50]


def test_pareto_mask_keeps_non_dominated_points():
    cost = pd.Series([1, 2, 3, 2])
    gain = pd.Series([0.1, 0.3, 0.2, 0.1])
    # (3, 0.2) est dominé par (2, 0.3) ; (2, 0.1) est dominé par (1, 0.1)
    assert pareto_mask(cost, gain).tolist() == [True, True, False, False]


def test_select_respects_guards_and_prefers_cheaper_on_tie():
    df = summary([
        BASE,
        # meilleur style mais copie les images d'entraînement : exclu
        ["copie", 32, 2000, 1200, 0.80, 0.80, 0.70, 0.30, 28.0, 26.0, 0.01, 0.90, 0.60],
        # fort style mais perd 3 points de respect du texte : exclu
        ["texte", 16, 2000, 1000, 0.75, 0.75, 0.65, 0.30, 25.0, 26.0, 0.01, 0.70, 0.55],
        # deux candidats valides à gain quasi égal : le moins coûteux gagne
        ["long", 8, 2000, 900, 0.62, 0.62, 0.56, 0.25, 27.8, 26.0, 0.02, 0.68, 0.52],
        ["court", 8, 1000, 450, 0.615, 0.615, 0.555, 0.25, 27.9, 26.0, 0.02, 0.66, 0.52],
    ])
    chosen, ranked = select(with_deltas(df))
    assert chosen["run_name"] == "court"
    assert not ranked.set_index("run_name").loc[["copie", "texte"], "all_ok"].any()
