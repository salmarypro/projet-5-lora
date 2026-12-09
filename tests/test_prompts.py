from pathlib import Path

import numpy as np

from lora_zellige.metrics import mean_pairwise_cosine, normalize
from lora_zellige.prompts import build_jobs, strip_trigger

ROOT = Path(__file__).resolve().parents[1]
TRIGGER = "zlg_style, zellige mosaic, "


def test_strip_trigger_removes_prefix_only():
    assert strip_trigger(TRIGGER + "a teapot", TRIGGER) == "a teapot"
    assert strip_trigger("a cat on a sofa", TRIGGER) == "a cat on a sofa"


def test_build_jobs_structure():
    jobs, trigger = build_jobs("configs/prompts.yaml", root=ROOT)
    assert trigger == TRIGGER
    by_cat = {}
    for job in jobs:
        by_cat.setdefault(job.category, []).append(job)

    # chaque prompt est généré avec les 3 seeds
    assert len(by_cat["in_domain"]) == 5 * 3
    assert len(by_cat["out_of_domain"]) == 4 * 3
    # le jeton déclencheur n'est ajouté que là où il est demandé
    assert all(j.prompt.startswith(TRIGGER) for j in by_cat["in_domain"])
    assert not any(j.prompt.startswith(TRIGGER) for j in by_cat["out_of_domain"])
    # les légendes de test pointent vers une image réelle et ne doublent pas le jeton
    if "test_captions" in by_cat:
        assert all(j.reference and j.reference.endswith(".png") for j in by_cat["test_captions"])
        assert not any(j.prompt.startswith(TRIGGER * 2) for j in by_cat["test_captions"])
    # noms de fichiers uniques
    assert len({(j.category, j.filename) for j in jobs}) == len(jobs)


def test_mean_pairwise_cosine():
    same = normalize(np.ones((3, 4)))
    assert np.isclose(mean_pairwise_cosine(same), 1.0)
    ortho = np.eye(3)
    assert np.isclose(mean_pairwise_cosine(ortho), 0.0)
    assert np.isnan(mean_pairwise_cosine(ortho[:1]))
