from pathlib import Path

from lora_zellige.demo import example_prompts, read_trigger, with_trigger

ROOT = Path(__file__).resolve().parents[1]
PROMPTS = ROOT / "configs" / "prompts.yaml"


def test_with_trigger_adds_once():
    trigger = read_trigger(PROMPTS)
    assert with_trigger("a teapot", trigger, add=True) == trigger + "a teapot"
    # déjà présent : pas de doublon
    assert with_trigger(trigger + "a teapot", trigger, add=True) == trigger + "a teapot"
    assert with_trigger("  a teapot ", trigger, add=False) == "a teapot"


def test_example_prompts_come_from_evaluation_set():
    examples = example_prompts(PROMPTS)
    assert len(examples) == 10
    assert all(isinstance(p, str) and p for p in examples)
