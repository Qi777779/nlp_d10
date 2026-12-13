"""Prompt variant selection must not disturb the frozen baseline hashes."""

from __future__ import annotations

import pytest

from nlp_final.config import load_config
from nlp_final.io import digest
from nlp_final.prompts import (
    PROMPT_VARIANTS,
    SYSTEM_PROMPT,
    SYSTEM_PROMPT_CONCISE,
    prompt_version,
    system_prompt,
)


def test_default_variant_is_the_frozen_prompt():
    assert system_prompt() == SYSTEM_PROMPT
    assert system_prompt("default") == SYSTEM_PROMPT
    assert prompt_version("default") == "baseline-cited-v3"


def test_concise_variant_differs_only_by_length_clause():
    assert SYSTEM_PROMPT_CONCISE != SYSTEM_PROMPT
    assert "Add only necessary explanation." not in SYSTEM_PROMPT_CONCISE
    assert "ONE short sentence" in SYSTEM_PROMPT_CONCISE
    # The refusal contract must survive: a concise run is still comparable.
    assert "insufficient to answer the question" in SYSTEM_PROMPT_CONCISE
    assert prompt_version("concise").endswith("-concise")


def test_unknown_variant_fails_fast():
    with pytest.raises(ValueError, match="prompt_variant must be one of"):
        system_prompt("verbose")


def test_default_variant_is_absent_from_config_dict():
    """Historical config hashes must not change when the field defaults."""
    baseline = load_config("configs/baseline.yaml")
    assert "prompt_variant" not in baseline
    assert digest(baseline) == "05719cf29d635320571a2a1f447af31455bbdf7473b9fac088d4e0fdd09246b2"


def test_concise_variant_is_recorded_in_config_dict():
    concise = load_config("configs/prompt/concise.yaml")
    assert concise["prompt_variant"] == "concise"
    assert digest(concise) != digest(load_config("configs/baseline.yaml"))


def test_every_variant_has_a_distinct_version_and_hash():
    """Manifests must be able to tell variants apart from the two recorded fields alone."""
    versions = {prompt_version(v) for v in PROMPT_VARIANTS}
    hashes = {digest(p) for p in PROMPT_VARIANTS.values()}
    assert len(versions) == len(PROMPT_VARIANTS)
    assert len(hashes) == len(PROMPT_VARIANTS)


def test_c_upstream_check_accepts_every_registered_prompt():
    """C must accept a concise draft; a hard-coded default hash used to reject it."""
    from c_postprocessing.runner import ACCEPTED_PROMPT_HASHES

    assert set(ACCEPTED_PROMPT_HASHES.values()) == set(PROMPT_VARIANTS)
    for variant, prompt in PROMPT_VARIANTS.items():
        assert ACCEPTED_PROMPT_HASHES[digest(prompt)] == variant
