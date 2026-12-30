"""Synthetic data and simulated drift. No real patient data is used."""
from __future__ import annotations

from contextlib import contextmanager

from capstone3 import synth

# Document types the model has NEVER seen (new titles, new vocabulary).
NEW_TYPES = {
    "therapy": ("PHYSICAL THERAPY FLOWSHEET", (2, 5),
                "gait mobility range motion strengthening repetitions therapist goals balance "
                "ambulation transfers tolerance session minutes".split()),
    "pharmacy": ("PHARMACY RECONCILIATION", (1, 4),
                 "dispense tablet capsule dosage frequency route pharmacist interaction formulary "
                 "quantity substitution verified list".split()),
    "billing": ("PRIOR AUTHORIZATION FORM", (1, 3),
                "insurer member policy approval request coverage code units requested denial "
                "appeal criteria submitted benefit".split()),
}

SCENARIOS = ("stable", "scan_noise", "new_doc_types")


@contextmanager
def _doc_types(types: dict):
    old = synth.DOC_TYPES
    synth.DOC_TYPES = types
    try:
        yield
    finally:
        synth.DOC_TYPES = old


# Known types that are hidden from a helper model to imitate "content never seen before".
HOLDOUT_FOLDS = (("discharge", "lab"), ("operative", "radiology"), ("ed", "progress"))


def make_type_docs(n: int, seed: int, types, difficulty: str = "hard", start_id: int = 0):
    """Documents made only of the given known document types."""
    with _doc_types({k: synth.DOC_TYPES[k] for k in types}):
        return synth.make_dataset(n, seed, start_id, difficulty)


def known_types() -> list[str]:
    return list(synth.DOC_TYPES)


def make_docs(n: int, seed: int, scenario: str = "stable", difficulty: str = "hard",
              start_id: int = 0) -> list[dict]:
    if scenario == "stable":
        return synth.make_dataset(n, seed, start_id, difficulty)
    if scenario == "mild_noise":          # used only to TRAIN the error predictor
        return synth.make_dataset(n, seed, start_id, difficulty, ocr_rate=0.07,
                                  marker_dropout=0.55, header_dropout=0.40)
    if scenario == "scan_noise":          # bad scanner: heavy OCR errors, lost headers
        return synth.make_dataset(n, seed, start_id, difficulty, ocr_rate=0.12,
                                  marker_dropout=0.65, header_dropout=0.45)
    if scenario == "new_doc_types":       # 70% of documents come from a new source
        k = int(round(0.7 * n))
        with _doc_types(NEW_TYPES):
            new = synth.make_dataset(k, seed, start_id, difficulty)
        return new + synth.make_dataset(n - k, seed + 1, start_id + k, difficulty)
    raise ValueError(f"unknown scenario {scenario}")
