"""Tests du nettoyage des notices (FR-02, FR-03)."""
from src.ingestion.extract import (
    drop_repeated_elements, drop_summary_bullets, normalize_text, strip_title, to_iso,
)


def test_strip_title_removes_number_and_title():
    text, stripped = strip_title(
        "4 CONTRAINDICATIONS Metformin tablets are contraindicated", ["CONTRAINDICATIONS"]
    )
    assert stripped
    assert text.startswith("Metformin")


def test_strip_title_ignores_case():
    # Défaut rencontré : le titre « Drug Interactions » (ancien format) n'était pas reconnu.
    _, stripped = strip_title("Drug Interactions When given concurrently", ["DRUG INTERACTIONS"])
    assert stripped


def test_strip_title_accepts_ampersand_variant():
    # Défaut rencontré : « DOSAGE & ADMINISTRATION » n'était pas dans la liste des titres.
    titles = ["DOSAGE AND ADMINISTRATION", "DOSAGE & ADMINISTRATION"]
    text, stripped = strip_title("2 DOSAGE & ADMINISTRATION Adult starting dose", titles)
    assert stripped
    assert text.startswith("Adult")


def test_strip_title_tries_longest_title_first():
    titles = ["WARNINGS AND PRECAUTIONS", "WARNINGS"]
    text, _ = strip_title("5 WARNINGS AND PRECAUTIONS - Lactic Acidosis", titles)
    assert text.startswith("- Lactic")


def test_strip_title_leaves_text_without_title_untouched():
    original = "Use in Pregnancy Routine use of diuretics"
    text, stripped = strip_title(original, ["USE IN SPECIFIC POPULATIONS"])
    assert not stripped
    assert text == original


def test_normalize_text_puts_bullets_on_separate_lines():
    out = normalize_text("with: \u2022 Severe renal\u00a0impairment. \u2022 Hypersensitivity.")
    assert out == "with:\n- Severe renal impairment.\n- Hypersensitivity."


FULL = (
    "Metformin tablets are contraindicated in patients with:\n"
    "- Severe renal impairment (eGFR below 30 mL/min/1.73 m 2 ) [see Warnings and Precautions (5.1) ].\n"
    "- Hypersensitivity to metformin."
)
SUMMARY = (
    "\n- Severe renal impairment (eGFR below 30 mL/min/1.73 m 2 ) (4 , 5.1)"
    "\n- Hypersensitivity to metformin (4)"
)


def test_drop_summary_bullets_removes_true_duplicates():
    out, dropped = drop_summary_bullets(FULL + SUMMARY)
    assert len(dropped) == 2
    assert out == FULL


def test_drop_summary_bullets_keeps_bullet_with_different_number():
    # Défaut rencontré : une posologie « 100 mg » était supprimée car seuls les mots étaient comparés.
    text = (
        "- Usual starting dose: 50 mg once daily.\n"
        "- Usual starting dose: 100 mg once daily. ( 2.2 )"
    )
    out, dropped = drop_summary_bullets(text)
    assert dropped == []
    assert "100 mg" in out


def test_drop_summary_bullets_drops_bullet_with_same_number():
    text = (
        "- Usual starting dose: 50 mg once daily.\n"
        "- Usual starting dose: 50 mg once daily. ( 2.2 )"
    )
    _, dropped = drop_summary_bullets(text)
    assert len(dropped) == 1


def test_drop_repeated_elements_removes_exact_copies():
    parts = ["2.1 Dose A text here", "2.3 Missed dose text", "2.1 Dose A text here"]
    assert drop_repeated_elements(parts, "test") == parts[:2]


def test_drop_repeated_elements_keeps_longer_variant():
    # Un élément n'est retiré que s'il est entièrement contenu dans ce qui précède.
    parts = ["Alpha beta gamma", "Alpha beta gamma delta"]
    assert drop_repeated_elements(parts, "test") == parts


def test_to_iso():
    assert to_iso("20260827") == "2026-08-27"