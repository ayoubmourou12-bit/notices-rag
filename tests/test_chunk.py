"""Tests du découpage en morceaux (FR-04)."""
from src.ingestion.chunk import (
    chunk_fixed, chunk_section, count_words, explode, find_subsections, merge_small, split_segments,
)

DOC = {"doc_id": "x", "set_id": "s", "principe_actif": "X", "classe": "c", "version": 1}
CFG = {"max_words": 50, "overlap_words": 10, "min_words": 10, "hard_cap_words": 60}


def labels(text, no):
    return [label for _, label in find_subsections(text, no)]


def test_find_subsections_sequential_titles():
    text = (
        "5.1 Lactic Acidosis There have been cases. 5.2 Vitamin B 12 Deficiency In trials. "
        "5.3 Hypoglycemia with use."
    )
    assert labels(text, 5) == ["5.1", "5.2", "5.3"]


def test_find_subsections_accepts_gap_in_numbering():
    # Défaut rencontré : 8.3 n'existe pas, et 8.4 / 8.5 étaient rejetés.
    text = (
        "8.1 Pregnancy Risk summary text. 8.2 Lactation Limited data. "
        "8.4 Pediatric Use Amlodipine besylate tablets (2.5 to 5 mg daily) is effective. "
        "8.5 Geriatric Use Clinical studies."
    )
    assert labels(text, 8) == ["8.1", "8.2", "8.4", "8.5"]


def test_find_subsections_ignores_table_cells():
    # Défaut rencontré : des cellules de tableau (« 6.3 Myalgia 2.7 ») étaient prises pour des titres.
    text = (
        "6.1 Clinical Trials Experience Because trials. Sinusitis 4.6 6.3 Myalgia 2.7 5.4 "
        "Pharyngitis 0.8 5.1 Edema. 6.2 Postmarketing Experience Following."
    )
    assert labels(text, 6) == ["6.1", "6.2"]


def test_find_subsections_without_numbering():
    assert labels("Use with caution in severe renal disease.", 5) == []


def test_split_segments_labels_intro_and_subsections():
    text = "Summary bullets (5.1). 5.1 Lactic Acidosis Text one. 5.2 Vitamin Text two."
    segments = split_segments(text, 5)
    assert [label for label, _ in segments] == ["intro", "5.1", "5.2"]
    assert segments[0][1].startswith("Summary")


def test_split_segments_without_subsections():
    text = "Anuria. Hypersensitivity to this product"
    assert split_segments(text, 4) == [(None, text)]


def test_merge_small_merges_into_previous_chunk():
    chunks = [" ".join(["mot"] * 100), " ".join(["mot"] * 10)]
    out = merge_small(chunks, min_words=40, hard_cap=220)
    assert len(out) == 1
    assert count_words(out[0]) == 110


def test_merge_small_respects_hard_cap():
    # Cas réel : une sous-section complète de 40 mots n'a pas été fusionnée avec un voisin de 357 mots.
    chunks = [" ".join(["mot"] * 200), " ".join(["mot"] * 30)]
    assert len(merge_small(chunks, min_words=40, hard_cap=220)) == 2


def test_explode_cuts_on_sentence_boundaries():
    sentence = " ".join(["mot"] * 119 + ["fin."])
    block = " ".join([sentence] * 3)
    out = explode(block, 200)
    assert len(out) == 3
    assert all(count_words(p) <= 200 for p in out)
    assert sum(count_words(p) for p in out) == 360


def test_chunk_section_respects_limits_and_adds_context():
    bullets = "\n".join("- " + " ".join(["mot"] * 19) + " fin." for _ in range(6))
    doc = {**DOC, "sections": {"contraindications": bullets}}
    chunks = chunk_section(doc, CFG)
    assert [c["chunk_id"] for c in chunks] == [
        "x#contraindications#01", "x#contraindications#02", "x#contraindications#03",
    ]
    assert all(c["mots"] <= CFG["hard_cap_words"] for c in chunks)
    assert chunks[0]["text"].startswith("X - contraindications\n")


def test_chunk_fixed_overlaps_consecutive_windows():
    doc = {**DOC, "sections": {"s": " ".join(f"w{i}" for i in range(100))}}
    chunks = chunk_fixed(doc, {"max_words": 40, "overlap_words": 10})
    assert len(chunks) == 3
    first, second = chunks[0]["text"].split(), chunks[1]["text"].split()
    assert first[-10:] == second[:10]
    assert chunks[0]["section"] is None