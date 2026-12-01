from pptagent import evaluate


def test_percent():
    assert evaluate.percent(3, 4) == 75
    assert evaluate.percent(1, 0) == 0


def test_topics_file_is_valid():
    topics = evaluate.load_topics()
    assert len(topics) >= 3 and all(t["topic"] and t["field"] for t in topics)


def test_results_table(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluate, "PROJECT", tmp_path)
    good = {"topic": "Solar", "field": "engineering", "minutes": 9.5, "slides": 10, "sources_cited": 6,
            "sources_with_doi": 4, "broken_citations": 0, "content_slides_cited": 100, "claims_checked": 40,
            "claims_supported": 90, "removed": 2, "corrected": 1, "visual_review_ran": True, "layout_problems": 1,
            "facts_used": 40, "facts_found": 90, "points_per_bullet_slide": 4.0, "visual_slides": 60,
            "pictures": 3, "note_words": 95}
    failed = {"topic": "Water", "field": "environment", "minutes": 3.0, "failed": True}
    text = evaluate.write_results([good, failed]).read_text()
    assert "| Solar | engineering | 10 | 6 (4) | 0 | 100% | 90% of 40 | 2 / 1 | 1 | 9.5 |" in text
    assert "| Water | environment | failed |" in text
    assert "Finished 1 of 2" in text
    assert "| Solar | 40 / 90 | 0 | 4.0 | 60% | 3 | 95 |" in text
    assert evaluate.summary_line(failed) == "FAILED after 3.0 min"
