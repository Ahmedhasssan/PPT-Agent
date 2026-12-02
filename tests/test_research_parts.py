import pytest

from pptagent.citations import in_text, reference
from pptagent.facts import quote_is_in, split_text
from pptagent.plan import PlanDraft
from pptagent.research import Library, pick_web_sources, remove_duplicates
from pptagent.sources import Source, from_openalex, rebuild_abstract, tier_for

# ---------------------------------------------------------------- trust tiers


@pytest.mark.parametrize("url, tier", [
    ("https://www.who.int/news/item/x", 1),
    ("https://www.nature.com/articles/s41586", 1),
    ("https://www.nrel.gov/pv/cell-efficiency.html", 1),
    ("https://www.gov.uk/government/statistics", 1),
    ("https://www.pbs.gov.pk/content/x", 1),
    ("https://arxiv.org/abs/2501.00001", 2),
    ("https://www.ox.ac.uk/news/x", 2),
    ("https://mit.edu/research", 2),
    ("https://www.reuters.com/business/x", 3),
    ("https://www.somecompany.com/blog/x", 4),
    ("https://govtech.com/article", 4),        # "gov" inside a word is not a government site
])
def test_tiers(url, tier):
    assert tier_for(url) == tier


@pytest.mark.parametrize("url", ["https://en.wikipedia.org/wiki/X", "https://www.youtube.com/watch?v=1"])
def test_never_cited(url):
    assert tier_for(url) is None


def test_blogs_only_when_nothing_better():
    blog = [Source(url=f"https://blog{i}.com", tier=4) for i in range(3)]
    good = [Source(url=f"https://who.int/{i}", tier=1) for i in range(2)]
    assert all(s.tier == 1 for s in pick_web_sources(good + blog, 4))
    assert len(pick_web_sources(good[:1] + blog, 4)) == 2   # topped up to 2 with a blog
    assert len(pick_web_sources(blog, 4)) == 2


def test_remove_duplicates_keeps_first():
    a, b, a2 = Source(url="https://x.org/a", title="first"), Source(url="https://x.org/b"), Source(url="https://x.org/a")
    assert remove_duplicates([a, b, a2]) == [a, b]


# ---------------------------------------------------------------- OpenAlex


def test_rebuild_abstract():
    assert rebuild_abstract({"cells": [1], "Solar": [0], "work": [2]}) == "Solar cells work"


def inverted_index(words):
    index = {}
    for position, word in enumerate(words):
        index.setdefault(word, []).append(position)
    return index


def test_from_openalex():
    words = ("Perovskite solar cells reached a certified efficiency of 27 percent in laboratory tests "
             "while stability under heat remained the main barrier to commercial use in large modules " * 2).split()
    work = {
        "id": "https://openalex.org/W1", "doi": "https://doi.org/10.1/abc", "title": "Stable perovskites",
        "publication_date": "2025-04-02", "type": "article",
        "authorships": [{"author": {"display_name": "Jane Mary Doe"}}, {"author": {"display_name": "Li Wei"}}],
        "primary_location": {"source": {"display_name": "Nature Energy"}, "landing_page_url": "https://x"},
        "biblio": {"volume": "10", "issue": "4", "first_page": "301", "last_page": "309"},
        "abstract_inverted_index": inverted_index(words),
    }
    s = from_openalex(work, "q")
    assert (s.doi, s.container, s.pages, s.tier, s.kind) == ("10.1/abc", "Nature Energy", "301-309", 1, "article")
    assert s.text == " ".join(words)


# ---------------------------------------------------------------- quotes


def test_quote_must_be_in_text():
    text = "In 2025, global solar capacity reached 2.2 terawatts,\naccording to the agency’s report."
    assert quote_is_in("global solar capacity reached 2.2 terawatts, according to the agency's report", text)
    assert not quote_is_in("global solar capacity reached 3 terawatts, according to the agency's report", text)
    assert not quote_is_in("2.2 terawatts", text)  # too short to prove anything


def test_split_text():
    chunks = split_text("a" * 50 + "\n" + "b" * 50 + "\n" + "c" * 250, 100)
    assert all(len(c) <= 100 for c in chunks) and "".join(chunks).replace("\n", "") == "a" * 50 + "b" * 50 + "c" * 250


# ---------------------------------------------------------------- citations

ARTICLE = Source(url="https://doi.org/10.1/abc", title="Stable perovskites", authors=["Jane Mary Doe", "Li Wei"],
                 container="Nature Energy", published="2025-04-02", doi="10.1/abc", volume="10", issue="4",
                 pages="301-309", kind="article", accessed="2026-11-10")
WEB = Source(url="https://www.iea.org/reports/renewables-2025", title="Renewables 2025", organisation="IEA",
             container="IEA", published="2025-10-07", kind="report", accessed="2026-11-10")


def test_ieee():
    assert reference(ARTICLE, "IEEE") == ('J. M. Doe and L. Wei, "Stable perovskites," *Nature Energy*, vol. 10, '
                                          'no. 4, pp. 301–309, 2025, doi: 10.1/abc.')
    assert reference(WEB, "IEEE") == ('IEA, "Renewables 2025," Accessed: Nov. 10, 2026. [Online]. '
                                      'Available: https://www.iea.org/reports/renewables-2025')


def test_apa():
    assert reference(ARTICLE, "APA") == ("Doe, J. M., & Wei, L. (2025). Stable perovskites. *Nature Energy*, "
                                         "*10*(4), 301–309. https://doi.org/10.1/abc")
    assert in_text(ARTICLE, "APA", 1) == "(Doe & Wei, 2025)"


def test_harvard():
    assert reference(ARTICLE, "Harvard") == ("Doe, J.M. and Wei, L. (2025) 'Stable perovskites', *Nature Energy*, "
                                             "10(4), pp. 301–309. Available at: https://doi.org/10.1/abc.")
    assert reference(WEB, "Harvard") == ("IEA (2025) *Renewables 2025*. Available at: "
                                         "https://www.iea.org/reports/renewables-2025 (Accessed: 10 November 2026).")
    assert in_text(WEB, "Harvard", 2) == "(IEA, 2025)"


def test_many_authors_shortened():
    many = ARTICLE.model_copy(update={"authors": [f"Author Number{i}" for i in range(8)]})
    assert reference(many, "IEEE").startswith("A. Number0 et al.,")
    assert in_text(many, "APA", 1) == "(Number0 et al., 2025)"


# ---------------------------------------------------------------- plan and library


def test_plan_rejects_unknown_question_ids():
    with pytest.raises(ValueError, match="unknown questions"):
        PlanDraft(title="T", audience="A", domain="health_social", slide_count=10,
                  sections=[{"title": "S1", "purpose": "p", "question_ids": ["Q9"]},
                            {"title": "S2", "purpose": "p", "question_ids": ["Q1"]}],
                  questions=[{"id": f"Q{i}", "question": "?"} for i in range(1, 5)])


def test_question_ids_must_look_like_q_numbers():
    from pptagent.plan import Question
    Question(id="Q3", question="?")
    with pytest.raises(ValueError):
        Question(id="Slide plan", question="Slides should be mapped ...")


def test_library_numbers_sources_and_facts():
    from pptagent.facts import Fact
    lib = Library()
    lib.add(Source(url="https://a.org"), [Fact(question_id="Q1", claim="c", quote="q")])
    lib.add(Source(url="https://b.org"), [Fact(question_id="Q2", claim="c", quote="q")] * 0)
    assert [s.id for s in lib.sources] == ["S1", "S2"] and lib.facts[0].id == "F1" and lib.facts[0].source_id == "S1"
    lib.remember([Source(url="https://c.org/")])
    assert not lib.is_new(Source(url="https://c.org"))


# ---------------------------------------------------------------- journal pages read as web pages

NATURE_LIKE = """<html><head>
<title>Oral GLP-1 agonist trial - Nature Communications</title>
<meta name="citation_title" content="Oral GLP-1 agonist trial">
<meta name="citation_author" content="Gu, Weijun">
<meta name="citation_author" content="Li, Ming">
<meta name="citation_journal_title" content="Nature Communications">
<meta name="citation_volume" content="17"><meta name="citation_issue" content="1">
<meta name="citation_firstpage" content="7867">
<meta name="citation_online_date" content="2026/06/22">
<meta name="citation_doi" content="10.1038/s41467-026-73018-y">
</head><body><p>text</p></body></html>"""


def test_citation_tags_give_exact_details():
    from pptagent.reading import _from_html
    d = _from_html(NATURE_LIKE, "https://www.nature.com/articles/x")
    assert d["title"] == "Oral GLP-1 agonist trial"
    assert d["authors"] == ["Gu, Weijun", "Li, Ming"]
    assert (d["journal"], d["volume"], d["issue"], d["pages"]) == ("Nature Communications", "17", "1", "7867")
    assert (d["doi"], d["date"]) == ("10.1038/s41467-026-73018-y", "2026-06-22")


@pytest.mark.parametrize("raw, iso", [("2026/06/22", "2026-06-22"), ("2025 Dec 1", "2025-12-01"),
                                      ("2024", "2024"), ("2023-07-15", "2023-07-15"), ("no date", "")])
def test_iso_date(raw, iso):
    from pptagent.reading import iso_date
    assert iso_date(raw) == iso


def test_strip_site_name():
    from pptagent.reading import strip_site_name
    assert strip_site_name("GLP-1 drugs work | Johns Hopkins Bloomberg School", "Johns Hopkins Bloomberg School") == "GLP-1 drugs work"
    assert strip_site_name("A trial - Nature Communications", "Nature") == "A trial"
    assert strip_site_name("Cost - benefit analysis of solar", "IEA") == "Cost - benefit analysis of solar"


def test_family_name_first_is_understood():
    from pptagent.citations import apa_name, ieee_name
    assert ieee_name("Gu, Weijun") == "W. Gu" and apa_name("Gu, Weijun") == "Gu, W."


def test_author_limits_follow_each_style():
    people = [f"Author Number{i}" for i in range(25)]
    four = ARTICLE.model_copy(update={"authors": people[:4]})
    assert reference(four, "Harvard").startswith("Number0, A. et al. (2025)")
    assert reference(four, "IEEE").startswith("A. Number0, A. Number1, A. Number2, and A. Number3,")
    assert reference(four, "APA").startswith("Number0, A., Number1, A., Number2, A., & Number3, A. (2025)")
    many = ARTICLE.model_copy(update={"authors": people})
    assert ", . . . Number24, A. (2025)" in reference(many, "APA")


def test_organisations_are_not_split_into_people():
    from pptagent.reading import split_authors
    assert split_authors("Center for Drug Evaluation and Research", "FDA") == []
    assert split_authors("Jane Doe; John Roe", "Site") == ["Jane Doe", "John Roe"]
    assert split_authors("Johns Hopkins Bloomberg School of Public Health", "") == []


def test_library_knows_dois():
    lib = Library()
    lib.add(Source(url="https://doi.org/10.1/X", doi="10.1/X"), [])
    assert lib.has_doi("10.1/x")



# ---------------------------------------------------------------- technical depth

def test_free_full_text_prefers_a_pdf_and_turns_arxiv_pages_into_pdfs():
    from pptagent.sources import free_full_text
    assert free_full_text({"best_oa_location": {"pdf_url": "https://x.org/a.pdf"}}) == "https://x.org/a.pdf"
    assert free_full_text({"open_access": {"oa_url": "http://arxiv.org/abs/2401.1"}}) == "https://arxiv.org/pdf/2401.1"
    assert free_full_text({}) == ""


def test_a_long_paper_is_read_where_its_methods_and_results_are():
    from pptagent.facts import CHUNK, MAX_CHUNKS_TECHNICAL, technical_chunks
    intro = "Background about the field. " * 400                 # about one chunk
    filler = "General discussion of history and context. " * 250
    method = "Our method uses a transformer architecture; training on a dataset gave these results. " * 120
    text = intro + filler + filler + method + filler + "\nReferences\n" + ("[1] A paper. " * 2000)
    chunks = technical_chunks(text)
    assert len(chunks) <= MAX_CHUNKS_TECHNICAL and chunks[0].startswith("Background")
    assert any("transformer architecture" in chunk for chunk in chunks[1:])
    assert not any("[1] A paper." in chunk for chunk in chunks)         # the reference list is skipped


def test_the_depth_the_user_chooses_wins():
    from types import SimpleNamespace
    from pptagent.plan import make_plan

    class Planner:
        def structured(self, role, prompt, cls, **kw):
            self.prompt = prompt
            return cls(title="T", audience="a", domain="science_engineering", slide_count=10, depth="general",
                       sections=[{"title": "S", "purpose": "p", "question_ids": ["Q1"]}] * 2,
                       questions=[{"id": f"Q{i}", "question": "?"} for i in range(1, 5)])
    planner = Planner()
    assert make_plan(planner, "VLA models", depth="technical").depth == "technical"
    assert '"technical" (chosen by the user)' in planner.prompt
    assert make_plan(planner, "VLA models").depth == "general"


def test_sources_that_never_mention_the_key_terms_are_off_topic():
    from pptagent.research import is_on_topic
    weather = Source(url="https://x.org", title="Physics-based models outperform AI weather forecasts",
                     text="AI models underpredict record-breaking extremes.")
    dreamer = Source(url="https://y.org", title="Dreamer", text="We learn World-Models in latent space.")
    assert not is_on_topic(weather, ["world model"])
    assert is_on_topic(dreamer, ["world models"])          # plural, hyphen and case do not matter
    assert is_on_topic(weather, [])                         # older plans have no key terms: keep everything


def test_landmark_papers_are_the_most_cited_with_the_term_in_their_title():
    from types import SimpleNamespace
    from pptagent.research import find_landmarks

    class FakeOpenAlex:
        def __init__(self):
            self.asked = []

        def get(self, url, *, params, **kw):
            self.asked.append(params["filter"])
            works = {'title.search:"world model",has_abstract:true': [("Dream to Control", 2774)],
                     'title.search:"world models",has_abstract:true': [("World Models", 2559), ("Dream to Control", 2774)]}
            results = [{"id": t, "title": t, "cited_by_count": n, "abstract_inverted_index": {"word": list(range(300))}}
                       for t, n in works[params["filter"]]]
            return SimpleNamespace(json=lambda: {"results": results}, raise_for_status=lambda: None)

        def register(self, urls):
            list(urls)
    openalex = FakeOpenAlex()
    papers = find_landmarks(openalex, ["world models"], how_many=4)
    assert [p.title for p in papers] == ["Dream to Control", "World Models"]      # most cited first, no twins
    assert openalex.asked == ['title.search:"world model",has_abstract:true', 'title.search:"world models",has_abstract:true']


def test_et_al_is_not_an_author_name():
    source = Source(url="https://x.org", authors=["Spathopoulou et al.", "Jane Doe and others", "et al."])
    assert source.authors == ["Spathopoulou", "Jane Doe"]
    assert in_text(source, "APA", 0).startswith("(Spathopoulou")


def test_arxiv_pages_get_their_doi():
    from pptagent.reading import arxiv_doi
    assert arxiv_doi("https://arxiv.org/html/2509.18428v1") == "10.48550/arXiv.2509.18428"
    assert arxiv_doi("https://arxiv.org/abs/2301.04104") == "10.48550/arXiv.2301.04104"
    assert arxiv_doi("https://www.nature.com/articles/x") == ""


def test_sources_without_people_name_their_publisher():
    from pptagent.citations import publisher
    assert publisher(Source(url="https://www.fda.gov/media/185127/download")) == "U.S. Food and Drug Administration"
    assert publisher(Source(url="https://medlineplus.gov/genetics/x", organisation="Medlineplus")) == "MedlinePlus"
    assert publisher(Source(url="https://example.org/page")) == "example.org"
    assert in_text(Source(url="https://www.fda.gov/x", published="2025"), "APA", 0) == \
        "(U.S. Food and Drug Administration, 2025)"


def test_a_page_title_is_not_a_publisher():
    from pptagent.citations import publisher
    page = Source(url="https://www.worldbank.org/en/news/press-release/x",
                  title="Global Carbon Pricing Revenues Top a Record $100 Billion",
                  organisation="Global Carbon Pricing Revenues Top a Record $100 Billion")
    assert publisher(page) == "World Bank"
    assert publisher(Source(url="https://www.ecb.europa.eu/x")) == "European Central Bank"


def test_junk_author_names_are_dropped():
    source = Source(url="https://x.org", authors=["A. L. L. updated", "Step", "Ludwig van Beethoven", "Doe, Jane"])
    assert source.authors == ["Ludwig van Beethoven", "Doe, Jane"]
