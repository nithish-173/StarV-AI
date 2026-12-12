from web_research.answer_composer import compose_answer
from web_research.evidence import EvidenceRecord


def make_record(title, url, text, status=200):
    return EvidenceRecord(
        query="What is a CPU?",
        search_title=title,
        source_url=url,
        search_snippet="",
        page_title=title,
        final_url=url,
        page_text=text,
        status_code=status,
        content_type="text/html",
    )


def test_composer_selects_relevant_sentence_and_cites_source():
    record = make_record(
        "CPU guide",
        "https://example.org/cpu",
        "A central processing unit (CPU) executes instructions from computer programs. "
        "A garden hose carries water through a pipe.",
    )

    answer = compose_answer("What is a CPU?", [record])

    assert "executes instructions" in answer
    assert "https://example.org/cpu" in answer
    assert "[1]" in answer


def test_composer_ignores_unfetched_pages():
    record = make_record(
        "Unavailable CPU guide",
        "https://example.org/cpu",
        "A CPU executes instructions from programs.",
        status=503,
    )

    answer = compose_answer("What is a CPU?", [record])

    assert "couldn't find enough relevant fetched evidence" in answer
    assert "https://example.org/cpu" not in answer


def test_composer_reports_insufficient_relevant_evidence():
    record = make_record(
        "Weather guide",
        "https://example.org/weather",
        "Rain clouds form when water vapor condenses in the atmosphere.",
    )

    answer = compose_answer("What is a CPU?", [record])

    assert "couldn't find enough relevant fetched evidence" in answer


def test_composer_rejects_blank_question():
    assert compose_answer("  ", []) == "Please enter a question."


def test_composer_does_not_treat_page_heading_as_answer():
    record = make_record(
        "CPU guide",
        "https://example.org/cpu",
        "What is a CPU, and what does it do? "
        "A central processing unit executes instructions from computer programs "
        "and coordinates operations needed to run those programs.",
    )
    answer = compose_answer("What is a CPU and what does it do?", [record])
    assert "What is a CPU, and what does it do? [" not in answer
    assert "executes instructions" in answer


def test_multiple_sentences_from_one_source_share_one_citation():
    record = make_record(
        "CPU guide",
        "https://example.org/cpu",
        "A central processing unit executes instructions from computer programs. "
        "The CPU also performs arithmetic and logical operations during processing.",
    )
    answer = compose_answer("What does a CPU do?", [record])
    assert "[1]" in answer
    assert answer.count("https://example.org/cpu") == 1


def test_duplicate_source_urls_are_not_counted_twice():
    first = make_record(
        "CPU guide", "https://example.org/cpu",
        "A central processing unit executes instructions from computer programs."
    )
    second = make_record(
        "CPU guide mirror", "https://example.org/cpu/",
        "The CPU performs arithmetic and logical operations during processing."
    )
    answer = compose_answer("What does a CPU do?", [first, second])
    assert answer.count("https://example.org/cpu") == 1


def test_composer_filters_navigation_fragments():
    record = make_record(
        "CPU guide",
        "https://example.org/cpu",
        "Decode [ edit ] Close By Ian Paul. "
        "The central processing unit executes instructions from computer programs.",
    )
    answer = compose_answer("What does a CPU do?", [record])
    assert "Decode" not in answer
    assert "Close By Ian Paul" not in answer
    assert "executes instructions" in answer


def test_sentence_splitter_normalizes_literal_newline_escapes():
    from web_research.answer_composer import _sentences

    text = (
        "A central processing unit executes instructions from computer programs."
        " \\n \\n "
        "The processor also performs arithmetic and logical operations."
    )
    sentences = _sentences(text)
    assert len(sentences) == 2
    assert "executes instructions" in sentences[0]
    assert "arithmetic and logical operations" in sentences[1]


def test_sentence_splitter_removes_image_placeholders_and_citation_numbers():
    from web_research.answer_composer import _sentences

    text = (
        "[IMAGE: a decorative CPU diagram.] "
        "A central processing unit executes instructions from computer programs. "
        "[ 1 ]"
    )
    sentences = _sentences(text)
    assert len(sentences) == 1
    assert "[IMAGE:" not in sentences[0]
    assert "[ 1 ]" not in sentences[0]


def test_sentence_splitter_keeps_paragraphs_separate():
    from web_research.answer_composer import _sentences

    text = (
        "Central processing unit - Wikipedia\n"
        "Jump to content\n"
        "A central processing unit executes instructions from computer programs.\n"
        "The processor performs arithmetic and logical operations during execution."
    )
    sentences = _sentences(text)
    assert len(sentences) == 2
    assert all("Wikipedia" not in sentence for sentence in sentences)
    assert all("Jump to content" not in sentence for sentence in sentences)


def test_composer_prefers_direct_cpu_definition():
    record = make_record(
        "CPU guide",
        "https://example.org/cpu",
        "The CPU (central processing unit) is the primary processor in a computer "
        "and executes instructions from programs. "
        "A CPU can use different instruction sets depending on its architecture.",
    )
    answer = compose_answer("What is a CPU and what does it do?", [record])
    assert answer.index("primary processor") < answer.index("different instruction sets")


def test_direct_definition_ranks_before_advanced_cpu_details():
    record = make_record(
        "CPU guide",
        "https://example.org/cpu",
        "Before discussing instruction sets, a CPU carries out instructions "
        "based on machine code and the architecture of the processor. "
        "A central processing unit (CPU) is the primary processor in a computer "
        "and executes instructions from programs.",
    )
    answer = compose_answer("What is a CPU and what does it do?", [record])
    assert answer.index("primary processor in a computer") < answer.index(
        "instruction sets"
    )


def test_definition_bonus_does_not_remove_other_relevant_evidence():
    record = make_record(
        "CPU guide",
        "https://example.org/cpu",
        "A central processing unit (CPU) is the primary processor in a computer "
        "and executes instructions from programs. "
        "The arithmetic logic unit performs arithmetic and logical operations "
        "during instruction execution.",
    )
    answer = compose_answer("What is a CPU and what does it do?", [record])
    assert "primary processor" in answer
    assert "arithmetic and logical operations" in answer


def test_direct_cpu_definition_ranks_before_cpu_cache_definition():
    record = make_record(
        "CPU guide",
        "https://example.org/cpu",
        "A CPU cache is a memory used by the central processing unit to reduce "
        "the time needed to access data from main memory. "
        "A central processing unit (CPU) is the primary processor in a computer "
        "and executes instructions from programs.",
    )
    answer = compose_answer("What is a CPU and what does it do?", [record])
    assert answer.index("primary processor in a computer") < answer.index(
        "CPU cache is a memory"
    )
