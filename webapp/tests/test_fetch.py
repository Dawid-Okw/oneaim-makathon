from api.fetch_trials import header, split_eligibility


def test_headers():
    for line in ("Inclusion Criteria:", "* Key Inclusion Criteria", "7.2.1 Inclusion Criteria (PD)", "Inclusion criteria for part A:"):
        assert header(line) == ("inclusion", ""), line
    for line in ("Exclusion Criteria", "5.2. Exclusion Criteria", "Key Exclusions:", "**Exclusion Criteria:**", "Exclusion Criteria -",
                 "Exclusion criteria applicable to all substudies", "The main exclusion criteria include but are not limited to the following",
                 "Core Treatment phase - Exclusion Criteria", "Participants are excluded from the study if any of the following criteria apply:"):
        assert header(line) == ("exclusion", ""), line
    assert header("Exclusion criteria: none known") == ("exclusion", "none known")
    assert header("Exclusion Criteria Failure to give consent") == ("exclusion", "Failure to give consent")


def test_criteria_that_only_mention_the_words():
    for line in ("* Lack of compliance with any inclusion criterion", "Other protocol-defined Inclusion/Exclusion criteria apply.",
                 "* Patient with exclusion criteria required by local law", "There are no specific exclusion criteria for this study.",
                 "The main inclusion and exclusion criteria include but are not limited to the following:",
                 "No exclusion criteria", "* Inclusion criteria of the main study are met"):
        assert header(line) is None, line


def test_split():
    text = ("Inclusion Criteria:\n\n* Age \\>= 18 years\n* One of:\n\n  * MS\n  * NMOSD\n\nExclusion Criteria:\n\n1. Pregnancy\n2. Metal implants")
    assert split_eligibility(text) == {
        "inclusion": ["Age >= 18 years", "One of:\n- MS\n- NMOSD"], "exclusion": ["Pregnancy", "Metal implants"]}
    two = split_eligibility("Inclusion Criteria (A):\n* a1 text\n\nExclusion Criteria (A):\n* a2 text\n\nInclusion Criteria (B):\n* b1 text")
    assert two == {"inclusion": ["a1 text", "b1 text"], "exclusion": ["a2 text"]}
