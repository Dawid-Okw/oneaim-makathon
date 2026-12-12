"""TrialGPT-Ranking, rule part: combines everything into one score per trial.

No model is called here, so you can change this file and re-score saved
predictions in seconds: just run the same experiment again.
"""


def matching_score(matching: dict) -> float:
    """Share of inclusion criteria met, minus 1 if any inclusion criterion fails,
    minus 1 if any exclusion criterion applies."""
    inc = [answer[2] for answer in matching["inclusion"].values()]
    exc = [answer[2] for answer in matching["exclusion"].values()]
    applicable = [label for label in inc if label != "not applicable"]

    score = inc.count("included") / len(applicable) if applicable else 0.0
    if "not included" in inc:
        score -= 1
    if "excluded" in exc:
        score -= 1
    return score


def aggregation_score(aggregation: dict) -> float:
    """(R + E) / 100, with both held to the ranges the prompt asks for."""
    r = min(max(float(aggregation["relevance_score_R"]), 0), 100)
    e = min(max(float(aggregation["eligibility_score_E"]), -r), r)
    return (r + e) / 100


def trial_score(prediction: dict) -> float:
    """Higher means more likely to be eligible. Ranges from -2 to 3."""
    return matching_score(prediction["matching"]) + aggregation_score(
        prediction["aggregation"]
    )
