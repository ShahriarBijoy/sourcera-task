from part2_handcheck import briefing_of, pick


def wording(request, bullet, label):
    return {"request": request, "bullet": bullet, "text": f"{request}-{bullet}-{label}", "check": {"label": label}}


def test_sample_has_ten_different_bullets_with_the_rejected_ones():
    wordings = [wording("1-vw", i, "supported") for i in range(12)]
    wordings += [wording("1-vw", 0, "unsupported"), wording("1-vw", 1, "unsupported")]  # later rewritten
    sample, sizes = pick(wordings)
    assert len(sample) == 10
    assert len({(w["request"], w["bullet"]) for w in sample}) == 10
    assert sum(w["check"]["label"] == "unsupported" for w in sample) == 2
    assert sizes == {"unsupported": 2, "supported": 12}


def test_only_the_four_requests_of_the_task_are_used():
    sample, _ = pick([wording("5-panama", i, "supported") for i in range(5)])
    assert sample == []


def test_briefing_shows_one_wording_per_bullet_and_the_sampled_one_wins():
    rejected, rewritten = wording("1-vw", 0, "unsupported"), wording("1-vw", 0, "supported")
    other = wording("1-vw", 1, "supported")
    assert briefing_of("1-vw", [rejected, other, rewritten], [rejected]) == [rejected, other]
    assert briefing_of("4-chatgpt", [rejected, other], []) == []
