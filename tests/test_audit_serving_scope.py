from scripts.audit_datasets import candidate_scope


def test_candidate_shares_follow_the_counts() -> None:
    assert "75.0% GB1" in candidate_scope(4, 3, 1)["policy"]
    assert "25.0% GB1" in candidate_scope(4, 1, 3)["policy"]


def test_empty_candidate_pool_has_no_share() -> None:
    assert "%" not in candidate_scope(0, 0, 0)["policy"]


def test_candidates_are_counted_before_the_minutes_filter() -> None:
    policy = candidate_scope(1, 1, 0)["policy"]
    assert "pre-ingestion candidates" in policy
    assert "fewer than 450 tracked minutes" in policy
    assert "club confirmed by match data" in policy
    assert "player_current_features" not in policy
