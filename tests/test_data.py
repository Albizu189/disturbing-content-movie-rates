import pandas as pd

from mlddd_ratings.data import (
    build_sensitivity_table, classify_votes, filter_mlddd, make_movie_level, parse_release_year,
)
from mlddd_ratings.descriptive import select_test_frame


def test_strict_upstream_vote_rule():
    assert classify_votes({"yesSum": 4, "noSum": 0}) == "clear_yes"
    assert classify_votes({"yesSum": 0, "noSum": 4}) == "clear_no"
    assert classify_votes({"yesSum": 3, "noSum": 1}) == "unclear"
    assert classify_votes({"yesSum": 0, "noSum": 0}) == "no_votes"
    assert classify_votes(None) == "missing"


def test_sensitivity_retains_union_and_warning_states():
    ddd = {
        "Is someone sexually assaulted": {
            1: {"yesSum": 9, "noSum": 1}, 2: {"yesSum": 1, "noSum": 9},
        },
        "Is someone raped onscreen": {
            1: {"yesSum": 0, "noSum": 0}, 3: {"yesSum": 8, "noSum": 2},
        },
    }
    table = build_sensitivity_table(ddd, {
        "sexual_assault": "Is someone sexually assaulted",
        "rape_onscreen": "Is someone raped onscreen",
    })
    assert table["work_id"].tolist() == [1, 2, 3]
    assert table["sexual_assault_status"].tolist() == ["clear_yes", "clear_no", "missing"]
    assert table["rape_onscreen_status"].tolist() == ["no_votes", "missing", "clear_yes"]


def _complete_ratings(work_ids=(1, 2, 3, 4), user_ids=(1, 2, 3, 4)):
    return pd.DataFrame([
        {"userId": user, "movieId": work, "rating": 0.5 + ((user + work) % 9) * 0.5}
        for user in user_ids for work in work_ids
    ])


def test_filter_reproduces_three_pass_frame():
    ratings = _complete_ratings()
    sensitivity = pd.DataFrame({"work_id": [1, 2, 3, 4, 99]})
    filtered, interactions, flow = filter_mlddd(sensitivity, ratings)
    assert filtered["work_id"].tolist() == [1, 2, 3, 4]
    assert len(interactions) == 16
    assert flow["stage"].tolist() == ["initial", "filter_pass_1", "filter_pass_2", "filter_pass_3"]


def test_movie_level_experienced_proxy_and_test_selection():
    interactions = _complete_ratings(work_ids=(1, 2), user_ids=tuple(range(1, 11))).rename(
        columns={"userId": "user_id", "movieId": "work_id"}
    )
    sensitivity = pd.DataFrame({
        "work_id": [1, 2], "sexual_assault_status": ["clear_yes", "clear_no"],
    })
    metadata = pd.DataFrame({
        "movieId": [1, 2], "title": ["Film A (2000)", "Film B (2010)"],
        "genres": ["Drama|Thriller", "Drama"],
    })
    movies, users, info = make_movie_level(sensitivity, interactions, metadata, 0.90)
    assert info["n_experienced_users"] >= 1
    assert users["experienced"].sum() == info["n_experienced_users"]
    assert movies["n_ratings_all"].tolist() == [10, 10]
    assert "genre_drama" in movies and "genre_thriller" in movies
    frame = select_test_frame(movies, "sexual_assault", "all", 3)
    assert frame["exposure"].tolist() == [1, 0]
    assert frame["rating"].between(0.5, 5).all()


def test_release_year_parser():
    titles = pd.Series(["Film (1999)", "Film (Director's Cut) (2001)", "No year"])
    assert parse_release_year(titles).tolist()[:2] == [1999, 2001]
    assert pd.isna(parse_release_year(titles).iloc[2])
