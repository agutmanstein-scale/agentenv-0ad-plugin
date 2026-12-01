"""The panel's wording: each order as a commentator says it, the train merge, and the live `call_text` round trip."""

import pytest

from agentenv_zeroad.orders import AdvancePhase, Army, Build, Hold, Research, SetEconomy, Train, call_text
from agentenv_zeroad.showcase.plain import join_trains, parse_call, plain_call, plain_order, target_name

NAMES = {1: "Qwen", 2: "Opus 5.5"}


def plain(kind, args, phase=None):
    return plain_order(kind, args, names=NAMES, phase=phase)


def test_set_economy_leaves_out_zero_shares_and_adds_the_villager_target():
    assert plain("set_economy", {"food": 60, "wood": 40, "stone": 0, "metal": 0}) == "Workers: 60% food · 40% wood"
    args = {"food": 50, "wood": 30, "stone": 10, "metal": 10, "villagers": 55}
    assert plain("set_economy", args) == "Workers: 50% food · 30% wood · 10% stone · 10% metal · 55 villagers"


@pytest.mark.parametrize(
    ("role", "count", "text"),
    [
        ("villager", 1, "Train 1 villager"),
        ("villager", 5, "Train 5 villagers"),
        ("infantry_melee", 3, "Train 3 melee infantry"),
        ("infantry_ranged", 4, "Train 4 ranged infantry"),
        ("cavalry", 1, "Train 1 cavalry"),
        ("cavalry", 6, "Train 6 cavalry"),
        ("siege", 1, "Train 1 siege engine"),
        ("siege", 2, "Train 2 siege engines"),
        ("champion", 1, "Train 1 champion"),
        ("champion", 2, "Train 2 champions"),
    ],
)
def test_train_names_the_role_in_singular_or_plural(role, count, text):
    assert plain("train", {"role": role, "count": count}) == text


def test_train_leaves_the_building_out():
    assert plain("train", {"role": "infantry_melee", "count": 10, "at": "civil_centre"}) == "Train 10 melee infantry"


@pytest.mark.parametrize(
    ("args", "text"),
    [
        ({"structure": "house"}, "Build a house at the base"),
        ({"structure": "barracks", "where": "front"}, "Build a barracks at the front"),
        ({"structure": "storehouse", "where": "near_wood"}, "Build a storehouse by the wood"),
        ({"structure": "army_camp", "where": "toward_2"}, "Build an army camp toward Opus 5.5"),
        ({"structure": "tower", "where": "toward_player_2"}, "Build a tower toward Opus 5.5"),
        ({"structure": "tower", "where": "toward_7"}, "Build a tower toward player 7"),
    ],
)
def test_build_has_an_article_and_a_place(args, text):
    assert plain("build", args) == text


def test_research_drops_the_leading_word_of_a_multi_word_tech():
    assert plain("research", {"tech": "gather_lumbering_ironaxes"}) == "Research lumbering ironaxes"
    assert plain("research", {"tech": "hoplite_tradition"}) == "Research tradition"
    assert plain("research", {"tech": "wheel"}) == "Research wheel"


@pytest.mark.parametrize(
    ("phase", "text"),
    [
        ("village", "Advance to the town phase"),
        ("town", "Advance to the city phase"),
        ("city", "Advance to the next phase"),
        (None, "Advance to the next phase"),
    ],
)
def test_advance_phase_names_the_phase_it_goes_to(phase, text):
    assert plain("advance_phase", {}, phase) == text


@pytest.mark.parametrize(
    ("args", "text"),
    [
        ({"action": "attack", "target": "player_2"}, "Army: attack Opus 5.5"),
        ({"action": "attack", "target": "2"}, "Army: attack Opus 5.5"),
        ({"action": "attack", "target": "player_1"}, "Army: attack Qwen"),
        ({"action": "raid", "target": "player_2"}, "Army: raid Opus 5.5"),
        ({"action": "defend", "target": "home"}, "Army: defend the base"),
        ({"action": "retreat"}, "Army: pull back home"),
        ({"action": "scout", "target": "center"}, "Army: scout the map centre"),
        ({"action": "scout", "target": "front"}, "Army: scout the front"),
        ({"action": "scout", "target": "player_2"}, "Army: scout Opus 5.5"),
        ({"action": "gather"}, "Army: back to work"),
        ({"action": "attack", "target": "player_2", "min_size": 12}, "Army: attack Opus 5.5 in waves of 12"),
        ({"action": "attack", "target": "player_9"}, "Army: attack player 9"),
    ],
)
def test_army_orders(args, text):
    assert plain("army", args) == text


def test_hold_keeps_the_standing_orders():
    assert plain("hold", {}) == "Keep the standing orders"


@pytest.mark.parametrize(
    ("kind", "args"),
    [
        ("say", {"text": "hello"}),
        ("fly", {}),
        ("train", {"role": "dragon", "count": 2}),
        ("train", {"role": "cavalry", "count": 0}),
        ("train", {"n": 0}),
        ("army", {"action": "dance"}),
        ("build", {"structure": "house", "where": "moon"}),
        ("set_economy", {"food": 0, "wood": 0, "stone": 0, "metal": 0}),
        ("research", {"tech": ""}),
    ],
)
def test_what_does_not_fit_is_the_raw_text_the_caller_passed_never_an_error(kind, args):
    assert plain_order(kind, args, names=NAMES, raw="the raw text") == "the raw text"
    assert plain_order(kind, args, names=NAMES).startswith(f"{kind}(")


def test_trains_of_one_decision_read_as_one_line():
    assert join_trains(["Train 4 ranged infantry"]) == "Train 4 ranged infantry"
    assert (
        join_trains(["Train 10 melee infantry", "Train 10 ranged infantry"]) == "Train 10 melee and 10 ranged infantry"
    )
    assert join_trains(["Train 4 ranged infantry", "Train 2 cavalry"]) == "Train 4 ranged infantry and 2 cavalry"
    assert join_trains(["Train 4 ranged infantry", "Train 4 melee infantry", "Train 2 siege engines"]) == (
        "Train 4 ranged infantry, 4 melee infantry and 2 siege engines"
    )
    assert join_trains(["Train 1 melee infantry", "Train 2 ranged infantry", "Train 3 cavalry"]) == (
        "Train 1 melee infantry, 2 ranged infantry and 3 cavalry"
    )


def test_target_names():
    assert target_name("center", NAMES) == "the map centre"
    assert target_name("front", NAMES) == "the front"
    assert target_name("home", NAMES) == "home"
    assert target_name("player_2", NAMES) == "Opus 5.5"
    assert target_name("5", NAMES, unknown_player="the map") == "the map"


@pytest.mark.parametrize(
    ("order", "text"),
    [
        (SetEconomy(food=60, wood=40, stone=0, metal=0, villagers=50), "Workers: 60% food · 40% wood · 50 villagers"),
        (Train(role="infantry_ranged", count=4, at="barracks"), "Train 4 ranged infantry"),
        (Build(structure="house", where="toward_player_2"), "Build a house toward Opus 5.5"),
        (Research(tech="gather_lumbering_ironaxes"), "Research lumbering ironaxes"),
        (AdvancePhase(), "Advance to the next phase"),
        (Army(action="attack", target="player_2", min_size=12), "Army: attack Opus 5.5 in waves of 12"),
        (Army(action="defend"), "Army: defend the base"),
        (Hold(), "Keep the standing orders"),
    ],
)
def test_every_order_survives_call_text_and_reads_in_english(order, text):
    what = call_text(order)
    assert parse_call(what) == (order.kind, order.model_dump(exclude={"kind"}, exclude_none=True))
    assert plain_call(what, names=NAMES) == text


@pytest.mark.parametrize("junk", ["army(", "foo(1)", "x.y(a=1)", "", "train(role=__import__('os'))", "1 + 1"])
def test_a_what_that_is_not_a_call_of_the_vocabulary_stays_as_it_is(junk):
    assert plain_call(junk, names=NAMES) == junk
