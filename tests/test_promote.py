"""The promotion command moves the champion alias only on a recorded ship decision."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from readmit_ab import promote as promote_mod
from readmit_ab.promote import PromotionRefused, check_decision, promote, rollback


class FakeRegistry:
    def __init__(self, champion: str = "1", challenger: str = "2") -> None:
        self.aliases = {"champion": champion, "challenger": challenger}
        self.tags: dict[str, str] = {}

    def get_model_version_by_alias(self, name: str, alias: str) -> SimpleNamespace:
        return SimpleNamespace(version=self.aliases[alias])

    def set_registered_model_alias(self, name: str, alias: str, version: str) -> None:
        self.aliases[alias] = str(version)

    def set_registered_model_tag(self, name: str, key: str, value: str) -> None:
        self.tags[key] = str(value)

    def get_registered_model(self, name: str) -> SimpleNamespace:
        return SimpleNamespace(tags=dict(self.tags))


@pytest.mark.parametrize("verdict", ["keep_a", "keep_a_guardrail", "running", "invalid_srm", None])
def test_anything_but_a_ship_decision_is_refused(verdict: str | None) -> None:
    with pytest.raises(PromotionRefused):
        check_decision({"decision": verdict}, "exp")


def test_a_decision_of_another_experiment_is_refused() -> None:
    with pytest.raises(PromotionRefused):
        check_decision({"decision": "ship_b", "experiment_id": "old"}, "new")
    check_decision({"decision": "ship_b", "experiment_id": "new"}, "new")
    check_decision({"decision": "ship_b"}, "new")


def test_promote_moves_the_alias_and_records_where_it_was() -> None:
    registry = FakeRegistry()
    assert promote(registry, "readmission", "exp-b") == ("1", "2")
    assert registry.aliases["champion"] == "2"
    assert registry.tags == {"previous_champion_version": "1", "promoted_by_experiment": "exp-b"}


def test_promoting_twice_does_not_lose_the_rollback_target() -> None:
    registry = FakeRegistry()
    promote(registry, "readmission", "exp-b")
    assert promote(registry, "readmission", "exp-b") == ("2", "2")
    assert registry.tags["previous_champion_version"] == "1"


def test_rollback_restores_the_previous_champion() -> None:
    registry = FakeRegistry()
    promote(registry, "readmission", "exp-b")
    assert rollback(registry, "readmission") == ("2", "1")
    assert registry.aliases["champion"] == "1"


def test_rollback_without_a_recorded_promotion_is_refused() -> None:
    with pytest.raises(PromotionRefused):
        rollback(FakeRegistry(), "readmission")


def test_module_exposes_the_alias_names_the_services_follow() -> None:
    assert (promote_mod.CHAMPION, promote_mod.CHALLENGER) == ("champion", "challenger")
