"""Promote the challenger, or roll the promotion back, by moving one registry alias.

The variant services follow the aliases ``champion`` and ``challenger`` of the registered model and
poll them every ``reload_interval_s`` seconds, so a promotion is a pointer move in MLflow: no image is
rebuilt and no container restarts.

The command is deliberately not free to promote anything.  It reads the decision written by the
offline analysis (``reports/results/decision.json``) and moves the alias only when that decision is
``ship_b`` and was taken for the experiment the stack is configured for.  The version that was
champion before is stored as a tag on the registered model, which is what ``--rollback`` restores.

    docker compose --profile tools run --rm tools python -m readmit_ab.promote            # promote
    docker compose --profile tools run --rm tools python -m readmit_ab.promote --rollback
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from readmit_ab.config import Settings, get_settings

CHAMPION = "champion"
CHALLENGER = "challenger"
PREVIOUS_TAG = "previous_champion_version"
PROMOTED_BY_TAG = "promoted_by_experiment"


class PromotionRefused(RuntimeError):
    """The recorded decision does not allow moving the champion alias."""


def check_decision(decision: dict[str, Any], experiment_id: str) -> None:
    """Raise :class:`PromotionRefused` unless ``decision`` is a ship decision for ``experiment_id``."""
    verdict = decision.get("decision")
    if verdict != "ship_b":
        raise PromotionRefused(f"the recorded decision is {verdict!r}, not 'ship_b'")
    recorded = decision.get("experiment_id")
    if recorded is not None and recorded != experiment_id:
        raise PromotionRefused(
            f"the decision was taken for experiment {recorded!r}, the stack runs {experiment_id!r}"
        )


def promote(client: Any, model_name: str, experiment_id: str) -> tuple[str, str]:
    """Point ``champion`` at the challenger's version; return ``(old_version, new_version)``."""
    old = str(client.get_model_version_by_alias(model_name, CHAMPION).version)
    new = str(client.get_model_version_by_alias(model_name, CHALLENGER).version)
    if old == new:
        return old, new
    client.set_registered_model_tag(model_name, PREVIOUS_TAG, old)
    client.set_registered_model_tag(model_name, PROMOTED_BY_TAG, experiment_id)
    client.set_registered_model_alias(model_name, CHAMPION, new)
    return old, new


def rollback(client: Any, model_name: str) -> tuple[str, str]:
    """Point ``champion`` back at the version it had before the last promotion."""
    current = str(client.get_model_version_by_alias(model_name, CHAMPION).version)
    previous = (client.get_registered_model(model_name).tags or {}).get(PREVIOUS_TAG)
    if not previous:
        raise PromotionRefused("no previous champion is recorded: nothing to roll back to")
    client.set_registered_model_alias(model_name, CHAMPION, str(previous))
    return current, str(previous)


def main(argv: list[str] | None = None, settings: Settings | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rollback", action="store_true", help="restore the previous champion")
    parser.add_argument("--decision", default=None, help="path of decision.json (default: reports dir)")
    args = parser.parse_args(argv)
    settings = settings or get_settings()

    from mlflow import MlflowClient

    client = MlflowClient()
    try:
        if args.rollback:
            old, new = rollback(client, settings.model_name)
            print(f"rolled back: champion moved from version {old} to version {new}")
            return 0
        path = Path(args.decision or Path(settings.reports_dir) / "results" / "decision.json")
        check_decision(json.loads(path.read_text(encoding="utf-8")), settings.experiment_id)
        old, new = promote(client, settings.model_name, settings.experiment_id)
    except (PromotionRefused, FileNotFoundError) as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 1
    if old == new:
        print(f"nothing to do: champion already is version {new}")
    else:
        print(f"promoted: champion moved from version {old} to version {new} ({settings.experiment_id})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
