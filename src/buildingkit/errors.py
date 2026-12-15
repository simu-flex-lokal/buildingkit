"""The errors buildingkit raises: one base type, and the input error that lists every problem at once (CP7)."""

from collections.abc import Sequence


class BuildingkitError(Exception):
    """Base of every error buildingkit raises."""


class InputError(BuildingkitError):
    """Inputs that break buildingkit's contract; `problems` lists every problem found."""

    def __init__(self, problems: Sequence[str]) -> None:
        self.problems = tuple(problems)
        super().__init__("; ".join(self.problems))


def raise_on_problems(problems: Sequence[str]) -> None:
    """Raises InputError with `problems` when there are any."""
    if problems:
        raise InputError(problems)
