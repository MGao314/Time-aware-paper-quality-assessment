"""Validation errors raised by the paper assessment pipeline."""

from datetime import date


class LeakageError(ValueError):
    """A field violates the availability or feature contract."""

    def __init__(self, field: str, available_on: date | None, reason: str) -> None:
        self.field = field
        self.available_on = available_on
        availability = available_on.isoformat() if available_on is not None else "unknown"
        super().__init__(f"{field} (available on {availability}): {reason}")
