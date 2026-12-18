class BIBDError(Exception):
    """Base exception for the bibd package."""


class BIBDParameterError(BIBDError, ValueError):
    """Raised when treatments or BIBD parameters are invalid."""


class BIBDConstructionError(BIBDError, RuntimeError):
    """Raised when no valid construction can be produced."""
