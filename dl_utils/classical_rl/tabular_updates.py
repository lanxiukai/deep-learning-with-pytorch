"""Small table-update primitives with no experiment or environment ownership."""

from numpy.typing import NDArray


def advance_trace(
    traces: NDArray,
    state: int,
    gamma: float,
    trace_decay: float,
    *,
    kind: str,
) -> None:
    """Decay a state trace, then accumulate or replace the current eligibility."""
    if kind not in ("accumulating", "replacing"):
        raise ValueError("kind must be accumulating or replacing.")
    if not 0 <= gamma <= 1 or not 0 <= trace_decay <= 1:
        raise ValueError("gamma and trace_decay must lie in [0, 1].")
    if traces.ndim != 1 or not 0 <= state < traces.size:
        raise ValueError("state must index a one-dimensional trace table.")
    traces *= gamma * trace_decay
    if kind == "accumulating":
        traces[state] += 1.0
    else:
        traces[state] = 1.0
