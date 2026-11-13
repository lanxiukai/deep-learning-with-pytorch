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


def advance_action_trace(
    traces: NDArray, state: int, action: int, gamma: float, trace_decay: float
) -> None:
    """Decay then accumulate one state-action eligibility, including exact ties."""
    if (
        traces.ndim != 2
        or not 0 <= state < traces.shape[0]
        or not 0 <= action < traces.shape[1]
    ):
        raise ValueError("state/action must index a two-dimensional trace table.")
    if not 0 <= gamma <= 1 or not 0 <= trace_decay <= 1:
        raise ValueError("gamma and trace_decay must lie in [0,1].")
    traces *= gamma * trace_decay
    traces[state, action] += 1.0
