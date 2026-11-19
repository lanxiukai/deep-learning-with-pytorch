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
    traces *= gamma * trace_decay
    if kind == "accumulating":
        traces[state] += 1.0
    else:
        traces[state] = 1.0


def advance_action_trace(
    traces: NDArray, state: int, action: int, gamma: float, trace_decay: float
) -> None:
    """Decay then accumulate one state-action eligibility, including exact ties."""
    traces *= gamma * trace_decay
    traces[state, action] += 1.0
