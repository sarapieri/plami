"""RoboVoLo's success check at the end of an episode: {ok, parts, source}."""

from __future__ import annotations

import inspect


def check_terms(ep, final: bool):
    """(final, end check): the last evaluation of the task's success predicate and its subtask chain."""
    fn = getattr(ep, "success_fn", None)
    try:
        src = inspect.getsource(fn) if fn is not None else None
    except Exception:
        src = None
    code = f"{getattr(fn, '__name__', fn)}({', '.join(f'{k}={v!r}' for k, v in (getattr(ep, 'success_params', None) or {}).items())})"
    parts = [{"label": "success_predicate", "code": code, "ok": bool(final)}]
    st = getattr(ep, "stage", None) or {}
    if st:
        parts.append(
            {
                "label": "subtask_chain",
                "code": str(st.get("status") or st.get("info") or ""),
                "ok": bool(st.get("completed")),
                "score": st.get("score"),
            }
        )
    return bool(final), {"ok": bool(final), "parts": parts, "source": src}
