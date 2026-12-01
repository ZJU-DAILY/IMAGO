"""The one shared baseline setting: how many results each native search may return."""
import inspect

TOP_K = 5


def capped_call(function, parameter, *args, **kwargs):
    """Cap the actual search input, including positional limits, before it reaches the store."""
    bound = inspect.signature(function).bind_partial(*args, **kwargs)
    requested = bound.arguments.get(parameter)
    bound.arguments[parameter] = TOP_K if requested is None else min(TOP_K, max(0, int(requested)))
    return function(*bound.args, **bound.kwargs)
