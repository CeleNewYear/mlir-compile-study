"""TileLang Algorithm Python bindings."""

from tilelang.compiler import Module


def build_graph(module: Module):
    """Build a computation graph from a TileLang module.

    (Placeholder — will call tilelang-opt graph analysis pass.)
    """
    raise NotImplementedError("Graph building via Python not yet implemented")


def analyze(module: Module):
    """Run analysis on a TileLang module.

    (Placeholder — will call tilelang-opt analysis pass.)
    """
    raise NotImplementedError("Analysis via Python not yet implemented")
