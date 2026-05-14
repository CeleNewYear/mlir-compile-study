"""
TileLang — Python interface for the TileLang MLIR compiler.

Usage:
    import tilelang

    # Compile with passes
    tilelang.compile("input.mlir", "output.mlir", passes=["canonicalize"])

    # Load, inspect, and save
    module = tilelang.load("input.mlir")
    module.apply_passes(["copy-lower"])
    module.save("output.mlir")
"""

from tilelang.compiler import compile, load, Module

__all__ = ["compile", "load", "Module"]
