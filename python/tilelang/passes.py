"""
Pass registry for TileLang — maps human-readable pass names to pipeline specs.

Add new passes here as they are implemented in C++.
"""

# Registry of available passes with descriptions.
PASS_REGISTRY = {
    # "copy-lower": {
    #     "description": "Lower tilelang.copy operations to memref/vector ops.",
    #     "pipeline": "copy-lower",
    # },
}

# Convenience: re-export standard MLIR passes that are always useful.
STANDARD_PASSES = [
    "canonicalize",
    "cse",
    "inline",
    "symbol-dce",
]


def list_passes():
    """Return a list of all registered TileLang pass names with descriptions."""
    return [(name, info["description"]) for name, info in PASS_REGISTRY.items()]


def resolve_passes(pass_names):
    """Convert a list of pass names to pipeline strings."""
    resolved = []
    for name in pass_names:
        if name in PASS_REGISTRY:
            resolved.append(PASS_REGISTRY[name]["pipeline"])
        else:
            # Assume it's a standard MLIR pass name
            resolved.append(name)
    return resolved
