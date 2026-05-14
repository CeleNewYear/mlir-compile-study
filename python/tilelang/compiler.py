"""
TileLang compiler — parse, optimize, and emit MLIR via tilelang-opt.
"""

import subprocess
import os
import tempfile
from typing import List, Optional


def _find_tool(name: str) -> str:
    """Find a TileLang tool binary, searching common locations."""
    # Check alongside this package
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    candidates = [
        os.path.join(base, "..", "build", "bin", name),
        os.path.join(base, "..", "..", "build", "bin", name),
        name,  # fallback to PATH
    ]
    for c in candidates:
        if os.path.isfile(c) and os.access(c, os.X_OK):
            return os.path.abspath(c)
    return name  # hope it's on PATH


class Module:
    """An in-memory MLIR module loaded from a file."""

    def __init__(self, mlir_text: str, filepath: Optional[str] = None):
        self._text = mlir_text
        self._filepath = filepath

    def apply_passes(self, passes: List[str]) -> "Module":
        """Apply a list of passes and return self for chaining.

        Args:
            passes: List of pass names (e.g., ["canonicalize", "cse"]).

        Returns:
            self (allows chaining: module.apply_passes([...]).save(...))
        """
        if not passes:
            return self

        import tempfile

        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".mlir", delete=False
        ) as tmp_in:
            tmp_in.write(self._text)
            tmp_in.flush()
            tmp_in_path = tmp_in.name

        tmp_out_path = tmp_in_path + ".out.mlir"

        try:
            cmd = [_find_tool("tilelang-opt"), tmp_in_path, "-o", tmp_out_path]
            for p in passes:
                cmd.extend(["--pass-pipeline", f"builtin.module({p})"])

            result = subprocess.run(cmd, capture_output=True, text=True)

            if result.returncode != 0:
                raise RuntimeError(
                    f"tilelang-opt failed:\n{result.stderr}"
                )

            with open(tmp_out_path, "r") as f:
                self._text = f.read()

        finally:
            for p in [tmp_in_path, tmp_out_path]:
                if os.path.exists(p):
                    os.unlink(p)

        return self

    def save(self, filepath: str) -> None:
        """Write the module to a file."""
        with open(filepath, "w") as f:
            f.write(self._text)

    def dump(self) -> str:
        """Return the MLIR text."""
        return self._text

    def __repr__(self) -> str:
        preview = self._text[:200] + "..." if len(self._text) > 200 else self._text
        return f"<TileLang Module ({len(self._text)} chars): {preview}>"


def load(filepath: str) -> Module:
    """Load an MLIR file into a Module.

    Args:
        filepath: Path to the .mlir file.

    Returns:
        A Module object.
    """
    with open(filepath, "r") as f:
        text = f.read()

    # Parse to validate (tilelang-opt parses and prints)
    cmd = [_find_tool("tilelang-opt"), filepath]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"Failed to parse {filepath}:\n{result.stderr}")

    return Module(text, filepath)


def compile(
    input_file: str,
    output_file: Optional[str] = None,
    passes: Optional[List[str]] = None,
) -> str:
    """Compile/optimize an MLIR file with the given passes.

    Args:
        input_file:  Path to the input .mlir file.
        output_file: Path to the output .mlir file (default: input + ".opt.mlir").
        passes:      List of pass names to apply.

    Returns:
        The output file path.
    """
    if passes is None:
        passes = []

    if output_file is None:
        output_file = input_file + ".opt.mlir"

    module = load(input_file)
    module.apply_passes(passes)
    module.save(output_file)

    return output_file
