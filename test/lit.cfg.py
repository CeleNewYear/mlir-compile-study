# Configuration for the LLVM Integrated Tester (LIT) for TileLang tests.
import os
import lit.formats

config.name = "TileLang"
config.test_format = lit.formats.ShTest(not llvm_config.use_lit_shell)
config.suffixes = [".mlir"]
config.test_source_root = os.path.dirname(__file__)
