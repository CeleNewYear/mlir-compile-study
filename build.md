# TileLang 构建指南

## 项目结构

```
tilelang-compile-test/
├── CMakeLists.txt              # 根 CMake
├── build.sh                    # 一键构建脚本
├── build/                      # (构建产物)
├── 3rdparty/
│   └── llvm-project/           # LLVM/MLIR 源码
├── include/
│   └── TileLang/
│       ├── Dialect/
│       │   ├── TileLangBase.td # 共享方言定义 + 类型约束
│       │   └── Copy/           # Copy 操作
│       │       ├── CopyOps.td
│       │       └── CopyOps.h
│       ├── Passes/
│       │   └── Passes.h        # Pass 注册
│       └── Algorithm/
│           ├── Graph/          # 计算图构建
│           └── Analysis/       # IR 分析
├── lib/
│   ├── Dialect/Copy/           # Copy 方言实现
│   ├── Passes/                 # Pass 实现
│   └── Algorithm/              # 算法实现
├── tools/
│   ├── copy-gen/               # 生成示例 MLIR
│   └── tilelang-opt/           # TileLang 优化器 (类 mlir-opt)
├── test/
│   ├── lit.cfg.py              # LIT 测试配置
│   └── Dialect/Copy/           # Copy 测试用例
│       ├── valid.mlir          # 合法用例
│       └── errors.mlir         # 错误用例
└── python/
    └── tilelang/
        ├── __init__.py
        ├── compiler.py          # 主 Python 接口
        ├── passes.py            # Pass 注册表
        ├── dialect/             # 方言 Python 绑定
        └── algorithm/           # 算法 Python 绑定
```

## 快速构建

### 前置条件

- CMake >= 3.20
- Ninja
- 支持 C++17 的编译器 (GCC 11+ / Clang 14+)

### 1. 首次完整构建 (LLVM/MLIR + TileLang)

```bash
./build.sh
```

### 2. 仅构建 TileLang (LLVM 已编译)

```bash
./build.sh --skip-llvm
```

### 3. 清理并重新构建

```bash
./build.sh --clean
```

## 构建产物

| 产物 | 路径 |
|------|------|
| MLIRCopyOps 库 | `build/lib/libMLIRCopyOps.a` |
| TileLangPasses 库 | `build/lib/libTileLangPasses.a` |
| TileLangAlgoGraph 库 | `build/lib/libTileLangAlgoGraph.a` |
| TileLangAlgoAnalysis 库 | `build/lib/libTileLangAlgoAnalysis.a` |
| copy-gen 工具 | `build/bin/copy-gen` |
| tilelang-opt 工具 | `build/bin/tilelang-opt` |

## 使用方法

### 生成示例 MLIR

```bash
./build/bin/copy-gen
```

### 优化 MLIR 文件

```bash
./build/bin/tilelang-opt --pass-pipeline='builtin.module(canonicalize)' input.mlir -o output.mlir
```

### Python 接口

```bash
PYTHONPATH=$(pwd)/python python3
```

```python
import tilelang

# 加载并优化
m = tilelang.load("test/Dialect/Copy/valid.mlir")
m.apply_passes(["canonicalize", "cse"])
m.save("output.mlir")

# 或一行
tilelang.compile("input.mlir", "output.mlir", passes=["canonicalize"])
```
