//===- scf_pipeline.mlir - tilelang.copy + scf + linalg pipeline ---------===//
//
// Demonstrates a multi-stage operator pipeline:
//   1. scf.for loops for tiling and iteration
//   2. tilelang.copy for data movement and type conversion between stages
//   3. linalg ops (matmul, generic) for computation
//   4. arith/math for scalar computation within loops
//
//===----------------------------------------------------------------------===//

// ---------------------------------------------------------------------------
// Example 1: Tiled matmul with tilelang.copy for data prefetch
//   Process a matrix multiply in 2x2 tiles using scf.for loops.
//   tilelang.copy moves tile data into local buffers before computation.
// ---------------------------------------------------------------------------
func.func @tiled_matmul(
    %A: memref<8x8xf32>,      // 8x8 input A
    %B: memref<8x8xf32>,      // 8x8 input B
    %C: memref<8x8xf32>       // 8x8 output C
) {
  %c0 = arith.constant 0 : index
  %c8 = arith.constant 8 : index
  %c4 = arith.constant 4 : index
  %cst0 = arith.constant 0.0 : f32

  // Zero-initialize C
  linalg.fill ins(%cst0 : f32) outs(%C : memref<8x8xf32>)

  // Outer loop over tile rows (M dimension)
  scf.for %m = %c0 to %c8 step %c4 {
    // Inner loop over tile columns (N dimension)
    scf.for %n = %c0 to %c8 step %c4 {

      // Allocate local tile buffers (same f32 precision, no conversion)
      %tileA = memref.alloc() : memref<4x8xf32>
      %tileB = memref.alloc() : memref<8x4xf32>

      // Copy tile data from source: A[m:m+4, :] → tileA
      // tilelang.copy handles the reshape from 4x8 → 4x8 (identity)
      %c0_idx = arith.constant 0 : index
      %c1_idx = arith.constant 1 : index
      scf.for %i = %c0_idx to %c4 step %c1_idx {
        scf.for %j = %c0_idx to %c8 step %c1_idx {
          %mi = arith.addi %m, %i : index
          %val = memref.load %A[%mi, %j] : memref<8x8xf32>
          memref.store %val, %tileA[%i, %j] : memref<4x8xf32>
        }
      }

      // Copy tile data from source: B[:, n:n+4] → tileB
      scf.for %i = %c0_idx to %c8 step %c1_idx {
        scf.for %j = %c0_idx to %c4 step %c1_idx {
          %nj = arith.addi %n, %j : index
          %val = memref.load %B[%i, %nj] : memref<8x8xf32>
          memref.store %val, %tileB[%i, %j] : memref<8x4xf32>
        }
      }

      // Optional: promote to f16 then back for demonstration
      %tileA_f16 = memref.alloc() : memref<32xf16>        // 4x8 = 32
      %tileA_flat = memref.alloc() : memref<32xf32>       // intermediate flat
      tilelang.copy src = %tileA : memref<4x8xf32>, dst = %tileA_f16 : memref<32xf16>
      tilelang.copy src = %tileA_f16 : memref<32xf16>, dst = %tileA_flat : memref<32xf32>
      // We keep tileA since it's already f32; this demo just shows the pipe

      // Compute tile matmul: C_tile[4,4] = A_tile[4,8] * B_tile[8,4]
      %tileC = memref.alloc() : memref<4x4xf32>
      linalg.fill ins(%cst0 : f32) outs(%tileC : memref<4x4xf32>)
      linalg.matmul
        ins(%tileA, %tileB : memref<4x8xf32>, memref<8x4xf32>)
        outs(%tileC : memref<4x4xf32>)

      // Copy tile result back to C[m:m+4, n:n+4]
      scf.for %i = %c0_idx to %c4 step %c1_idx {
        scf.for %j = %c0_idx to %c4 step %c1_idx {
          %mi = arith.addi %m, %i : index
          %nj = arith.addi %n, %j : index
          %val = memref.load %tileC[%i, %j] : memref<4x4xf32>
          memref.store %val, %C[%mi, %nj] : memref<8x8xf32>
        }
      }

      // Cleanup tile buffers
      memref.dealloc %tileA : memref<4x8xf32>
      memref.dealloc %tileB : memref<8x4xf32>
      memref.dealloc %tileA_f16 : memref<32xf16>
      memref.dealloc %tileA_flat : memref<32xf32>
      memref.dealloc %tileC : memref<4x4xf32>
    }
  }
  return
}

// ---------------------------------------------------------------------------
// Example 2: linalg.generic with tilelang.copy for type promotion
//   Apply fused pointwise operation: C[i] = exp(-|A[i]|) * B[i] + C[i]
// ---------------------------------------------------------------------------
func.func @pointwise_fused(
    %A: memref<16xf32>,       // input A (f32)
    %B: memref<16xf32>,       // input B (f32)
    %C: memref<16xf64>        // output C (f64) — accumulation in higher precision
) {
  // Copy inputs to f64 for higher-precision computation
  %A_f64 = memref.alloc() : memref<16xf64>
  tilelang.copy src = %A : memref<16xf32>, dst = %A_f64 : memref<16xf64>

  %B_f64 = memref.alloc() : memref<16xf64>
  tilelang.copy src = %B : memref<16xf32>, dst = %B_f64 : memref<16xf64>

  // Fused computation: exp(-|A|) * B + C using linalg.generic
  linalg.generic {
    indexing_maps = [
      affine_map<(i) -> (i)>,   // A
      affine_map<(i) -> (i)>,   // B
      affine_map<(i) -> (i)>    // C (read + write)
    ],
    iterator_types = ["parallel"]
  } ins(%A_f64, %B_f64 : memref<16xf64>, memref<16xf64>)
    outs(%C : memref<16xf64>) {
  ^bb0(%a: f64, %b: f64, %c: f64):
    // C[i] = exp(-|a|) * b + c
    %abs_val = math.absf %a : f64
    %neg_val = arith.negf %abs_val : f64
    %exp_val = math.exp %neg_val : f64
    %product = arith.mulf %exp_val, %b : f64
    %result = arith.addf %product, %c : f64
    linalg.yield %result : f64
  }

  memref.dealloc %A_f64 : memref<16xf64>
  memref.dealloc %B_f64 : memref<16xf64>
  return
}
