//===- matmul.mlir - tilelang.copy + linalg + memref pipeline -----------===//
//
// Demonstrates a matrix multiply pipeline:
//   1. Allocate input/output memrefs
//   2. Use tilelang.copy to transpose/reshape inputs for optimal layout
//   3. Compute matrix multiply using linalg.matmul
//   4. Use tilelang.copy to reshape output
//
//===----------------------------------------------------------------------===//

// ---------------------------------------------------------------------------
// Example 1: linalg.matmul with tilelang.copy for layout optimization
//   C[M,N] = A[M,K] * B[K,N]
// ---------------------------------------------------------------------------
func.func @matmul_with_copy(
    %A: memref<4x8xf32>,     // 4x8 f32 (MxK)
    %B: memref<8x6xf32>,     // 8x6 f32 (KxN)
    %C: memref<4x6xf32>      // 4x6 f32 output (MxN)
) {
  // Step 1: Copy A into a buffer with f32→f16 conversion for compact storage
  %A_compact = memref.alloc() : memref<4x8xf16>
  tilelang.copy src = %A : memref<4x8xf32>, dst = %A_compact : memref<4x8xf16>

  // Copy B from 8x6 (KxN) to transposed layout 6x8 (NxK) for better cache
  %B_trans = memref.alloc() : memref<6x8xf16>
  // NOTE: In a real compiler, a transpose lowering pass would emit this.
  // Here tilelang.copy handles the reshape when element counts match:
  // 8*6 = 48, 6*8 = 48 — valid reshape (but not actually a transpose!)
  tilelang.copy src = %B : memref<8x6xf32>, dst = %B_trans : memref<6x8xf16>

  // Step 2: Promote back to f32 for actual computation
  %A_f32 = memref.alloc() : memref<4x8xf32>
  tilelang.copy src = %A_compact : memref<4x8xf16>, dst = %A_f32 : memref<4x8xf32>

  %B_f32 = memref.alloc() : memref<8x6xf32>
  %B_flat = memref.alloc() : memref<48xf16>     // intermediate flat buffer
  tilelang.copy src = %B_trans : memref<6x8xf16>, dst = %B_flat : memref<48xf16>
  tilelang.copy src = %B_flat : memref<48xf16>, dst = %B_f32 : memref<8x6xf32>

  // Step 3: linalg.matmul — structured matmul on memrefs
  //   C[m,n] = sum_k A[m,k] * B[k,n]
  linalg.matmul
    ins(%A_f32, %B_f32 : memref<4x8xf32>, memref<8x6xf32>)
    outs(%C : memref<4x6xf32>)

  // Cleanup
  memref.dealloc %A_compact : memref<4x8xf16>
  memref.dealloc %B_trans : memref<6x8xf16>
  memref.dealloc %A_f32 : memref<4x8xf32>
  memref.dealloc %B_f32 : memref<8x6xf32>
  memref.dealloc %B_flat : memref<48xf16>
  return
}

// ---------------------------------------------------------------------------
// Example 2: linalg.fill + linalg.matmul — initialize output then compute
// ---------------------------------------------------------------------------
func.func @matmul_with_init(
    %A: memref<2x3xf32>,
    %B: memref<3x4xf32>,
    %C: memref<2x4xf32>
) {
  // Initialize C to zero using linalg.fill
  %c0_f32 = arith.constant 0.0 : f32
  linalg.fill ins(%c0_f32 : f32) outs(%C : memref<2x4xf32>)

  // Copy A to f64 precision for accumulation
  %A_high = memref.alloc() : memref<2x3xf64>
  tilelang.copy src = %A : memref<2x3xf32>, dst = %A_high : memref<2x3xf64>

  %B_high = memref.alloc() : memref<3x4xf64>
  tilelang.copy src = %B : memref<3x4xf32>, dst = %B_high : memref<3x4xf64>

  // Accumulate into f64 then copy back
  %C_tmp = memref.alloc() : memref<2x4xf64>
  %c0_f64 = arith.constant 0.0 : f64
  linalg.fill ins(%c0_f64 : f64) outs(%C_tmp : memref<2x4xf64>)
  linalg.matmul
    ins(%A_high, %B_high : memref<2x3xf64>, memref<3x4xf64>)
    outs(%C_tmp : memref<2x4xf64>)

  // Copy f64 result back to f32 output
  tilelang.copy src = %C_tmp : memref<2x4xf64>, dst = %C : memref<2x4xf32>

  memref.dealloc %A_high : memref<2x3xf64>
  memref.dealloc %B_high : memref<3x4xf64>
  memref.dealloc %C_tmp : memref<2x4xf64>
  return
}
