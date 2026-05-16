//===- elementwise.mlir - tilelang.copy + arith + memref pipeline --------===//
//
// Demonstrates an element-wise vector addition pipeline:
//   1. Allocate two input memrefs (via memref.alloc)
//   2. Use tilelang.copy to reshape and convert data types
//   3. Compute element-wise add using arith.addf inside scf.for
//   4. Use tilelang.copy to reshape output
//
//===----------------------------------------------------------------------===//

// ---------------------------------------------------------------------------
// Example 1: Element-wise f32 vector add with reshape via tilelang.copy
// ---------------------------------------------------------------------------
func.func @elementwise_add_reshape(
    %A: memref<4x8xf32>,    // input: 4x8 f32
    %B: memref<4x8xf32>,    // input: 4x8 f32
    %C: memref<32xf32>      // output: flat 32-element f32 (4x8 = 32)
) {
  // Step 1: Reshape inputs from 4x8 to flat 32-element with f32→f16 conversion
  %bufA = memref.alloc() : memref<32xf16>
  tilelang.copy src = %A : memref<4x8xf32>, dst = %bufA : memref<32xf16>

  %bufB = memref.alloc() : memref<32xf16>
  tilelang.copy src = %B : memref<4x8xf32>, dst = %bufB : memref<32xf16>

  // Step 2: Convert back to f32 for computation
  %workA = memref.alloc() : memref<32xf32>
  tilelang.copy src = %bufA : memref<32xf16>, dst = %workA : memref<32xf32>

  %workB = memref.alloc() : memref<32xf32>
  tilelang.copy src = %bufB : memref<32xf16>, dst = %workB : memref<32xf32>

  // Step 3: Element-wise add: C[i] = (A[i] + B[i]) * 2.0
  %c0 = arith.constant 0 : index
  %c32 = arith.constant 32 : index
  %c1 = arith.constant 1 : index
  %cst2 = arith.constant 2.0 : f32

  scf.for %i = %c0 to %c32 step %c1 {
    %a_val = memref.load %workA[%i] : memref<32xf32>
    %b_val = memref.load %workB[%i] : memref<32xf32>
    %sum = arith.addf %a_val, %b_val : f32
    %scaled = arith.mulf %sum, %cst2 : f32
    memref.store %scaled, %C[%i] : memref<32xf32>
  }

  memref.dealloc %bufA : memref<32xf16>
  memref.dealloc %bufB : memref<32xf16>
  memref.dealloc %workA : memref<32xf32>
  memref.dealloc %workB : memref<32xf32>
  return
}

// ---------------------------------------------------------------------------
// Example 2: math.fabs + arith chain with tilelang.copy type promotion
// ---------------------------------------------------------------------------
func.func @elementwise_abs_scale(
    %src: memref<8xf16>,    // input: 8 f16 values
    %dst: memref<8xf64>     // output: 8 f64 values
) {
  // Promote f16 → f32 for computation
  %f32buf = memref.alloc() : memref<8xf32>
  tilelang.copy src = %src : memref<8xf16>, dst = %f32buf : memref<8xf32>

  %c0 = arith.constant 0 : index
  %c8 = arith.constant 8 : index
  %c1 = arith.constant 1 : index
  %pi = arith.constant 3.141592653589793 : f64

  scf.for %i = %c0 to %c8 step %c1 {
    %val = memref.load %f32buf[%i] : memref<8xf32>
    // math.absf: absolute value
    %abs = math.absf %val : f32
    // Promote f32→f64 then scale by PI
    %f64val = arith.extf %abs : f32 to f64
    %result = arith.mulf %f64val, %pi : f64
    memref.store %result, %dst[%i] : memref<8xf64>
  }

  memref.dealloc %f32buf : memref<8xf32>
  return
}
