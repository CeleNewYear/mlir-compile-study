// Test 1: Same type, same rank, SSA form
func.func @test_ssa_same_type(%src: vector<4x8xf32>) -> vector<4x8xf32> {
  %0 = tilelang.copy src = %src : vector<4x8xf32>, dst = vector<4x8xf32>
  return %0 : vector<4x8xf32>
}

// Test 2: Different rank (2D → 1D), SSA form
func.func @test_ssa_2d_to_1d(%src: memref<2x3xf32>) -> memref<6xf32> {
  %0 = tilelang.copy src = %src : memref<2x3xf32>, dst = memref<6xf32>
  return %0 : memref<6xf32>
}

// Test 3: Type conversion f32 → f16, SSA form
func.func @test_ssa_f32_to_f16(%src: memref<4x8xf32>) -> memref<4x8xf16> {
  %0 = tilelang.copy src = %src : memref<4x8xf32>, dst = memref<4x8xf16>
  return %0 : memref<4x8xf16>
}

// Test 4: f64 → f32 with vector type
func.func @test_ssa_f64_to_f32(%src: vector<8xf64>) -> vector<8xf32> {
  %0 = tilelang.copy src = %src : vector<8xf64>, dst = vector<8xf32>
  return %0 : vector<8xf32>
}

// Test 5: bf16 → f32 with vector type
func.func @test_ssa_bf16_to_f32(%src: vector<4xbf16>) -> vector<4xf32> {
  %0 = tilelang.copy src = %src : vector<4xbf16>, dst = vector<4xf32>
  return %0 : vector<4xf32>
}

// Test 6: 3D → 1D reshape, SSA form
func.func @test_ssa_3d_to_1d(%src: memref<2x3x4xf32>) -> memref<24xf32> {
  %0 = tilelang.copy src = %src : memref<2x3x4xf32>, dst = memref<24xf32>
  return %0 : memref<24xf32>
}

// Test 7: In-place memref copy with rank change
func.func @test_inplace_2d_to_1d(%src: memref<2x3xf32>, %dst: memref<6xf32>) {
  tilelang.copy src = %src : memref<2x3xf32>, dst = %dst : memref<6xf32>
  return
}

// Test 8: In-place type conversion f32 → f16
func.func @test_inplace_fp32_to_fp16(%src: memref<4x8xf32>, %dst: memref<4x8xf16>) {
  tilelang.copy src = %src : memref<4x8xf32>, dst = %dst : memref<4x8xf16>
  return
}

// Test 9: In-place i32 → f32 with reshape
func.func @test_inplace_i32_to_f32(%src: memref<3x4xi32>, %dst: memref<12xf32>) {
  tilelang.copy src = %src : memref<3x4xi32>, dst = %dst : memref<12xf32>
  return
}

// Test 10: In-place vector → memref
func.func @test_inplace_vector_to_memref(%src: vector<16xf32>, %dst: memref<4x4xf16>) {
  tilelang.copy src = %src : vector<16xf32>, dst = %dst : memref<4x4xf16>
  return
}

// Test 11: In-place vector → vector
func.func @test_inplace_vector_to_vector(%src: vector<8xf32>, %dst: vector<8xf64>) {
  tilelang.copy src = %src : vector<8xf32>, dst = %dst : vector<8xf64>
  return
}

// Test 12: In-place memref → vector
func.func @test_inplace_memref_to_vector(%src: memref<2x4xf16>, %dst: vector<8xf32>) {
  tilelang.copy src = %src : memref<2x4xf16>, dst = %dst : vector<8xf32>
  return
}

// Test 13: Dynamic memref (element count check skipped)
func.func @test_dynamic_memref(%src: memref<?x?xf32>) -> memref<?xf32> {
  %0 = tilelang.copy src = %src : memref<?x?xf32>, dst = memref<?xf32>
  return %0 : memref<?xf32>
}

// Test 14: 1-element copy
func.func @test_single_element(%src: memref<1xf64>) -> memref<1x1xf32> {
  %0 = tilelang.copy src = %src : memref<1xf64>, dst = memref<1x1xf32>
  return %0 : memref<1x1xf32>
}

// Test 15: 3D → 2D
func.func @test_3d_to_2d(%src: memref<3x4x2xf32>) -> memref<6x4xf32> {
  %0 = tilelang.copy src = %src : memref<3x4x2xf32>, dst = memref<6x4xf32>
  return %0 : memref<6x4xf32>
}
