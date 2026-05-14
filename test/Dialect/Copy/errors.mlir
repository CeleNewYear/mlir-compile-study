// ERROR 1: Element count mismatch (6 vs 7)
func.func @error_elem_count_mismatch(%src: memref<2x3xf32>) -> memref<7xf32> {
  %0 = tilelang.copy src = %src : memref<2x3xf32>, dst = memref<7xf32>
  return %0 : memref<7xf32>
}

// ERROR 2: Tensor type not supported
func.func @error_tensor(%src: tensor<4x8xf32>) -> tensor<4x8xf32> {
  %0 = tilelang.copy src = %src : tensor<4x8xf32>, dst = tensor<4x8xf32>
  return %0 : tensor<4x8xf32>
}

// ERROR 3: Element count mismatch (24 vs 25)
func.func @error_elem_count_3d(%src: memref<2x3x4xf32>) -> memref<25xf32> {
  %0 = tilelang.copy src = %src : memref<2x3x4xf32>, dst = memref<25xf32>
  return %0 : memref<25xf32>
}

// ERROR 4: Scalar not allowed
func.func @error_scalar(%src: f32) -> f32 {
  %0 = tilelang.copy src = %src : f32, dst = f32
  return %0 : f32
}

// ERROR 5: Complex not allowed
func.func @error_complex(%src: complex<f32>) -> complex<f32> {
  %0 = tilelang.copy src = %src : complex<f32>, dst = complex<f32>
  return %0 : complex<f32>
}
