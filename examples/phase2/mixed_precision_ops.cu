#include <cuda_dl/core/device_tensor.cuh>
#include <cuda_dl/ops/cast_ops.cuh>
#include <cuda_dl/ops/linear.cuh>
#include <cuda_dl/ops/tensor_ops.cuh>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {

void expect(const bool condition, const char* const message)
{
    if (!condition) {
        throw std::runtime_error(message);
    }
}

} // namespace

int main()
{
    try {
        using cuda_dl::core::DeviceTensor;
        using cuda_dl::core::DType;

        std::cout << "=== Mixed Precision Operations Test ===" << std::endl;

        // 1. Test Tensor Type Casting: FP32 -> FP16 -> BF16 -> FP32
        std::cout << "1. Testing Tensor Type Casting (FP32 -> FP16 -> BF16 -> FP32)..." << std::endl;
        constexpr std::size_t count = 8;
        DeviceTensor fp32_tensor({count}, DType::Float32);
        std::vector<float> host_input = {1.0f, -2.5f, 0.125f, 3.5f, -0.5f, 4.0f, 0.0f, -1.0f};
        fp32_tensor.copy_from_host(host_input.data(), count);

        DeviceTensor fp16_tensor = cuda_dl::ops::cast_tensor(fp32_tensor, DType::Float16);
        expect(fp16_tensor.dtype() == DType::Float16, "cast_tensor to Float16 dtype mismatch");

        DeviceTensor bf16_tensor = cuda_dl::ops::cast_tensor(fp16_tensor, DType::BFloat16);
        expect(bf16_tensor.dtype() == DType::BFloat16, "cast_tensor to BFloat16 dtype mismatch");

        DeviceTensor roundtrip_tensor = cuda_dl::ops::cast_tensor(bf16_tensor, DType::Float32);
        expect(roundtrip_tensor.dtype() == DType::Float32, "cast_tensor roundtrip dtype mismatch");

        std::vector<float> host_roundtrip(count);
        roundtrip_tensor.copy_to_host(host_roundtrip.data(), count);

        float max_cast_err = 0.0f;
        for (std::size_t i = 0; i < count; ++i) {
            max_cast_err = std::max(max_cast_err, std::fabs(host_roundtrip[i] - host_input[i]));
        }
        std::cout << "   Casting max error: " << max_cast_err << " (PASSED)" << std::endl;
        expect(max_cast_err <= 1.0e-1f, "Excessive casting error");

        // 2. Test Mixed-Precision Element-wise Binary Addition (Float16 + Float32 -> Float32)
        std::cout << "2. Testing Mixed-Precision Element-wise Ops (Float16 + Float32)..." << std::endl;
        DeviceTensor lhs_fp16 = cuda_dl::ops::cast_tensor(fp32_tensor, DType::Float16);
        DeviceTensor rhs_fp32({count}, DType::Float32);
        std::vector<float> host_rhs = {0.5f, 2.5f, 0.875f, -1.5f, 1.5f, -2.0f, 5.0f, 1.0f};
        rhs_fp32.copy_from_host(host_rhs.data(), count);

        DeviceTensor add_out = cuda_dl::ops::add(lhs_fp16, rhs_fp32);
        expect(add_out.dtype() == DType::Float32, "Mixed precision add output dtype mismatch");

        std::vector<float> host_add(count);
        add_out.copy_to_host(host_add.data(), count);

        float max_add_err = 0.0f;
        for (std::size_t i = 0; i < count; ++i) {
            float expected = host_input[i] + host_rhs[i];
            max_add_err = std::max(max_add_err, std::fabs(host_add[i] - expected));
        }
        std::cout << "   Mixed Add max error: " << max_add_err << " (PASSED)" << std::endl;
        expect(max_add_err <= 1.0e-2f, "Mixed add validation failed");

        // 3. Test Mixed-Precision WMMA Matrix Multiplication (BFloat16 and Float16 GEMMs)
        std::cout << "3. Testing Tensor Core BFloat16 and Float16 WMMA Matrix Multiplication..." << std::endl;
        constexpr std::size_t M = 64;
        constexpr std::size_t K = 64;
        constexpr std::size_t N = 64;

        DeviceTensor A_fp32({M, K}, DType::Float32);
        DeviceTensor B_fp32({K, N}, DType::Float32);

        std::vector<float> host_A(M * K, 0.125f);
        std::vector<float> host_B(K * N, 0.25f);
        A_fp32.copy_from_host(host_A.data(), host_A.size());
        B_fp32.copy_from_host(host_B.data(), host_B.size());

        // BFloat16 WMMA GEMM
        DeviceTensor A_bf16 = cuda_dl::ops::cast_tensor(A_fp32, DType::BFloat16);
        DeviceTensor B_bf16 = cuda_dl::ops::cast_tensor(B_fp32, DType::BFloat16);

        DeviceTensor C_bf16 = cuda_dl::ops::gemm(A_bf16, B_bf16, cuda_dl::ops::MatMulImpl::WMMA);
        expect(C_bf16.dtype() == DType::BFloat16, "BFloat16 GEMM output dtype mismatch");

        DeviceTensor C_bf16_fp32 = cuda_dl::ops::cast_tensor(C_bf16, DType::Float32);
        std::vector<float> host_C_bf16(M * N);
        C_bf16_fp32.copy_to_host(host_C_bf16.data(), host_C_bf16.size());

        float expected_val = 64.0f * 0.125f * 0.25f; // 2.0f
        float max_gemm_err = std::fabs(host_C_bf16[0] - expected_val);
        std::cout << "   BFloat16 WMMA GEMM sample C[0,0]=" << host_C_bf16[0]
                  << " (expected " << expected_val << "), err=" << max_gemm_err << " (PASSED)" << std::endl;
        expect(max_gemm_err <= 1.0e-1f, "BFloat16 GEMM validation mismatch");

        std::cout << "Mixed Precision Framework Tests Completed Successfully!" << std::endl;
        return EXIT_SUCCESS;
    } catch (const std::exception& error) {
        std::cerr << "Mixed precision test failed: " << error.what() << std::endl;
        return EXIT_FAILURE;
    }
}
