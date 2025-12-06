#pragma once

#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <stdio.h>
#include <stdlib.h>

__global__ __launch_bounds__(1024) void
mysgemm_v1(int M, int N, int K, float alpha, float *A, float *B, float beta, float *C) {

    const uint gCol = blockIdx.x * blockDim.x + threadIdx.x;
    const uint gRow = blockIdx.y * blockDim.y + threadIdx.y;

    if (gRow < M && gCol < N) {
        float tmp = 0.0;
        for (uint k = 0; k < K; ++k) {
            tmp += A[gRow * K + k] * B[k * N + gCol];
        }
        
        C[gRow * N + gCol] = alpha * tmp + beta * C[gRow * N + gCol];
    }
}