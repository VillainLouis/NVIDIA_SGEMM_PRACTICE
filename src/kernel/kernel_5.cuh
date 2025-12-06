#pragma once

#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <stdio.h>
#include <stdlib.h>

template<const int BM,
        const int BN,
        const int BK,
        const int TM,
        const int TN>
__global__ void mysgemm_v5(int M, int N, int K, float alpha, float *A, float *B, float beta, float *C) {
    // 定位当前线程需要处理的ABC矩阵初始地址，简化实现
    const uint bCol = blockIdx.x;
    const uint bRow = blockIdx.y;
    
    A = &A[bRow * BM * K];
    B = &B[bCol * BN];
    C = &C[bRow * BM * N + bCol * BN];

    __shared__ float sA[BM * BK];
    __shared__ float sB[BK * BN];

    const uint tileColsNum = BM / TM;
    const uint tileRowsNum = BN / TN;
    const uint threadNum = tileRowsNum * tileColsNum; // 现在一个线程处理TM * TN大小的tile, 覆盖BM * BN block的元素需要threadNum个线程

    // 当前线程对应thread tile的左上角元素在block中的位置
    const uint tCol = (threadIdx.x % tileColsNum) * TN; // 还是在tCol维度做到连续, 方便访问global memory
    const uint tRow = (threadIdx.x / tileColsNum) * TM;

    // 重新映射坐标, 定位每个线程需要负责读取的元素以及如果需要多次读取, 每次需要跳过的步数Stride
    const uint aTileCol = threadIdx.x % BK;
    const uint aTileRow = threadIdx.x / BK;
    const uint aTileStride = threadNum / BK;

    const uint bTileCol = threadIdx.x % BN;
    const uint bTileRow = threadIdx.x / BN;
    const uint bTileStride = threadNum / BN;

    float tmp[TM][TN] = {0.}; // 寄存器数组缓存结果, 每个线程计算TM * TN tile的局部结果
    float aFrag[TM] = {0.};
    float bFrag[TN] = {0.};

    #pragma unroll
    for (uint k = 0; k < K; k += BK) {
        #pragma unroll
        for (uint row = 0; row < BM; row += aTileStride) {
            sA[(aTileRow + row) * BK + aTileCol] = A[(aTileRow + row) * K + aTileCol];
        }
        #pragma unroll
        for (uint row = 0; row < BK; row += bTileStride) {
            sB[(bTileRow + row) * BN + bTileCol] = B[(bTileRow + row) * N + bTileCol];
        }
        __syncthreads();

        A += BK;
        B += BK * N;

        // 当前线程迭代BK维度
        #pragma unroll
        for (uint bk = 0; bk < BK; ++bk) {
            // V5: 使用寄存器减少对于shared memory的访问
            #pragma unroll
            for (uint row = 0; row < TM; ++row) {
                aFrag[row] = sA[(tRow + row) * BK + bk];
            }
            #pragma unroll
            for (uint col = 0; col < TN; ++col) {
                bFrag[col] = sB[(bk * BN) + (tCol + col)];
            }
            #pragma unroll
            for (uint row = 0; row < TM; ++row) {
                for (uint col = 0; col < TN; ++col) {
                    tmp[row][col] += aFrag[row] * bFrag[col];
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (uint row = 0; row < TM; ++row) {
        for (uint col = 0; col < TN; ++col) {
            C[(tRow + row) * N + (tCol + col)] = alpha * tmp[row][col] + beta * C[(tRow + row) * N + (tCol + col)];
        }
    }
}