#pragma once

#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <stdio.h>
#include <stdlib.h>

template<const int BM,
        const int BN,
        const int BK,
        const int TM>
__global__ void mysgemm_v3(int M, int N, int K, float alpha, float *A, float *B, float beta, float *C) {
    const uint bCol = blockIdx.x;
    const uint bRow = blockIdx.y;

    // 更新起始地址，定位当前block处理ABC矩阵得初始地址，简化实现
    A = &A[bRow * BM * K];
    B = &B[bCol * BN];
    C = &C[bRow * BM * N + bCol * BN];

    const uint threadNum = BM * BN / TM; // 一个block负责C中 BM * BN 个元素的计算，其中每个线程负责TM，需要threadNum个线程

    // 当前线程对应thread tile的左上角元素在block中的位置
    const uint tCol = threadIdx.x % BN; // BN维度与v2版本一致，即TN = 1
    const uint tRow = threadIdx.x / BN * TM; // 在BM维度，现在每个线程需要负责TM个元素的处理

    __shared__ float sA[BM * BK];
    __shared__ float sB[BK * BN];

    /*
    当前线程负责搬运全局内存中 A(aTileRow，aTileCol)元素至共享内存 sA(aTileRow，aTileCol)

    aTileStride表示block中线程可搬运aTileStride行至共享内存, 例如：
    - 若BM=64,BK=8,threadNum=512,则aTileStride = 64 = BM，表示每个线程搬运一轮即可完成所需元素的搬运;
    - 若BM=128,BK=8,threadNum=512,则aTileStride = 64 = 1/2 BM,表示每个线程搬运两轮即可完成所需元素的搬运;
    */
    const uint aTileCol = threadIdx.x % BK;
    const uint aTileRow = threadIdx.x / BK;
    const uint aTileStride = threadNum / BK;

    const uint bTileCol = threadIdx.x % BN;
    const uint bTileRow = threadIdx.x / BN;
    const uint bTileStride = threadNum / BN;

    float tmp[TM + 1] = {0.};

    #pragma unroll
    for (uint k = 0; k < K; k += BK) {
        // 相比上个版本，主要的区别在于现在每个线程需要负责更多元素的读取
        // 协同读取A矩阵分块
        #pragma unroll
        for (uint row = 0; row < BM; row += aTileStride) {
            sA[(aTileRow + row) * BK + aTileCol] = A[(aTileRow + row) * K + aTileCol];
        }
        // 协同读取B矩阵分块
        #pragma unroll
        for (uint row = 0; row < BK; row += bTileStride) {
            sB[(bTileRow + row) * BN + bTileCol] = B[(bTileRow + row) * N + bTileCol];
        }
        __syncthreads();

        // 更新起始坐标
        A += BK;
        B += BK * N;

        #pragma unroll
        for (uint bk = 0; bk < BK; ++bk) {
            tmp[TM] = sB[bk * BN + tCol]; // 一维thread Tile TM * TN, 其中TN=1, 相当于每个线程计算sA中 TM * 1 一列元素与 sB中 1*1一个元素的矩阵乘积
            #pragma unroll
            for (int tm = 0; tm < TM; ++tm) {
                tmp[tm] += sA[(tRow + tm) * BK + bk] * tmp[TM];
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (uint tm = 0; tm < TM; ++tm) {
        C[(tRow + tm) * N + tCol] = alpha * tmp[tm] + beta * C[(tRow + tm) * N + tCol];
    }
}