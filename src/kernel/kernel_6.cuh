#pragma once

#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <stdio.h>
#include <stdlib.h>

#define OFFSET(row, col, ld) ((row)*(ld)+(col))
#define FETCH_FLOAT4(pointer) (reinterpret_cast<float4*>(&(pointer))[0])

template<const int BM,
        const int BN,
        const int BK,
        const int TM,
        const int TN>
__global__ void mysgemm_v6(int M, int N, int K, float alpha, float *A, float *B, float beta, float *C) {
    const uint bCol = blockIdx.x;
    const uint bRow = blockIdx.y;

    A = &A[bRow * BM * K];
    B = &B[bCol * BN];
    C = &C[bRow * BM * N + bCol * BN];

    __shared__ float sA[BM * BK];
    __shared__ float sB[BK * BN];

    const uint tileColsNum = BM / TM;
    const uint tileRowsNum = BN / TN;
    const uint threadNum = tileRowsNum * tileColsNum; // 需要threadNum线程覆盖所有的thread tile (TM * TN)

    // 当前线程对应thread tile的左上角元素在block中的位置
    const uint tCol = (threadIdx.x % tileRowsNum) * TN;
    const uint tRow = (threadIdx.x / tileRowsNum) * TM;

    const uint ldgANum = BM * BK / (threadNum * 4); // 每个线程从A读取到sA需要的次数,现在每个线程每次可以读取4个float
    const uint ldgBNum = BK * BN / (threadNum * 4); // 每个线程从B读取到sB需要的次数,现在每个线程每次可以读取4个float

    const uint aTileCol = threadIdx.x % (BK / 4) * 4;
    const uint aTileRow = threadIdx.x / (BK / 4);
    const uint aTileStride = BM / ldgANum; // 一共需要ldgATimes轮, 平分一下得出每次需要跳转的行数

    const uint bTileCol = threadIdx.x % (BN / 4) * 4;
    const uint bTileRow = threadIdx.x / (BN / 4);
    const uint bTileStride = BK / ldgBNum;

    // 申请寄存器用于缓存, 向量化读取只是针对A的读取
    float ldgAReg[ldgANum * 4] = {0.}; // 每个线程读 ldgATimes 次，一共ldgATimes * 4个数用寄存器保存
    float aFrag[TM] = {0.};
    float bFrag[TN] = {0.};
    float accum[TM][TN] = {0.};

    #pragma unroll
    for (uint k = 0; k < K; k += BK) {
        // 读取sA
        #pragma unroll
        for (uint row = 0; row < BM; row += aTileStride) {
            const uint ldgIdx = row / aTileStride * 4;
            FETCH_FLOAT4(ldgAReg[ldgIdx]) = FETCH_FLOAT4(A[OFFSET(aTileRow + row, aTileCol, K)]);
            // sA转置存，其中ldgAReg做中间缓存，目的是读取时可以按FLOAT4读取
            sA[OFFSET(aTileCol, aTileRow + row, BM)] = ldgAReg[ldgIdx];
            sA[OFFSET(aTileCol + 1, aTileRow + row, BM)] = ldgAReg[ldgIdx + 1];
            sA[OFFSET(aTileCol + 2, aTileRow + row, BM)] = ldgAReg[ldgIdx + 2];
            sA[OFFSET(aTileCol + 3, aTileRow + row, BM)] = ldgAReg[ldgIdx + 3];
        }
        // 读取sB
        #pragma unroll
        for (uint row = 0; row < BK; row += bTileStride) {
            // sB不需要转置
            FETCH_FLOAT4(sB[OFFSET(bTileRow + row, bTileCol, BN)]) = FETCH_FLOAT4(B[OFFSET(bTileRow + row, bTileCol, N)]);
        }
        __syncthreads();

        A += BK;
        B += BK * N;

        #pragma unroll
        for (uint bk = 0; bk < BK; ++bk) {
            // 从sA读取到寄存器aFrag
            #pragma unroll
            for (uint row = 0; row < TM; row += 4) {
                FETCH_FLOAT4(aFrag[row]) = FETCH_FLOAT4(sA[OFFSET(bk, tRow + row, BM)]); // sA转置过,这里ld(leading dimension)是BM
            }
            #pragma unroll
            for (uint col = 0; col < TN; col += 4) {
                FETCH_FLOAT4(bFrag[col]) = FETCH_FLOAT4(sB[OFFSET(bk, tCol + col, BN)]);
            }
            #pragma unroll
            for (uint row = 0; row < TM; ++row) {
                for (uint col = 0; col < TN; ++col) {
                    accum[row][col] += aFrag[row] * bFrag[col];
                }
            }
        }
        __syncthreads();
    }

    // 写回结果的时候同样也是利用float4来减少访存次数
    #pragma unroll
    for (uint row = 0; row < TM; ++row) {
        #pragma unroll
        for (uint col = 0; col < TN; col += 4) {
            float4 cTmp = FETCH_FLOAT4(C[OFFSET(tRow + row, tCol + col, N)]);
            cTmp.x = alpha * accum[row][col] + beta * cTmp.x;
            cTmp.y = alpha * accum[row][col + 1] + beta * cTmp.y;
            cTmp.z = alpha * accum[row][col + 2] + beta * cTmp.z;
            cTmp.w = alpha * accum[row][col + 3] + beta * cTmp.w;
            FETCH_FLOAT4(C[OFFSET(tRow + row, tCol + col, N)]) = cTmp;
        }
    }
}