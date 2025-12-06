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
__global__ void mysgemm_v7(int M, int N, int K, float alpha, float *A, float *B, float beta, float *C) {
    const uint bCol = blockIdx.x;
    const uint bRow = blockIdx.y;

    A = &A[bRow * BM * K];
    B = &B[bCol * BN];
    C = &C[bRow * BM * N + bCol * BN];

    // // 增加一倍共享内存大小用于缓存
    __shared__ float sA[2][BM * BK];
    __shared__ float sB[2][BK * BN];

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
    float ldgBReg[ldgBNum * 4] = {0.};
    float aFrag[2][TM] = {0.};
    float bFrag[2][TN] = {0.};
    float accum[TM][TN] = {0.};

    // ############################################ 1. Preload：先加载 tile(0) 到 buffer 0   ################################################
    // Load global to shared
    #pragma unroll
    for (uint row = 0; row < BM; row += aTileStride) {
        const uint ldgIdx = row / aTileStride * 4;
        FETCH_FLOAT4(ldgAReg[ldgIdx]) = FETCH_FLOAT4(A[OFFSET(aTileRow + row, aTileCol, K)]);
        // sA转置存，其中ldgAReg做中间缓存，目的是读取时可以按FLOAT4读取
        sA[0][OFFSET(aTileCol, aTileRow + row, BM)] = ldgAReg[ldgIdx];
        sA[0][OFFSET(aTileCol + 1, aTileRow + row, BM)] = ldgAReg[ldgIdx + 1];
        sA[0][OFFSET(aTileCol + 2, aTileRow + row, BM)] = ldgAReg[ldgIdx + 2];
        sA[0][OFFSET(aTileCol + 3, aTileRow + row, BM)] = ldgAReg[ldgIdx + 3];
    }
    #pragma unroll
    for (uint row = 0; row < BK; row += bTileStride) {
        FETCH_FLOAT4(sB[0][OFFSET(bTileRow + row, bTileCol, BN)]) = FETCH_FLOAT4(B[OFFSET(bTileRow + row, bTileCol, N)]);
    }
    __syncthreads();

    // ############################################ 2.主循环：对 tile(i) 计算的同时预取 tile(i+1)  ################################################
    // first shared to reg
    #pragma unroll
    for (uint row = 0; row < TM; row += 4) {
        FETCH_FLOAT4(aFrag[0][row]) = FETCH_FLOAT4(sA[0][OFFSET(0, tRow + row, BM)]); // sA转置过,这里ld(leading dimension)是BM
    }
    #pragma unroll
    for (uint col = 0; col < TN; col += 4) {
        FETCH_FLOAT4(bFrag[0][col]) = FETCH_FLOAT4(sB[0][OFFSET(0, tCol + col, BN)]);
    }

    int writeIdx = 1; // 下一次写入的缓存区
    int loadIdx; // 下一次载入数据到reg的缓存区, 与writeIdx错开使用
    int k = 0;

    do {
        k += BK;
        if (k < K) {
            // Preload next tile to another buffer
            #pragma unroll
            for (uint row = 0; row < BM; row += aTileStride) {
                const uint ldgIdx = row / aTileStride * 4;
                FETCH_FLOAT4(ldgAReg[ldgIdx]) = FETCH_FLOAT4(A[OFFSET(aTileRow + row, aTileCol + k, K)]);
            }
            #pragma unroll
            for (uint row = 0; row < BK; row += bTileStride) {
                const uint ldgIdx = row / bTileStride * 4;
                FETCH_FLOAT4(ldgBReg[ldgIdx]) = FETCH_FLOAT4(B[OFFSET(k + bTileRow + row, bTileCol, N)]);
            }
        }

        // Compute current tile using buffer `buf`
        loadIdx = writeIdx ^ 1;
        #pragma unroll
        for (uint bk = 0; bk < BK - 1; ++bk) {
            #pragma unroll
            for (uint row = 0; row < TM; row += 4) {
                FETCH_FLOAT4(aFrag[(bk + 1) % 2][row]) = FETCH_FLOAT4(sA[loadIdx][OFFSET(bk + 1, tRow + row, BM)]);
            }
            #pragma unroll
            for (uint col = 0; col < TN; col += 4) {
                FETCH_FLOAT4(bFrag[(bk + 1) % 2][col]) = FETCH_FLOAT4(sB[loadIdx][OFFSET(bk + 1, tCol + col, BN)]);
            }
            #pragma unroll
            for (uint row = 0; row < TM; ++row) {
                for (uint col = 0; col < TN; ++col) {
                    accum[row][col] += aFrag[bk % 2][row] * bFrag[bk % 2][col];
                }
            }
        }

        if (k < K) {
            #pragma unroll
            // load reg to shared (也就是second global to shared)
            for (uint row = 0; row < BM; row += aTileStride) {
                const uint ldgIdx = row / aTileStride * 4;
                // 仍然转置sA
                sA[writeIdx][OFFSET(aTileCol, aTileRow + row, BM)] = ldgAReg[ldgIdx];
                sA[writeIdx][OFFSET(aTileCol + 1, aTileRow + row, BM)] = ldgAReg[ldgIdx + 1];
                sA[writeIdx][OFFSET(aTileCol + 2, aTileRow + row, BM)] = ldgAReg[ldgIdx + 2];
                sA[writeIdx][OFFSET(aTileCol + 3, aTileRow + row, BM)] = ldgAReg[ldgIdx + 3];
            }
            #pragma unroll
            for (uint row = 0; row < BK; row += bTileStride) {
                const uint ldgIdx = row / bTileStride * 4;
                FETCH_FLOAT4(sB[writeIdx][OFFSET(bTileRow + row, bTileCol, BN)]) = FETCH_FLOAT4(ldgBReg[ldgIdx]);
            }
            __syncthreads(); // 注意这里需要同步一次
            for (uint row = 0; row < TM; row += 4) {
                FETCH_FLOAT4(aFrag[0][row]) = FETCH_FLOAT4(sA[writeIdx][OFFSET(0, tRow + row, BM)]);
            }
            for (uint col = 0; col < TN; col += 4) {
                FETCH_FLOAT4(bFrag[0][col]) = FETCH_FLOAT4(sB[writeIdx][OFFSET(0, tCol + col, BN)]);
            }
            // 写完之后, 需要更新writeIdx
            writeIdx ^= 1;
        }
        #pragma unroll
        for (uint row = 0; row < TM; ++row) {
            #pragma unroll
            for (uint col = 0; col < TN; ++col) {
                accum[row][col] += aFrag[(BK - 1) % 2][row] * bFrag[(BK - 1) % 2][col];
            }
        }
    } while (k < K);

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