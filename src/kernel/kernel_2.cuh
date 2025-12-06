#pragma once

#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <stdio.h>
#include <stdlib.h>

template<const int BLOCK_SIZE>
__global__ void mysgemm_v2(int M, int N, int K, float alpha, float *A, float *B, float beta, float *C) {
    const uint bRow = blockIdx.x;
    const uint bCol = blockIdx.y;

    const uint BM = BLOCK_SIZE;
    const uint BN = BLOCK_SIZE;
    const uint BK = BLOCK_SIZE;

    // 更新起始地址，定位当前block处理ABC矩阵得初始地址，简化实现
    A = &A[bRow * BM * K];
    B = &B[bCol * BN];
    C = &C[bRow * BM * N + bCol * BN];
    
    // 注意，因为对于矩阵乘法而言，读取A矩阵天然是按行进行的，从全局内存A矩阵符合memory coalesce；
    // 但是，对于读取B矩阵则不然，因此，为了读取B矩阵也是按行进行的，
    // 我们需要对线程索引进行重映射，使得相邻线程读取的是B矩阵的一行，这样从全局内存读取B也是memory coalesce。
    // 当前线程对应thread tile的左上角元素在block中的位置
    const uint tCol = threadIdx.x % BLOCK_SIZE;
    const uint tRow = threadIdx.x / BLOCK_SIZE;

    __shared__ float sA[BM * BK];
    __shared__ float sB[BK * BN];

    float tmp = 0.0;
    for (uint k = 0; k < K; k += BK) {
        // 协同从global memory读取tile，因为前面的简化，我们只需要关心局部的坐标即可
        sA[tRow * BK + tCol] = A[tRow * K + tCol]; // 这里需要注意对于原矩阵而言，不同行隔了K
        sB[tRow * BN + tCol] = B[tRow * N + tCol]; // 同上
        __syncthreads(); // 需要等待block所有线程都读取完成
        
        // 更新全局起始地址
        A += BK;
        B += BK * N;

        // 在shared memory的两个块上完成后续的计算
        for (uint bk = 0; bk < BK; ++bk) {
            tmp += sA[tRow * BK + bk] * sB[bk * BN + tCol];
        }
        __syncthreads(); // 这里需要等待所有的线程计算完成，再读取新的
    }
    C[tRow * N + tCol] = alpha * tmp + beta * C[tRow * N + tCol];
}