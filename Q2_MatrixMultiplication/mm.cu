#include <iostream>
#include <vector>
#include <cmath>
#include <cuda_runtime.h>
#include <stdio.h>
#include <cublas_v2.h>
#include <iomanip>

// nvcc mm.cu -lcublas -o mm
// 宏函数：用于检查 CUDA 运行时错误
#define CUDA_CHECK(call)                                                     \
    do                                                                       \
    {                                                                        \
        cudaError_t err = call;                                              \
        if (err != cudaSuccess)                                              \
        {                                                                    \
            std::cerr << "CUDA Error: " << cudaGetErrorString(err)           \
                      << " at " << __FILE__ << ":" << __LINE__ << std::endl; \
            exit(EXIT_FAILURE);                                              \
        }                                                                    \
    } while (0)
__device__ inline int get_index(int row, int col, int width)
{
    return row * width + col;
}
// ==========================================================
// 1. Kernel 实现区域
// ==========================================================
// 最糟糕的实现，因为同一个warp的线程在结果矩阵中按照列排序
// 这就导致了B局长第j列重复访问，同一个warp的线程访问A矩阵的同一列元素
// 无法合并访存 因此是最差实现
__global__ void matmul_v0(const float *A, const float *B, float *C, int M, int N, int K)
{
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    int col = blockIdx.y * blockDim.y + threadIdx.y;
    if (row < M && col < N)
    {
        float sum = 0.0f;
        for (int i = 0; i < K; i++)
        {
            sum += A[row * K + i] * B[i * N + col];
        }
        C[row * N + col] = sum;
    }
}

// warp线程换成在C中按行排列，对矩阵B的访存可以合并
__global__ void matmul_v1(const float *A, const float *B, float *C, int M, int N, int K)
{
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row < M && col < N)
    {
        float sum = 0.0f;
        for (int i = 0; i < K; i++)
        {
            sum += A[row * K + i] * B[i * N + col];
        }
        C[row * N + col] = sum;
    }
}

// tile分块，降低访存计算比
template <int TILE_WIDTH>
__global__ void matmul_v2(const float *A, const float *B, float *C, int M, int N, int K)
{
    // 声明共享内存：空间大小为一个 Tile
    __shared__ float ads[TILE_WIDTH * TILE_WIDTH];
    __shared__ float bds[TILE_WIDTH * TILE_WIDTH];

    int bx = blockIdx.x;
    int by = blockIdx.y;
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    // 确定当前线程负责的 C 矩阵坐标
    int row = by * TILE_WIDTH + ty;
    int col = bx * TILE_WIDTH + tx;

    float sum = 0.0f;

    // 循环次数 = K / TILE_WIDTH
    for (int ph = 0; ph < (K + TILE_WIDTH - 1) / TILE_WIDTH; ++ph)
    {
        if (row < M && tx + ph * TILE_WIDTH < K)
            ads[ty * blockDim.x + tx] = A[get_index(row, ph * blockDim.x + tx, K)];
        else
            ads[ty * blockDim.x + tx] = 0.0f;

        if (col < N && ty + ph * TILE_WIDTH < K)
            bds[ty * TILE_WIDTH + tx] = B[get_index(ph * blockDim.y + threadIdx.y, blockIdx.x * blockDim.x + threadIdx.x, N)];
        else
            bds[ty * TILE_WIDTH + tx] = 0.0f;
        __syncthreads();

        for (int k = 0; k < TILE_WIDTH; ++k)
        {
            sum += ads[ty * TILE_WIDTH + k] * bds[k * TILE_WIDTH + tx];
        }
        __syncthreads();
    }

    // 将结果写回全局显存
    if (row < M && col < N)
    {
        C[row * N + col] = sum;
    }
}

// 1d线程粗化，进一步降低访存计算比
// BM=32, BN=32 (Block的宽高), BK=32 (内循环步长), TN=4 (每个线程负责计算的元素个数)
template <int BM, int BN, int BK, int TN>
__global__ void matmul_v3_1d(const float *A, const float *B, float *C, int M, int N, int K)
{
    __shared__ float ads[BM * BK];
    __shared__ float bds[BK * BN];

    float accumulators[TN] = {0.0f}; // 每个线程负责计算 TN 个元素
    float b_frag[TN];
    float a_frag;

    for (int ph = 0; ph < (K + BK - 1) / BK; ph++)
    {
        int a_begin_row = BM * blockIdx.y;
        int a_begin_col = ph * BK;
        int tid = threadIdx.y * blockDim.x + threadIdx.x; // 1D 线程 ID
        for (int i = 0; i < BM * BK / (blockDim.x * blockDim.y); ++i)
        {
            int ads_row = (i * (blockDim.x * blockDim.y) + tid) / BK;
            int ads_col = (i * (blockDim.x * blockDim.y) + tid) % BK;
            if (a_begin_row + ads_row < M && a_begin_col + ads_col < K)
                ads[ads_row * BK + ads_col] = A[get_index(a_begin_row + ads_row, a_begin_col + ads_col, K)];
            else
                ads[ads_row * BK + ads_col] = 0.0f;
        }
        int b_begin_col = BN * blockIdx.x;
        int b_begin_row = ph * BK;
        for (int i = 0; i < BK * BN / (blockDim.x * blockDim.y); ++i)
        {
            int bds_row = (i * (blockDim.x * blockDim.y) + tid) / BN;
            int bds_col = (i * (blockDim.x * blockDim.y) + tid) % BN;
            if (b_begin_col + bds_col < N && b_begin_row + bds_row < K)
                bds[bds_row * BN + bds_col] = B[get_index(b_begin_row + bds_row, b_begin_col + bds_col, N)];
            else
                bds[bds_row * BN + bds_col] = 0.0f;
        }
        __syncthreads();
        int tx = threadIdx.x;
        int ty = threadIdx.y;
        for (int k = 0; k < BK; k++)
        {
            a_frag = ads[ty * BK + k];
            for (int bij = 0; bij < TN; bij++)
            {
                b_frag[bij] = bds[k * BN + tx * TN + bij];
            }
            for (int compute = 0; compute < TN; compute++)
            {
                accumulators[compute] += a_frag * b_frag[compute];
            }
        }
        __syncthreads();
    }

    int global_col = (blockDim.x * blockIdx.x + threadIdx.x) * TN;
    int global_row = blockDim.y * blockIdx.y + threadIdx.y;
    for (int compute = 0; compute < TN; compute++)
    {
        if (global_row < M && global_col < N)
            C[global_row * N + global_col + compute] = accumulators[compute];
    }
}


// V4: 2D 寄存器粗化
template <int BM, int BN, int BK, int TM, int TN>
__global__ void matmul_v4_2d(const float *A, const float *B, float *C, int M, int N, int K)
{
    int bx = blockIdx.x;
    int by = blockIdx.y;
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    __shared__ float ads[BM * BK];
    __shared__ float bds[BK * BN];
    float a_frag[TM];
    float b_frag[TN];
    float acc[TM * TN] = {0.0};

    for (int ph = 0; ph < ((K + BK - 1) / BK); ph++)
    {
        int a_begin_row = by * BM;
        int a_begin_col = ph * BK;
        for (int i = 0; i < (BM * BK) / (blockDim.x * blockDim.y); i++)
        {
            int idx_1d = i * (blockDim.x * blockDim.y) + blockDim.x * ty + tx;
            int ads_row = idx_1d / BK;
            int ads_col = idx_1d % BK;
            if (ads_row + a_begin_row < M && a_begin_col + ads_col < K)
                ads[ads_row * BK + ads_col] = A[get_index(ads_row + a_begin_row, a_begin_col + ads_col, K)];
            else
                ads[ads_row * BK + ads_col] = 0.0f;
        }
        int b_begin_row = ph * BK;
        int b_begin_col = bx * BN;
        for (int i = 0; i < (BN * BK) / (blockDim.x * blockDim.y); i++)
        {
            int idx_1d = i * (blockDim.x * blockDim.y) + blockDim.x * ty + tx;
            int bds_row = idx_1d / BN;
            int bds_col = idx_1d % BN;
            if (bds_row + b_begin_row < K && bds_col + b_begin_col < N)
                bds[bds_row * BN + bds_col] = B[get_index(bds_row + b_begin_row, bds_col + b_begin_col, N)];
            else
                bds[bds_row * BN + bds_col] = 0.0f;
        }
        __syncthreads();

        for (int p = 0; p < BK; p++)
        {
            int ads_col = p;
            for (int i = 0; i < TM; i++)
            {
                int ads_row = i + ty * TM;
                a_frag[i] = ads[get_index(ads_row, ads_col, BK)];
            }
            int bds_row = p;
            for (int i = 0; i < TN; i++)
            {
                int bds_col = i + tx * TN;
                b_frag[i] = bds[get_index(bds_row, bds_col, BN)];
            }
            for (int i = 0; i < TM; i++)
            {
                float a = a_frag[i];
                for (int j = 0; j < TN; j++)
                {
                    int index = i * TN + j;
                    acc[index] += a * b_frag[j];
                }
            }
        }
        __syncthreads();
    }
    for (int i = 0; i < TM; i++)
    {
        int c_row = blockIdx.y * TM * blockDim.y + threadIdx.y * TM + i;
        for (int j = 0; j < TN; j++)
        {
            int c_col = blockIdx.x * blockDim.x * TN + threadIdx.x * TN + j;
            if (c_row < M && c_col < N)
                C[c_row * N + c_col] = acc[i * TN + j];
        }
    }
}
// ==========================================================
// 2. 调度与计时函数
// ==========================================================

float dispatch_and_time(int version, const float *d_A, const float *d_B, float *d_C, int M, int N, int K)
{

    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    switch (version)
    {
    case 0:
    {
        dim3 threadsPerBlock(32, 32);
        dim3 blocksPerGrid((N + threadsPerBlock.x - 1) / threadsPerBlock.x,
                           (M + threadsPerBlock.y - 1) / threadsPerBlock.y);
        CUDA_CHECK(cudaEventRecord(start));
        matmul_v0<<<blocksPerGrid, threadsPerBlock>>>(d_A, d_B, d_C, M, N, K);
        CUDA_CHECK(cudaEventRecord(stop));
        break;
    }

    case 1:
    {
        dim3 threadsPerBlock(32, 32);
        dim3 blocksPerGrid((N + threadsPerBlock.x - 1) / threadsPerBlock.x,
                           (M + threadsPerBlock.y - 1) / threadsPerBlock.y);
        CUDA_CHECK(cudaEventRecord(start));
        matmul_v1<<<blocksPerGrid, threadsPerBlock>>>(d_A, d_B, d_C, M, N, K);
        CUDA_CHECK(cudaEventRecord(stop));
        break;
    }

    case 2:
    {
        dim3 threadsPerBlock(32, 32);
        dim3 blocksPerGrid((N + threadsPerBlock.x - 1) / threadsPerBlock.x,
                           (M + threadsPerBlock.y - 1) / threadsPerBlock.y);
        CUDA_CHECK(cudaEventRecord(start));
        matmul_v2<32><<<blocksPerGrid, threadsPerBlock>>>(d_A, d_B, d_C, M, N, K);
        CUDA_CHECK(cudaEventRecord(stop));
        break;
    }

    case 3:
    {
        const int BM = 32;
        const int BN = 32;
        const int BK = 64;
        const int TN = 4;
        dim3 threadsPerBlock(BN / TN, BM); // (32/4, 32) = (8, 32)
        dim3 blocksPerGrid((N + BN - 1) / BN, (M + BM - 1) / BM);
        CUDA_CHECK(cudaEventRecord(start));
        matmul_v3_1d<BM, BN, BK, TN><<<blocksPerGrid, threadsPerBlock>>>(d_A, d_B, d_C, M, N, K);
        CUDA_CHECK(cudaEventRecord(stop));
        break;
    }
    case 4:
    {
        const int BM = 32;
        const int BN = 32;
        const int BK = 32;
        const int TM = 4;
        const int TN = 4;

        dim3 threadsPerBlock(BN / TN, BM / TM);
        dim3 blocksPerGrid((N + BN - 1) / BN, (M + BM - 1) / BM);

        CUDA_CHECK(cudaEventRecord(start));
        matmul_v4_2d<BM, BN, BK, TM, TN><<<blocksPerGrid, threadsPerBlock>>>(d_A, d_B, d_C, M, N, K);
        CUDA_CHECK(cudaEventRecord(stop));
        break;
    }
    case 5: // cuBLAS implementation
    {
        cublasHandle_t handle;
        cublasStatus_t stat = cublasCreate(&handle);
        if (stat != CUBLAS_STATUS_SUCCESS)
        {
            std::cerr << "cuBLAS initialization failed!" << std::endl;
            return -1.0f;
        }

        const float alpha = 1.0f;
        const float beta = 0.0f;

        CUDA_CHECK(cudaEventRecord(start));
        // cuBLAS uses column-major, so we compute: C = B^T * A^T = (A * B)^T
        // Then interpret the result as row-major C
        stat = cublasSgemm(handle,
                           CUBLAS_OP_N, CUBLAS_OP_N,
                           N, M, K,
                           &alpha,
                           d_B, N, // B is K x N, treat as N x K in column-major
                           d_A, K, // A is M x K, treat as K x M in column-major
                           &beta,
                           d_C, N); // C is M x N, treat as N x M in column-major
        CUDA_CHECK(cudaEventRecord(stop));

        if (stat != CUBLAS_STATUS_SUCCESS)
        {
            std::cerr << "cuBLAS Sgemm failed!" << std::endl;
            cublasDestroy(handle);
            return -1.0f;
        }

        cublasDestroy(handle);
        break;
    }

    default:
        return -1.0f;
    }

    CUDA_CHECK(cudaEventSynchronize(stop));
    float ms = 0;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    return ms;
}



int main()
{
    const int M = 1024, K = 512, N = 1024;
    // const int M = 64, K = 64, N = 64;
    size_t size_A = M * K * sizeof(float), size_B = K * N * sizeof(float), size_C = M * N * sizeof(float);

    std::cout << "Matrix Multiplication Benchmark (" << M << "x" << K << "x" << N << ")" << std::endl;
    std::cout << "============================================================" << std::endl;

    std::vector<float> h_A(M * K), h_B(K * N), h_C(M * N), h_ref(M * N);

    // 初始化与 CPU 计算
    for (int i = 0; i < M * K; ++i)
        h_A[i] = static_cast<float>(rand()) / RAND_MAX;
    for (int i = 0; i < K * N; ++i)
        h_B[i] = static_cast<float>(rand()) / RAND_MAX;

    // CPU 参考结果计算
    std::cout << "Computing CPU reference..." << std::endl;
    for (int i = 0; i < M; ++i)
    {
        for (int j = 0; j < N; ++j)
        {
            float sum = 0;
            for (int k = 0; k < K; ++k)
                sum += h_A[i * K + k] * h_B[k * N + j];
            h_ref[i * N + j] = sum;
        }
    }

    float *d_A, *d_B, *d_C;
    CUDA_CHECK(cudaMalloc(&d_A, size_A));
    CUDA_CHECK(cudaMalloc(&d_B, size_B));
    CUDA_CHECK(cudaMalloc(&d_C, size_C));
    CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), size_A, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B.data(), size_B, cudaMemcpyHostToDevice));


    int num_versions = 6;
    std::vector<std::string> version_names = {
        "v0 (Worst Mapping)",
        "v1 (Fixed Naive)",
        "v2 (Shared Memory Tiling)",
        "v3 (1D Blocking)",
        "v4 (2D Blocking)",
        "v5 (cuBLAS)"};

    float cublas_gflops = 0.0f; // Store cuBLAS performance for comparison

    for (int v = 0; v < num_versions; ++v)
    {
        // 1. 每次运行前清空结果，确保验证的真实性
        CUDA_CHECK(cudaMemset(d_C, 0, size_C));

        // 2. 预热 (Warmup)
        dispatch_and_time(v, d_A, d_B, d_C, M, N, K);

        // 3. 正式计时（多次运行取平均）
        const int num_runs = 10;
        float total_ms = 0.0f;
        for (int run = 0; run < num_runs; ++run)
        {
            CUDA_CHECK(cudaMemset(d_C, 0, size_C));
            total_ms += dispatch_and_time(v, d_A, d_B, d_C, M, N, K);
        }
        float avg_ms = total_ms / num_runs;

        // 4. 将结果拷回进行验证
        CUDA_CHECK(cudaMemcpy(h_C.data(), d_C, size_C, cudaMemcpyDeviceToHost));

        bool passed = true;
        float max_error = 0.0f;
        for (int i = 0; i < M * N; ++i)
        {
            float error = std::abs(h_C[i] - h_ref[i]);
            max_error = std::max(max_error, error);
            if (error > 1e-2)
            {
                passed = false;
            }
        }

        // 5. 计算指标并输出
        double gflops = (2.0 * M * N * K) / (avg_ms * 1e6);

        if (v == 4)
        {
            cublas_gflops = gflops; // Store cuBLAS performance
        }

        float efficiency = (cublas_gflops > 0) ? (gflops / cublas_gflops * 100.0f) : 0.0f;

        std::cout << std::left << std::setw(40) << version_names[v]
                  << " | Status: " << (passed ? "\033[32mPASS\033[0m" : "\033[31mFAIL\033[0m")
                  << " | Time: " << std::setw(8) << std::fixed << std::setprecision(3) << avg_ms << " ms"
                  << " | Perf: " << std::setw(8) << std::fixed << std::setprecision(2) << gflops << " GFLOPS";

        if (v < 4 && cublas_gflops > 0)
        {
            std::cout << " | Efficiency: " << std::setw(6) << std::fixed << std::setprecision(2) << efficiency << "%";
        }

        if (!passed)
        {
            std::cout << " | Max Error: " << max_error;
        }

        std::cout << std::endl;
    }

    std::cout << "============================================================" << std::endl;

    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_C));
    return 0;
}