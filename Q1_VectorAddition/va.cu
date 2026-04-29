#include <iostream>
#include <vector>
#include <cmath>
#include <cuda_runtime.h>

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

// ==========================================================
// 1. Kernel 实现区域
// ==========================================================

// Version 0: 基础版本
__global__ void vector_add_v0(const float *A, const float *B, float *C, int N)
{
    int idx = blockDim.x * blockIdx.x + threadIdx.x;
    if (idx < N)
    {
        C[idx] = A[idx] + B[idx];
    }
}

// Version 1: 预留给后续优化的版本 (例如使用 float4 向量化访存)
__global__ void vector_add_v1(const float *A, const float *B, float *C, int N)
{
    int idx = blockDim.x * blockIdx.x + threadIdx.x;
    int step = blockDim.x * gridDim.x;
    for (int i = idx; i < N; i += step)
    {
        C[i] = A[i] + B[i];
    }
}
// Version 2: Float4 向量化访存优化
__global__ void vector_add_v2(const float *A, const float *B, float *C, int N)
{
    // 将一维线程索引作为 float4 数组的索引
    int idx = blockDim.x * blockIdx.x + threadIdx.x;
    int step = blockDim.x * gridDim.x;
    const float4 *a4 = (const float4 *)A;
    const float4 *b4 = (const float4 *)B;
    float4 *c4 = (float4 *)C;
    int N4 = N / 4;
    for (int i = idx; i < N4; i += step)
    {
        float4 at = a4[i];
        float4 bt = b4[i];
        float4 ct;
        ct.x = at.x + bt.x;
        ct.y = at.y + bt.y;
        ct.z = at.z + bt.z;
        ct.w = at.w + bt.w;
        c4[i] = ct;
    }
    int tail = 4 * N4;
    for (int i = tail + idx; i < N; i += step)
    {
        C[i] = A[i] + B[i];
    }
}
// ==========================================================
// 2. 调用与计时函数 (调度器)
// ==========================================================

/**
 * @brief 调度不同的 kernel 版本并返回执行时间（毫秒）
 * * @param version 选择的 kernel 版本号
 * @param A, B, C Device 端指针
 * @param N 数组长度
 * @return float 执行耗时 (ms)，如果版本不存在返回 -1.0
 */
float dispatch_and_time(int version, const float *d_A, const float *d_B, float *d_C, int N)
{
    int threadsPerBlock = 256;
    int blocksPerGrid = (N + threadsPerBlock - 1) / threadsPerBlock;

    // 创建 CUDA 事件用于计时
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    // 记录开始时间

    // 根据版本号分发
    switch (version)
    {
    case 0:
        CUDA_CHECK(cudaEventRecord(start));
        vector_add_v0<<<blocksPerGrid, threadsPerBlock>>>(d_A, d_B, d_C, N);
        CUDA_CHECK(cudaEventRecord(stop));
        break;
    case 1:
    {
        cudaDeviceProp prop;
        cudaGetDeviceProperties(&prop, 0);
        int numBlocks = prop.multiProcessorCount * 32; // 确保填满所有 SM 且有充足的隐藏延迟空间
        CUDA_CHECK(cudaEventRecord(start));
        vector_add_v1<<<numBlocks, threadsPerBlock>>>(d_A, d_B, d_C, N);
        CUDA_CHECK(cudaEventRecord(stop));
        break;
    }
    case 2:
    {
        cudaDeviceProp prop;
        cudaGetDeviceProperties(&prop, 0);
        int numBlocks = prop.multiProcessorCount * 32; // 确保填满所有 SM 且有充足的隐藏延迟空间
        CUDA_CHECK(cudaEventRecord(start));
        vector_add_v2<<<numBlocks, threadsPerBlock>>>(d_A, d_B, d_C, N);
        CUDA_CHECK(cudaEventRecord(stop));
        break;
    }
    default:
        std::cerr << "Error: Unknown version " << version << std::endl;
        return -1.0f;
    }

    // 记录结束时间

    // 等待 GPU 执行完毕（替代了 cudaDeviceSynchronize()）
    CUDA_CHECK(cudaEventSynchronize(stop));

    float milliseconds = 0;
    CUDA_CHECK(cudaEventElapsedTime(&milliseconds, start, stop));

    // 销毁事件
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));

    return milliseconds;
}

// ==========================================================
// 3. 精度验证函数
// ==========================================================
bool verify_result(const std::vector<float> &C, const std::vector<float> &ref)
{
    for (size_t i = 0; i < C.size(); ++i)
    {
        // 使用一个极小值容差来比对浮点数
        if (std::abs(C[i] - ref[i]) > 1e-5)
        {
            std::cout << "Mismatch at index " << i << ": GPU=" << C[i] << ", CPU=" << ref[i] << std::endl;
            return false;
        }
    }
    return true;
}

// ==========================================================
// 4. 主函数 (测试台)
// ==========================================================
int main()
{
    // 数据规模：通常取足够大的数才能看出优化效果，这里使用 32M 个元素
    const int N = (1 << 28) + 3;
    size_t bytes = N * sizeof(float);

    std::cout << "Vector Addition Benchmark" << std::endl;
    std::cout << "Array Size: " << N << " elements (" << bytes / 1024 / 1024 << " MB each)" << std::endl;
    std::cout << "---------------------------------------------------" << std::endl;

    // 分配 Host 内存
    std::vector<float> h_A(N), h_B(N), h_C(N), h_ref(N);

    // 初始化数据并计算 CPU 端的真值
    for (int i = 0; i < N; ++i)
    {
        h_A[i] = static_cast<float>(rand()) / RAND_MAX;
        h_B[i] = static_cast<float>(rand()) / RAND_MAX;
        h_ref[i] = h_A[i] + h_B[i];
    }

    // 分配 Device 内存
    float *d_A, *d_B, *d_C;
    CUDA_CHECK(cudaMalloc(&d_A, bytes));
    CUDA_CHECK(cudaMalloc(&d_B, bytes));
    CUDA_CHECK(cudaMalloc(&d_C, bytes));

    // 拷贝数据到 Device
    CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B.data(), bytes, cudaMemcpyHostToDevice));

    // 需要测试的版本数量
    int num_versions_to_test = 3;

    // 循环测试各个版本
    for (int v = 0; v < num_versions_to_test; ++v)
    {
        // 每次运行前清空结果数组，防止上一次的结果掩盖本次的错误
        CUDA_CHECK(cudaMemset(d_C, 0, bytes));

        // 预热 (Warmup): 防止第一次启动 GPU 上下文初始化的开销影响计时
        dispatch_and_time(v, d_A, d_B, d_C, N);

        // 实际计时运行
        float time_ms = dispatch_and_time(v, d_A, d_B, d_C, N);

        if (time_ms < 0)
            continue; // 版本不存在则跳过

        // 将结果拷回 Host
        CUDA_CHECK(cudaMemcpy(h_C.data(), d_C, bytes, cudaMemcpyDeviceToHost));

        // 验证正确性
        bool passed = verify_result(h_C, h_ref);

        // 输出报告
        std::cout << "Version " << v
                  << " | Status: " << (passed ? "\033[32mPASS\033[0m" : "\033[31mFAIL\033[0m")
                  << " | Time: " << time_ms << " ms"
                  << " | Bandwidth: " << 3.0 * bytes / (time_ms * 1e6) << " GB/s"
                  << std::endl;
    }

    // 释放资源
    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_C));

    return 0;
}