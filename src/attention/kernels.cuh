// 手写 attention（FP32）。这个文件由你来写主体；attention_bench.cu 负责准备数据、和 CPU double 结果比对、计时。
//
// 形状（AttnShape）：
//   Q、O : [B][Hq][N][d]      K、V : [B][Hkv][N][d]      全部行优先、连续存储
//   GQA：Hq 个 Q 头共用 Hkv 个 K/V 头，Q 头 h 用第 h / (Hq/Hkv) 个 K/V 头。
//        SmolVLA 是 15 / 5：每 3 个 Q 头共用一组 K、V。Hq == Hkv 就是普通多头。
//   causal = true：第 i 行只看 j ≤ i，j > i 的分数当作 -inf（softmax 后是 0）。
//
// 每个 (b, h) 互相独立，计算三步：
//   S  = scale · Qh · Kᵀ      [N×d]·[d×N] = [N×N]，scale = 1/√d
//   P  = softmax(S)           按行，每行 N 个数
//   Oh = P · V                [N×N]·[N×d] = [N×d]
// 计算量 4·N²·d FLOP（两次 GEMM 各 2·N²·d）；causal 只算一半。
//
// 每一版写好后，把 launch 里的 return false 改成启动 kernel 并 return true。
#pragma once
#include <cuda_runtime.h>
#include <cmath>
#include "../gemm/kernels.cuh"      // launch_tiled、launch_reg（P·V 直接用）
#include "../softmax/kernels.cuh"   // launch_warp（n ≤ 1024）、launch_online（任意 n）

struct AttnShape {
    const char* name;
    int B, Hq, Hkv, N, d;
    bool causal;
    int group() const { return Hq / Hkv; }                    // 几个 Q 头共用一组 K/V
    float scale() const { return 1.0f / std::sqrt(float(d)); }
};

// ───────────── 第 1 版：朴素版，三步三个 kernel，S 存在显存里 ─────────────
// 像卷积一次处理一张图一样，这里一次处理一个 (b, h)，循环 B·Hq 次，每次三个 launch：
//   ① launch_gemm_nt：S = scale · Qh · Kᵀ
//   ② softmax：S 的 N 行各做一次（in-place，X 和 Y 都传 S 就行）
//   ③ launch_reg：Oh = P · V   （M = N，N = d，K = N）
// S 的工作区：N×N 个 float，所有 (b, h) 轮流用同一块。

// ① 的 kernel：C[i][j] = scale · Σ_k A[i][k] · Bt[j][k]      A: M×K，Bt: N×K，C: M×N
// 照着你的 gemm_tiled 写，只有搬 B 那一行不同：
//   gemm_tiled 里要的是 B[k][j]；这里没有 B，只有 Bt（就是 K 矩阵，N×d 行优先），
//   B[k][j] 就是 Bt[j][k]。想一想 Bs[i][j] 那一行要怎么改（手算第 ④ 题）。
// 写回 C 的时候乘 scale；causal 且列号 > 行号时写 -INFINITY。
template <int TILE>
__global__ void gemm_nt(const float* __restrict__ A, const float* __restrict__ Bt, float* __restrict__ C,
                        int M, int N, int K, float scale, bool causal) {
    int j = threadIdx.x + TILE * blockIdx.x;     // S 的列 = K 矩阵（Bt）的第几行
    int i = threadIdx.y + TILE * blockIdx.y;     // S 的行 = Q（A）的第几行
    // 越界线程不能提前 return：它们也要帮忙搬数据、也要走到 __syncthreads()
    int lanei = threadIdx.y;
    int lanej = threadIdx.x;
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE + 1];         // +1：读 Bs[lanej][m] 时相邻 lanej 相隔 17 个 float，落在不同 bank
    float sum = 0.0f;
    for (int k = 0; k < K; k += TILE) {
        As[lanei][lanej] = (i < M && k + lanej < K) ? A[i * K + k + lanej] : 0.0f;
        int row = blockIdx.x * TILE + lanei;     // Bs 第 lanei 行放 Bt 第 blockj·TILE + lanei 行（S 的列方向 → blockIdx.x）
        int col = k + lanej;
        Bs[lanei][lanej] = (row < N && col < K) ? Bt[row * K + col] : 0.0f;
        __syncthreads();                         // 搬完才能算
        #pragma unroll
        for (int m = 0; m < TILE; m++) {
            sum += As[lanei][m] * Bs[lanej][m];  // q_i · k_j：k_j 是 lanej 那个线程搬进来的行
        }
        __syncthreads();                         // 算完才能搬下一块
    }
    if (i < M && j < N) C[i * N + j] = (causal && j > i) ? -INFINITY : sum * scale;
}

inline bool launch_gemm_nt(const float* A, const float* Bt, float* C, int M, int N, int K,
                           float scale, bool causal, cudaStream_t s) {
    constexpr int TILE = 16;
    dim3 block(TILE, TILE);
    dim3 grid((N + TILE - 1) / TILE, (M + TILE - 1) / TILE);
    gemm_nt<TILE><<<grid, block, 0, s>>>(A, Bt, C, M, N, K, scale, causal);
    return true;
}

// S 的工作区：只增不减，第一次用到多大就申请多大（和卷积的 im2col_workspace 一样）
inline float* attn_workspace(size_t count) {
    static float* buf = nullptr;
    static size_t cap = 0;
    if (count > cap) {
        if (buf) cudaFree(buf);
        cudaMalloc(&buf, count * sizeof(float));
        cap = count;
    }
    return buf;
}

inline bool launch_attn_naive(const float* Q, const float* K, const float* V, float* O,
                              const AttnShape& sh, cudaStream_t s) {
    // TODO：
    //   float* S = attn_workspace(size_t(sh.N) * sh.N);
    //   for b, for h：
    //     kv = h / sh.group()
    //     Qh、Oh 的起点：第 (b·Hq + h) 个 N×d 块；Kh、Vh 的起点：第 (b·Hkv + kv) 个 N×d 块（偏移用 size_t）
    //     ① launch_gemm_nt(Qh, Kh, S, N, N, d, scale, causal, s)
    //     ② softmax：N ≤ 1024 用 launch_warp，否则 launch_online
    //     ③ launch_reg(S, Vh, Oh, N, d, N, s)
    const int N = sh.N, d = sh.d;
    float* S = attn_workspace(size_t(N) * N);
    const size_t blk = size_t(N) * d;            // 一个头占 N×d 个 float
    for (int b = 0; b < sh.B; ++b) {
        for (int h = 0; h < sh.Hq; ++h) {
            int kv = h / sh.group();             // GQA：每 group 个 Q 头共用一组 K/V
            const float* Qh = Q + (size_t(b) * sh.Hq + h) * blk;
            const float* Kh = K + (size_t(b) * sh.Hkv + kv) * blk;
            const float* Vh = V + (size_t(b) * sh.Hkv + kv) * blk;
            float* Oh = O + (size_t(b) * sh.Hq + h) * blk;
            launch_gemm_nt(Qh, Kh, S, N, N, d, sh.scale(), sh.causal, s);   // ① S = scale·Q·Kᵀ
            if (!launch_warp(S, S, N, N, s)) launch_online(S, S, N, N, s);  // ② 每行 softmax，原地
            launch_reg(S, Vh, Oh, N, d, N, s);                              // ③ O = P·V
        }
    }
    return true;
}

// ───────────── 第 2 版：FlashAttention v1，一个线程负责 Q 的一行 ─────────────
// grid  = (⌈N/BR⌉, B·Hq)：blockIdx.x 选 Q 的哪 BR 行（一条横带），blockIdx.y = b·Hq + h 选哪个头。
// block = BR 个线程：线程 t 负责第 qi = blockIdx.x·BR + t 个 query（S 的第 qi 行）。
// 每个线程在寄存器里维护自己这一行的 m、l、o[D]（o 是还没除以 l 的加权和 Õ）。
// 沿 K/V 每次走 BC 行（一块），一共 ⌈N/BC⌉ 步：
//   ① BR 个线程一起把 K、V 的这 BC 行搬进 Ks、Vs（越界的行填 0）→ __syncthreads()
//   ② 我这一行的 BC 个分数：s[j] = scale · (Qs 第 t 行 · Ks 第 j 行)
//      key 编号 kj = k0 + j：kj ≥ N（越界）或 causal 且 kj > qi 时 s[j] = -INFINITY
//   ③ online softmax 更新（和手算一样）：
//      m_new = max(m, max_j s[j])；alpha = exp(m − m_new)；p_j = exp(s[j] − m_new)
//      l = l·alpha + Σ_j p_j；  o[c] = o[c]·alpha + Σ_j p_j · Vs[j][c]；  m = m_new
//   ④ __syncthreads()：大家都算完，下一轮才能覆盖 Ks、Vs
// 最后：qi < N 的线程写 O 的第 qi 行 = o[c] / l。
// 说明：第 0 块里总有 kj = 0 ≤ qi，所以第 0 块之后 m 一定是实数，后面不会出现 -inf − (-inf)。
//
// shared memory 用动态的（d = 128 时超过 48 KB，launch 里申请），一维数组自己算下标：
//   Qs[r][c] → Qs[r * D + c]          按行存（申请了 BR·(D+1)，只用 BR·D）；读的时候相邻线程相隔 D → bank conflict，之后优化
//   Ks[j][c] → Ks[j * D + c]          所有线程同时读同一个地址 → 广播，不冲突
//   Vs[j][c] → Vs[j * D + c]
// D、BR、BC 都是编译期常量：o[D]、s[BC] 的下标循环要 #pragma unroll，才能留在寄存器里。
template <int D, int BR, int BC>
__global__ void flash_v1(const float* __restrict__ Q, const float* __restrict__ K, const float* __restrict__ V,
                         float* __restrict__ O, int N, int Hq, int Hkv, int group, float scale, bool causal) {
    extern __shared__ float smem[];
    float* Qs = smem;                    // [BR][D+1]
    float* Ks = Qs + BR * (D + 1);       // [BC][D]
    float* Vs = Ks + BC * D;             // [BC][D]

    const int t  = threadIdx.x;
    
    const int qi = blockIdx.x * BR + t;  // 我负责的 query 编号
    const int b  = blockIdx.y / Hq;
    const int h  = blockIdx.y % Hq;
    const float* Qh = Q + (size_t(b) * Hq  + h)         * N * D;
    const float* Kh = K + (size_t(b) * Hkv + h / group) * N * D;
    const float* Vh = V + (size_t(b) * Hkv + h / group) * N * D;
    float*       Oh = O + (size_t(b) * Hq  + h)         * N * D;

    // ⓪ 大家一起把 Q 的这 BR 行（显存里连续 BR·D 个数）原样搬进 Qs，和搬 K/V 一样：线程 t 搬第 t、t+BR、… 个
    //    搬完 Qs 按行存：线程 t 的 q 的第 d 维在 Qs[t*D + d]
    const int q0 = blockIdx.x * BR;      // 这条横带从 Q 的第几行开始
    for (int r = 0; r < D; ++r) {        // BR·D 个数 ÷ BR 个线程 = 每人 D 个
        int idx = t + r * BR;
        Qs[idx] = (q0 + idx / D < N) ? Qh[size_t(q0) * D + idx] : 0.0f;
    }
    // （这里不用单独同步：下面第一次读 Qs 之前，① 后面的 __syncthreads() 已经等过了）

    float m = -INFINITY, l = 0.0f;
    float o[D];
    #pragma unroll
    for (int c = 0; c < D; ++c) o[c] = 0.0f;
    int kend = causal ? min(N, q0 + BR) : N ;
    for (int k0 = 0; k0 < kend; k0 += BC) {
        // ① 一起搬这一块 K、V：BC·D 个数，每人 BC·D/BR 个；越界的行填 0
        
        for (int r = 0; r < BC * D / BR; ++r) {
            int idx = t + r * BR;
            bool ok = (k0 + idx / D < N);
            Ks[idx] = ok ? Kh[size_t(k0) * D + idx] : 0.0f;
            Vs[idx] = ok ? Vh[size_t(k0) * D + idx] : 0.0f;
        }
        __syncthreads();

        // ② 我这一行的 BC 个分数，存在寄存器 s[] 里；顺便求出这块的最大值
        float s[BC];
        float m_new = m;
        #pragma unroll
        for (int j = 0; j < BC; ++j) {
            float dot = 0.0f;
            #pragma unroll
            for (int d = 0; d < D; ++d) dot += Qs[t * D + d] * Ks[j * D + d];
            int kj = k0 + j;                                     // 这是第几个 key
            s[j] = (kj >= N || (causal && kj > qi)) ? -INFINITY : dot * scale;
            m_new = fmaxf(m_new, s[j]);
        }

        // ③ online softmax 更新（和手算一样）
        float alpha = expf(m - m_new);                           // 第一块时 m = -inf → alpha = 0，o、l 本来就是 0
        l *= alpha;
        #pragma unroll
        for (int j = 0; j < BC; ++j) {
            s[j] = expf(s[j] - m_new);                           // s 就地变成权重 p_j（被遮掉的 -inf → 0）
            l += s[j];
        }
        #pragma unroll
        for (int c = 0; c < D; ++c) {
            float acc = o[c] * alpha;
            #pragma unroll
            for (int j = 0; j < BC; ++j) acc += s[j] * Vs[j * D + c];
            o[c] = acc;
        }
        m = m_new;

        // ④ 大家都算完，下一轮才能覆盖 Ks、Vs
        __syncthreads();
    }

    // ⑤ 写回 O 的第 qi 行
    if (qi < N) {
        float inv = 1.0f / l;
        #pragma unroll
        for (int c = 0; c < D; ++c) Oh[size_t(qi) * D + c] = o[c] * inv;
    }
}

template <int D>
inline bool launch_flash_d(const float* Q, const float* K, const float* V, float* O,
                           const AttnShape& sh, cudaStream_t s) {
    constexpr int BR = 64, BC = 32;
    const size_t smem = (BR * (D + 1) + 2 * BC * D) * sizeof(float);   // d=64: 33 KB，d=128: 66 KB
    auto kern = flash_v1<D, BR, BC>;
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, int(smem));  // 允许超过 48 KB
    dim3 grid((sh.N + BR - 1) / BR, sh.B * sh.Hq);
    kern<<<grid, BR, smem, s>>>(Q, K, V, O, sh.N, sh.Hq, sh.Hkv, sh.group(), sh.scale(), sh.causal);
    return true;
}

inline bool launch_attn_flash(const float* Q, const float* K, const float* V, float* O,
                              const AttnShape& sh, cudaStream_t s) {
    switch (sh.d) {   // D 要是编译期常量，所以按 d 分别实例化
        case 32:  return launch_flash_d<32>(Q, K, V, O, sh, s);
        case 64:  return launch_flash_d<64>(Q, K, V, O, sh, s);
        case 128: return launch_flash_d<128>(Q, K, V, O, sh, s);
        default:  return false;
    }
}
