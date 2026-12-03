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

// ───────────── 第 3 版：FA2 第 1 步，每个线程算一个小块（寄存器分块，同 gemm_reg）─────────────
// 为什么改：ncu 显示 v1 在 d=64 时一半的等待在读 shared（一个线程一行，读进来的 k、v 只用一次），
//          d=128 时一半在等取指令（全展开 32×128 的循环，代码约 202 KB），每个 SM 只有 4 个 warp。
// 思路：每个 K 块其实是两个小 GEMM：
//   S_块 = Q_块·K_块ᵀ   [BR×D]·[D×BC] → [BR×BC]
//   O_块 += P_块·V_块   [BR×BC]·[BC×D] → [BR×D]
// 像 gemm_reg 一样让每个线程算一个小块（外积），读进来的一个数给好几个乘加用。
//
// block = 128 个线程，排成 16×8：ty = tid / 8（0..15），tx = tid % 8（0..7）。
// 线程 (ty, tx) 负责（跨步分配，同你的 interleaved gemm_reg，读 shared 不冲突）：
//   行：      ty + 16·i       i  = 0..RM-1（RM = 4）
//   S 的列：  tx + 8·jj       jj = 0..RN-1（RN = 4，key 编号 = k0 + 这一列）
//   O 的列：  tx + 8·c        c  = 0..RD-1（RD = D/8：d=64 时 8，d=128 时 16）
// 同一行的 8 个线程（同一个 ty，tx = 0..7）是 warp 里相邻的 8 条 lane → 求行最大值/行和用 shuffle xor 4、2、1。
//
// shared（动态）：
//   Qs [BR][D+1]   按行存，每行多 1 个空位 → 4 个 ty 读相邻 4 行时 bank 错开
//   Ks [BC][D+1]   同上，8 个 tx 读相邻 8 行
//   Vs [BC][D]     读 Vs[j][tx+8c]：8 个 tx 读相邻地址，不冲突
//   Ps [BR][BC+1]  ④ 写进来、⑤ 读出来；每行多 1 个空位
//   大小：d=64 约 41.6 KB，d=128 约 74.4 KB
//
// 每个 K 块：
//   ① 一起搬 K、V 块 → 同步
//   ② s[RM][RN]：沿 d 做外积累加，乘 scale，越界 / causal 设 -inf
//   ③ 每行 i：自己 RN 个里的最大值 → shuffle → m_new；alpha；s 变成 p；自己 RN 个的和 → shuffle → l；o *= alpha
//   ④ p 写进 Ps → 同步
//   ⑤ o[RM][RD] += P·V：沿 j 做外积累加
//   ⑥ 同步（下一轮才能覆盖 Ks、Vs、Ps）
// 最后写回 O = o / l。
template <int D, int BR, int BC>
__global__ void flash_v2(const float* __restrict__ Q, const float* __restrict__ K, const float* __restrict__ V,
                         float* __restrict__ O, int N, int Hq, int Hkv, int group, float scale, bool causal) {
    constexpr int NT = 128, TY = 16, TX = 8;
    constexpr int RM = BR / TY;     // 每个线程几行 = 4
    constexpr int RN = BC / TX;     // S 里每个线程几列 = 4
    constexpr int RD = D / TX;      // O 里每个线程几列 = 8（d=64）/ 16（d=128）
    extern __shared__ float smem[];
    float* Qs = smem;               // [BR][D+1]
    float* Ks = Qs + BR * (D + 1);  // [BC][D+1]
    float* Vs = Ks + BC * (D + 1);  // [BC][D]
    float* Ps = Vs + BC * D;        // [BR][BC+1]

    const int tid = threadIdx.x;
    const int ty  = tid / TX;       // 0..15
    const int tx  = tid % TX;       // 0..7
    const int b   = blockIdx.y / Hq;
    const int h   = blockIdx.y % Hq;
    const int q0  = blockIdx.x * BR;
    const float* Qh = Q + (size_t(b) * Hq  + h)         * N * D;
    const float* Kh = K + (size_t(b) * Hkv + h / group) * N * D;
    const float* Vh = V + (size_t(b) * Hkv + h / group) * N * D;
    float*       Oh = O + (size_t(b) * Hq  + h)         * N * D;

    // ⓪ 搬 Q 块。BR·D 个数，每人 BR·D/NT 个：idx = tid + r·NT（r = 0 .. BR*D/NT - 1）
    //    行 = idx / D，列 = idx % D → Qs[行*(D+1) + 列]；q0 + 行 ≥ N 时填 0
    //    （读显存：Q 块在显存里是连续的 BR·D 个数，从 q0·D 开始；相邻线程读相邻地址，合并访问）
    for (int r = 0; r < BR * D / NT; r++) {
        int idx = tid + r * NT;
        int row = idx / D;
        int col = idx % D;
        Qs[row * (D + 1) + col] = (q0 + row < N) ? Qh[size_t(q0) * D + idx] : 0.0f;
    }

    // 每个线程自己 RM 行的统计量和输出小块，都在寄存器里
    float m[RM], l[RM];
    float o[RM][RD];
    #pragma unroll
    for (int i = 0; i < RM; ++i) {
        m[i] = -INFINITY;
        l[i] = 0.0f;
        #pragma unroll
        for (int c = 0; c < RD; ++c) o[i][c] = 0.0f;
    }

    const int kend = causal ? min(N, q0 + BR) : N;
    for (int k0 = 0; k0 < kend; k0 += BC) {
        // ① 搬 K、V 块。BC·D 个数，每人 BC·D/NT 个：idx = tid + r·NT
        //    行 = idx / D，列 = idx % D；k0 + 行 ≥ N 时填 0；Ks[行*(D+1) + 列]、Vs[行*D + 列]
        for (int r = 0; r < BC * D / NT; ++r) {
            int idx = tid + r * NT;
            int row = idx / D;
            int col = idx % D;
            bool ok = (k0 + row < N);
            Ks[row * (D + 1) + col] = ok ? Kh[size_t(k0) * D + idx] : 0.0f;
            Vs[row * D + col]       = ok ? Vh[size_t(k0) * D + idx] : 0.0f;
        }
        __syncthreads();

        // ② S 的 RM×RN 小块：沿 d 做外积累加（读 RM+RN 个，做 RM×RN 次乘加）
        float s[RM][RN];
        #pragma unroll
        for (int i = 0; i < RM; ++i)
            #pragma unroll
            for (int jj = 0; jj < RN; ++jj) s[i][jj] = 0.0f;
        #pragma unroll 8
        for (int d = 0; d < D; ++d) {
            float qv[RM], kv[RN];
            #pragma unroll
            for (int i = 0; i < RM; ++i) qv[i] = Qs[(ty + TY * i) * (D + 1) + d];
            #pragma unroll
            for (int jj = 0; jj < RN; ++jj) kv[jj] = Ks[(tx + TX * jj) * (D + 1) + d];
            #pragma unroll
            for (int i = 0; i < RM; ++i)
                #pragma unroll
                for (int jj = 0; jj < RN; ++jj) s[i][jj] += qv[i] * kv[jj];
        }
        //    块内编号 → 全局编号，做越界和 causal 遮挡
        #pragma unroll
        for (int i = 0; i < RM; ++i) {
            int query = q0 + ty + TY * i;
            #pragma unroll
            for (int jj = 0; jj < RN; ++jj) {
                int key = k0 + tx + TX * jj;
                s[i][jj] = (key >= N || (causal && key > query)) ? -INFINITY : s[i][jj] * scale;
            }
        }

        // ③ 对每行 i 做 online 更新（同一行的 8 个线程是相邻 8 条 lane，shuffle 之后 m、l 完全一样）
        #pragma unroll
        for (int i = 0; i < RM; ++i) {
            float mx = s[i][0];
            #pragma unroll
            for (int jj = 1; jj < RN; ++jj) mx = fmaxf(mx, s[i][jj]);
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 4));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 2));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 1));
            float m_new = fmaxf(m[i], mx);            // 第 0 块里一定有 key 0 可见，所以 m_new 是实数
            float alpha = expf(m[i] - m_new);         // 第一块时 m = -inf → alpha = 0
            float sum = 0.0f;
            #pragma unroll
            for (int jj = 0; jj < RN; ++jj) {
                s[i][jj] = expf(s[i][jj] - m_new);    // s 就地变成 p（被遮掉的 -inf → 0）
                sum += s[i][jj];
            }
            sum += __shfl_xor_sync(0xffffffff, sum, 4);
            sum += __shfl_xor_sync(0xffffffff, sum, 2);
            sum += __shfl_xor_sync(0xffffffff, sum, 1);
            l[i] = l[i] * alpha + sum;
            #pragma unroll
            for (int c = 0; c < RD; ++c) o[i][c] *= alpha;
            m[i] = m_new;
        }

        // ④ 自己的 RM×RN 个 p 写进 Ps（拼成整块 BR×BC）
        #pragma unroll
        for (int i = 0; i < RM; ++i)
            #pragma unroll
            for (int jj = 0; jj < RN; ++jj) Ps[(ty + TY * i) * (BC + 1) + tx + TX * jj] = s[i][jj];
        __syncthreads();

        // ⑤ O 的 RM×RD 小块 += P·V：沿 j 做外积累加（读 RM+RD 个，做 RM×RD 次乘加）
        #pragma unroll 4
        for (int j = 0; j < BC; ++j) {
            float pv[RM], vv[RD];
            #pragma unroll
            for (int i = 0; i < RM; ++i) pv[i] = Ps[(ty + TY * i) * (BC + 1) + j];
            #pragma unroll
            for (int c = 0; c < RD; ++c) vv[c] = Vs[j * D + tx + TX * c];
            #pragma unroll
            for (int i = 0; i < RM; ++i)
                #pragma unroll
                for (int c = 0; c < RD; ++c) o[i][c] += pv[i] * vv[c];
        }

        // ⑥ 大家都用完 Ks、Vs、Ps，下一轮才能覆盖
        __syncthreads();
    }

    // ⑦ 写回。行 = q0 + ty + TY*i < N 时：Oh[行*D + tx + TX*c] = o[i][c] / l[i]
    #pragma unroll
    for (int i = 0; i < RM; ++i) {
        int row = q0 + ty + TY * i;
        if (row < N) {
            float inv = 1.0f / l[i];
            #pragma unroll
            for (int c = 0; c < RD; ++c) Oh[size_t(row) * D + tx + TX * c] = o[i][c] * inv;
        }
    }
}

template <int D>
inline bool launch_flash2_d(const float* Q, const float* K, const float* V, float* O,
                            const AttnShape& sh, cudaStream_t s) {
    constexpr int BR = 64, BC = 32, NT = 128;
    const size_t smem = (BR * (D + 1) + BC * (D + 1) + BC * D + BR * (BC + 1)) * sizeof(float);
    auto kern = flash_v2<D, BR, BC>;
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, int(smem));
    dim3 grid((sh.N + BR - 1) / BR, sh.B * sh.Hq);
    kern<<<grid, NT, smem, s>>>(Q, K, V, O, sh.N, sh.Hq, sh.Hkv, sh.group(), sh.scale(), sh.causal);
    return true;
}

inline bool launch_attn_flash2(const float* Q, const float* K, const float* V, float* O,
                               const AttnShape& sh, cudaStream_t s) {
    switch (sh.d) {
        case 32:  return launch_flash2_d<32>(Q, K, V, O, sh, s);
        case 64:  return launch_flash2_d<64>(Q, K, V, O, sh, s);
        case 128: return launch_flash2_d<128>(Q, K, V, O, sh, s);
        default:  return false;
    }
}

// ───────────── 第 4 版：FA2 第 2 步，float4 读 shared ─────────────
// 为什么改：ncu（llm1k）显示 v2 的调度器忙了（Compute 46% → 66%），但读 shared 变成一次读 1 个数（LDS.32），
//          LDS 指令 17.0M → 29.4M，每条 FFMA 配 0.42 条 LDS，有用指令占比 67% → 52%。
// 改法（同 gemm_reg 的 float4 版）：让每个线程要的 4 个数在 shared 里挨着，一条 LDS.128 读 4 个。
//   - 线程 (ty, tx) 改成负责连续的块：行 4·ty .. 4·ty+3，S 的 key 4·tx .. 4·tx+3，
//     O 的列分 G = RD/4 组，第 g 组是 32·g + 4·tx .. +3
//   - Q、K 转置存：QsT[d][BR+4]、KsT[d][BC+4] → 固定 d 时，自己的 4 行 / 4 个 key 挨着
//   - P 转置存：PsT[j][BR+4] → 固定 j 时，自己的 4 行挨着
//   - V 不变：Vs[j][D]，自己那组 4 列本来就挨着
//   一个 warp 里：4 个 ty 读相邻的 4 个 float4，8 个 tx 读相邻的 8 个 float4，其余是广播 → 读不冲突。
//   +4 的空位：让每行起点仍然 16 字节对齐（float4 要求），同时错开 bank。
//   代价：转置写 QsT、KsT 时，相邻线程写的地址相隔一整行 → 写有冲突；但写的次数远少于读。
template <int D, int BR, int BC>
__global__ void flash_v3(const float* __restrict__ Q, const float* __restrict__ K, const float* __restrict__ V,
                         float* __restrict__ O, int N, int Hq, int Hkv, int group, float scale, bool causal) {
    constexpr int NT = 128, TY = 16, TX = 8;
    constexpr int RM = BR / TY;     // 每个线程几行 = 4
    constexpr int RN = BC / TX;     // S 里每个线程几个 key = 4
    constexpr int RD = D / TX;      // O 里每个线程几列 = 4 / 8 / 16
    constexpr int G  = RD / 4;      // O 的列分几组 float4
    constexpr int QP = BR + 4;      // QsT、PsT 每行的长度
    constexpr int KP = BC + 4;      // KsT 每行的长度
    static_assert(RM == 4 && RN == 4 && RD % 4 == 0, "flash_v3 assumes 4x4 S tile and RD multiple of 4");
    extern __shared__ float4 smem4[];                 // 用 float4 声明，保证 16 字节对齐
    float* smem = reinterpret_cast<float*>(smem4);
    float* QsT = smem;              // [D][BR+4]
    float* KsT = QsT + D * QP;      // [D][BC+4]
    float* Vs  = KsT + D * KP;      // [BC][D]
    float* PsT = Vs + BC * D;       // [BC][BR+4]

    const int tid = threadIdx.x;
    const int ty  = tid / TX;       // 0..15 → 行 4ty..4ty+3
    const int tx  = tid % TX;       // 0..7  → key 4tx..4tx+3，O 列 32g+4tx..+3
    const int b   = blockIdx.y / Hq;
    const int h   = blockIdx.y % Hq;
    const int q0  = blockIdx.x * BR;
    const float* Qh = Q + (size_t(b) * Hq  + h)         * N * D;
    const float* Kh = K + (size_t(b) * Hkv + h / group) * N * D;
    const float* Vh = V + (size_t(b) * Hkv + h / group) * N * D;
    float*       Oh = O + (size_t(b) * Hq  + h)         * N * D;

    // ⓪ 搬 Q 块，转置存：Q 的 (行, 列) → QsT[列][行]
    for (int r = 0; r < BR * D / NT; ++r) {
        int idx = tid + r * NT;
        int row = idx / D, col = idx % D;
        QsT[col * QP + row] = (q0 + row < N) ? Qh[size_t(q0) * D + idx] : 0.0f;
    }

    float m[RM], l[RM];
    float o[RM][RD];                // o[i][4g+e] ↔ O 的第 4ty+i 行、第 32g+4tx+e 列
    #pragma unroll
    for (int i = 0; i < RM; ++i) {
        m[i] = -INFINITY;
        l[i] = 0.0f;
        #pragma unroll
        for (int c = 0; c < RD; ++c) o[i][c] = 0.0f;
    }

    const int kend = causal ? min(N, q0 + BR) : N;
    for (int k0 = 0; k0 < kend; k0 += BC) {
        // ① 搬 K（转置存到 KsT[列][key]）和 V（原样存到 Vs[key][列]）；越界填 0
        for (int r = 0; r < BC * D / NT; ++r) {
            int idx = tid + r * NT;
            int row = idx / D, col = idx % D;
            bool ok = (k0 + row < N);
            KsT[col * KP + row] = ok ? Kh[size_t(k0) * D + idx] : 0.0f;
            Vs[row * D + col]   = ok ? Vh[size_t(k0) * D + idx] : 0.0f;
        }
        __syncthreads();

        // ② S 的 4×4：每个 d 读 1 个 float4 的 q + 1 个 float4 的 k，做 16 次乘加
        float s[RM][RN];
        #pragma unroll
        for (int i = 0; i < RM; ++i)
            #pragma unroll
            for (int jj = 0; jj < RN; ++jj) s[i][jj] = 0.0f;
        #pragma unroll 8
        for (int d = 0; d < D; ++d) {
            float4 qa = *reinterpret_cast<const float4*>(&QsT[d * QP + 4 * ty]);
            float4 ka = *reinterpret_cast<const float4*>(&KsT[d * KP + 4 * tx]);
            float qv[4] = {qa.x, qa.y, qa.z, qa.w};
            float kv[4] = {ka.x, ka.y, ka.z, ka.w};
            #pragma unroll
            for (int i = 0; i < RM; ++i)
                #pragma unroll
                for (int jj = 0; jj < RN; ++jj) s[i][jj] += qv[i] * kv[jj];
        }
        #pragma unroll
        for (int i = 0; i < RM; ++i) {
            int query = q0 + 4 * ty + i;
            #pragma unroll
            for (int jj = 0; jj < RN; ++jj) {
                int key = k0 + 4 * tx + jj;
                s[i][jj] = (key >= N || (causal && key > query)) ? -INFINITY : s[i][jj] * scale;
            }
        }

        // ③ online 更新：同一行的 8 个线程（同一个 ty）是相邻 8 条 lane，shuffle xor 4、2、1
        #pragma unroll
        for (int i = 0; i < RM; ++i) {
            float mx = fmaxf(fmaxf(s[i][0], s[i][1]), fmaxf(s[i][2], s[i][3]));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 4));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 2));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 1));
            float m_new = fmaxf(m[i], mx);
            float alpha = expf(m[i] - m_new);
            float sum = 0.0f;
            #pragma unroll
            for (int jj = 0; jj < RN; ++jj) {
                s[i][jj] = expf(s[i][jj] - m_new);
                sum += s[i][jj];
            }
            sum += __shfl_xor_sync(0xffffffff, sum, 4);
            sum += __shfl_xor_sync(0xffffffff, sum, 2);
            sum += __shfl_xor_sync(0xffffffff, sum, 1);
            l[i] = l[i] * alpha + sum;
            #pragma unroll
            for (int c = 0; c < RD; ++c) o[i][c] *= alpha;
            m[i] = m_new;
        }

        // ④ p 转置写进 PsT[key][行]：每个 key 一次写 4 行（一个 float4）
        #pragma unroll
        for (int jj = 0; jj < RN; ++jj)
            *reinterpret_cast<float4*>(&PsT[(4 * tx + jj) * QP + 4 * ty]) =
                make_float4(s[0][jj], s[1][jj], s[2][jj], s[3][jj]);
        __syncthreads();

        // ⑤ O 的 4×RD += P·V：每个 j 读 1 个 float4 的 p + G 个 float4 的 v
        #pragma unroll 4
        for (int j = 0; j < BC; ++j) {
            float4 pa = *reinterpret_cast<const float4*>(&PsT[j * QP + 4 * ty]);
            float pv[4] = {pa.x, pa.y, pa.z, pa.w};
            float vv[RD];
            #pragma unroll
            for (int g = 0; g < G; ++g) {
                float4 va = *reinterpret_cast<const float4*>(&Vs[j * D + 32 * g + 4 * tx]);
                vv[4 * g] = va.x; vv[4 * g + 1] = va.y; vv[4 * g + 2] = va.z; vv[4 * g + 3] = va.w;
            }
            #pragma unroll
            for (int i = 0; i < RM; ++i)
                #pragma unroll
                for (int c = 0; c < RD; ++c) o[i][c] += pv[i] * vv[c];
        }
        __syncthreads();
    }

    // ⑦ 写回：每组 4 列一次写一个 float4（8 个 tx 写相邻 128 字节，合并访问）
    #pragma unroll
    for (int i = 0; i < RM; ++i) {
        int row = q0 + 4 * ty + i;
        if (row < N) {
            float inv = 1.0f / l[i];
            #pragma unroll
            for (int g = 0; g < G; ++g)
                *reinterpret_cast<float4*>(&Oh[size_t(row) * D + 32 * g + 4 * tx]) =
                    make_float4(o[i][4 * g] * inv, o[i][4 * g + 1] * inv, o[i][4 * g + 2] * inv, o[i][4 * g + 3] * inv);
        }
    }
}

template <int D>
inline bool launch_flash3_d(const float* Q, const float* K, const float* V, float* O,
                            const AttnShape& sh, cudaStream_t s) {
    constexpr int BR = 64, BC = 32, NT = 128;
    const size_t smem = (D * (BR + 4) + D * (BC + 4) + BC * D + BC * (BR + 4)) * sizeof(float);  // d=64: 43.5 KB
    auto kern = flash_v3<D, BR, BC>;
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, int(smem));
    dim3 grid((sh.N + BR - 1) / BR, sh.B * sh.Hq);
    kern<<<grid, NT, smem, s>>>(Q, K, V, O, sh.N, sh.Hq, sh.Hkv, sh.group(), sh.scale(), sh.causal);
    return true;
}

inline bool launch_attn_flash3(const float* Q, const float* K, const float* V, float* O,
                               const AttnShape& sh, cudaStream_t s) {
    switch (sh.d) {
        case 32:  return launch_flash3_d<32>(Q, K, V, O, sh, s);
        case 64:  return launch_flash3_d<64>(Q, K, V, O, sh, s);
        case 128: return launch_flash3_d<128>(Q, K, V, O, sh, s);
        default:  return false;
    }
}

// ============================================================================
// flash_v4：在 v3 基础上，K/V 的"搬运"和"计算"重叠（double buffering）
// ----------------------------------------------------------------------------
// v3 每个 K tile 的流程是串行的：
//     ① 从全局内存搬 K/V → sync → ②③④⑤ 计算 → sync → 下一个 tile 的 ①……
// ① 期间 warp 在等全局内存（ncu 的 long_scoreboard），算力闲着。
// 想法：算第 t 块的时候，第 t+1 块已经在路上了。
//
// 两种做法，各写一个 kernel，实测对比：
//   flash_v4  (cp.async)  ：两份 KsT/Vs（buf0、buf1）。cp.async 让硬件把全局内存直接拷进 shared，
//                           发出后线程不用等，继续算；之后用 wait_group 等它到齐。
//                           代价：shared 多一份 K/V（d=64：43.5 → 60 KB，每 SM 3 → 2 个 block）。
//   flash_v4r (寄存器预取)：只有一份 KsT/Vs。算第 t 块之前，先把第 t+1 块读进寄存器（发出 LDG 不等），
//                           算完第 t 块、sync 之后再把寄存器写进 shared。
//                           代价：每个线程多 BC*D/128 个寄存器（d=64 多 32 个），shared 不变。
// 两个 kernel 的计算部分（②③④⑤）和 v3 完全一样，抽成 fa3_tile。
// ============================================================================

// ②③④⑤：用 shared 里的 QsT、KsT、Vs 算一个 K tile，更新 m、l、o。末尾不 sync（由调用者负责）。
template <int D, int BR, int BC>
__device__ __forceinline__ void fa3_tile(const float* QsT, const float* KsT, const float* Vs, float* PsT,
                                         float (&m)[4], float (&l)[4], float (&o)[4][D / 8],
                                         int q0, int k0, int N, float scale, bool causal, int ty, int tx) {
    constexpr int RM = 4, RN = 4, RD = D / 8, G = RD / 4;
    constexpr int QP = BR + 4, KP = BC + 4;

    float s[RM][RN];
    #pragma unroll
    for (int i = 0; i < RM; ++i)
        #pragma unroll
        for (int jj = 0; jj < RN; ++jj) s[i][jj] = 0.0f;
    #pragma unroll 8
    for (int d = 0; d < D; ++d) {
        float4 qa = *reinterpret_cast<const float4*>(&QsT[d * QP + 4 * ty]);
        float4 ka = *reinterpret_cast<const float4*>(&KsT[d * KP + 4 * tx]);
        float qv[4] = {qa.x, qa.y, qa.z, qa.w};
        float kv[4] = {ka.x, ka.y, ka.z, ka.w};
        #pragma unroll
        for (int i = 0; i < RM; ++i)
            #pragma unroll
            for (int jj = 0; jj < RN; ++jj) s[i][jj] += qv[i] * kv[jj];
    }
    #pragma unroll
    for (int i = 0; i < RM; ++i) {
        int query = q0 + 4 * ty + i;
        #pragma unroll
        for (int jj = 0; jj < RN; ++jj) {
            int key = k0 + 4 * tx + jj;
            s[i][jj] = (key >= N || (causal && key > query)) ? -INFINITY : s[i][jj] * scale;
        }
    }

    #pragma unroll
    for (int i = 0; i < RM; ++i) {
        float mx = fmaxf(fmaxf(s[i][0], s[i][1]), fmaxf(s[i][2], s[i][3]));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 4));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 2));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 1));
        float m_new = fmaxf(m[i], mx);
        float alpha = expf(m[i] - m_new);
        float sum = 0.0f;
        #pragma unroll
        for (int jj = 0; jj < RN; ++jj) {
            s[i][jj] = expf(s[i][jj] - m_new);
            sum += s[i][jj];
        }
        sum += __shfl_xor_sync(0xffffffff, sum, 4);
        sum += __shfl_xor_sync(0xffffffff, sum, 2);
        sum += __shfl_xor_sync(0xffffffff, sum, 1);
        l[i] = l[i] * alpha + sum;
        #pragma unroll
        for (int c = 0; c < RD; ++c) o[i][c] *= alpha;
        m[i] = m_new;
    }

    #pragma unroll
    for (int jj = 0; jj < RN; ++jj)
        *reinterpret_cast<float4*>(&PsT[(4 * tx + jj) * QP + 4 * ty]) =
            make_float4(s[0][jj], s[1][jj], s[2][jj], s[3][jj]);
    __syncthreads();

    #pragma unroll 4
    for (int j = 0; j < BC; ++j) {
        float4 pa = *reinterpret_cast<const float4*>(&PsT[j * QP + 4 * ty]);
        float pv[4] = {pa.x, pa.y, pa.z, pa.w};
        float vv[RD];
        #pragma unroll
        for (int g = 0; g < G; ++g) {
            float4 va = *reinterpret_cast<const float4*>(&Vs[j * D + 32 * g + 4 * tx]);
            vv[4 * g] = va.x; vv[4 * g + 1] = va.y; vv[4 * g + 2] = va.z; vv[4 * g + 3] = va.w;
        }
        #pragma unroll
        for (int i = 0; i < RM; ++i)
            #pragma unroll
            for (int c = 0; c < RD; ++c) o[i][c] += pv[i] * vv[c];
    }
}

// ⓪ 搬 Q 并转置；初始化 m、l、o（v3 原样）
template <int D, int BR>
__device__ __forceinline__ void fa3_load_q_init(float* QsT, const float* Qh, int q0, int N, int tid,
                                                float (&m)[4], float (&l)[4], float (&o)[4][D / 8]) {
    constexpr int QP = BR + 4;
    for (int r = 0; r < BR * D / 128; ++r) {
        int idx = tid + r * 128;
        int row = idx / D, col = idx % D;
        QsT[col * QP + row] = (q0 + row < N) ? Qh[size_t(q0) * D + idx] : 0.0f;
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        m[i] = -INFINITY;
        l[i] = 0.0f;
        #pragma unroll
        for (int c = 0; c < D / 8; ++c) o[i][c] = 0.0f;
    }
}

// ⑦ 写回（v3 原样）
template <int D>
__device__ __forceinline__ void fa3_store_o(float* Oh, const float (&l)[4], const float (&o)[4][D / 8],
                                            int q0, int N, int ty, int tx) {
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int row = q0 + 4 * ty + i;
        if (row < N) {
            float inv = 1.0f / l[i];
            #pragma unroll
            for (int g = 0; g < D / 32; ++g)
                *reinterpret_cast<float4*>(&Oh[size_t(row) * D + 32 * g + 4 * tx]) =
                    make_float4(o[i][4 * g] * inv, o[i][4 * g + 1] * inv, o[i][4 * g + 2] * inv, o[i][4 * g + 3] * inv);
        }
    }
}

// ---- cp.async 的三条 PTX 指令（sm_80 起才有，Orin 是 sm_87）----
// cp.async.ca/cg.shared.global [shared 地址], [全局地址], 拷几字节, 实际读几字节
//   "实际读几字节" 给 0 → 不读全局内存，shared 里填 0（正好用来处理越界）
// commit_group：把之前发出的 cp.async 打成一组
// wait_group n ：等到"还没完成的组"只剩 n 个
__device__ __forceinline__ void cp_async4(float* dst, const float* src, bool ok) {
    unsigned s = static_cast<unsigned>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" :: "r"(s), "l"(src), "r"(ok ? 4 : 0));
}
__device__ __forceinline__ void cp_async16(float* dst, const float* src, bool ok) {
    unsigned s = static_cast<unsigned>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(s), "l"(src), "r"(ok ? 16 : 0));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int n>
__device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(n)); }

template <int D, int BR, int BC>
__global__ void flash_v4(const float* __restrict__ Q, const float* __restrict__ K, const float* __restrict__ V,
                         float* __restrict__ O, int N, int Hq, int Hkv, int group, float scale, bool causal) {
    constexpr int NT = 128, TX = 8;
    constexpr int QP = BR + 4, KP = BC + 4;
    constexpr int KVSZ = D * KP + BC * D;          // 一份 KsT + Vs 的 float 数
    static_assert(BR == 64 && BC == 32 && D % 32 == 0, "flash_v4 assumes 64x32 tiles");
    extern __shared__ float4 smem4[];
    float* smem = reinterpret_cast<float*>(smem4);
    float* QsT = smem;                               // [D][BR+4]
    float* PsT = QsT + D * QP;                       // [BC][BR+4]
    float* KV  = PsT + BC * QP;                      // 两份：buf b 的 KsT = KV + b*KVSZ，Vs 紧跟其后

    const int tid = threadIdx.x, ty = tid / TX, tx = tid % TX;
    const int b = blockIdx.y / Hq, h = blockIdx.y % Hq, q0 = blockIdx.x * BR;
    const float* Qh = Q + (size_t(b) * Hq  + h)         * N * D;
    const float* Kh = K + (size_t(b) * Hkv + h / group) * N * D;
    const float* Vh = V + (size_t(b) * Hkv + h / group) * N * D;
    float*       Oh = O + (size_t(b) * Hq  + h)         * N * D;

    // ① 发出"把第 k0 块 K/V 拷进 buf"的 cp.async，不等
    auto issue_kv = [&](int buf, int k0) {
        float* KsT = KV + buf * KVSZ;
        float* Vs  = KsT + D * KP;
        for (int r = 0; r < BC * D / NT; ++r) {              // K：转置，只能 4 字节一份
            int idx = tid + r * NT;
            int row = idx / D, col = idx % D;
            bool ok = (k0 + row < N);
            cp_async4(&KsT[col * KP + row], ok ? Kh + size_t(k0) * D + idx : Kh, ok);
        }
        for (int r = 0; r < BC * D / 4 / NT; ++r) {          // V：不转置，16 字节（float4）一份
            int idx = (tid + r * NT) * 4;
            int row = idx / D;
            bool ok = (k0 + row < N);
            cp_async16(&Vs[idx], ok ? Vh + size_t(k0) * D + idx : Vh, ok);
        }
        cp_async_commit();
    };

    float m[4], l[4], o[4][D / 8];
    fa3_load_q_init<D, BR>(QsT, Qh, q0, N, tid, m, l, o);

    const int kend = causal ? min(N, q0 + BR) : N;
    issue_kv(0, 0);                                          // 预先发出第 0 块
    int cur = 0;
    for (int k0 = 0; k0 < kend; k0 += BC) {
        if (k0 + BC < kend) {
            issue_kv(cur ^ 1, k0 + BC);                      // 发出下一块到另一份 buf
            cp_async_wait<1>();                              // 只等当前块（最多剩 1 组在路上）
        } else {
            cp_async_wait<0>();                              // 最后一块：全部等完
        }
        __syncthreads();                                     // 所有线程拷的部分都到齐（也覆盖了 ⓪ 的 Q）
        const float* KsT = KV + cur * KVSZ;
        fa3_tile<D, BR, BC>(QsT, KsT, KsT + D * KP, PsT, m, l, o, q0, k0, N, scale, causal, ty, tx);
        __syncthreads();                                     // 大家都读完 buf cur，下一轮才能往它里面拷
        cur ^= 1;
    }
    fa3_store_o<D>(Oh, l, o, q0, N, ty, tx);
}

template <int D, int BR, int BC>
__global__ void flash_v4r(const float* __restrict__ Q, const float* __restrict__ K, const float* __restrict__ V,
                          float* __restrict__ O, int N, int Hq, int Hkv, int group, float scale, bool causal) {
    constexpr int NT = 128, TX = 8;
    constexpr int QP = BR + 4, KP = BC + 4;
    constexpr int NK = BC * D / NT;          // 每个线程搬几个 K 元素（d=64：16）
    constexpr int NV = BC * D / 4 / NT;      // 每个线程搬几个 V 的 float4（d=64：4）
    static_assert(BR == 64 && BC == 32 && D % 32 == 0, "flash_v4r assumes 64x32 tiles");
    extern __shared__ float4 smem4[];
    float* smem = reinterpret_cast<float*>(smem4);
    float* QsT = smem;
    float* KsT = QsT + D * QP;
    float* Vs  = KsT + D * KP;
    float* PsT = Vs + BC * D;

    const int tid = threadIdx.x, ty = tid / TX, tx = tid % TX;
    const int b = blockIdx.y / Hq, h = blockIdx.y % Hq, q0 = blockIdx.x * BR;
    const float* Qh = Q + (size_t(b) * Hq  + h)         * N * D;
    const float* Kh = K + (size_t(b) * Hkv + h / group) * N * D;
    const float* Vh = V + (size_t(b) * Hkv + h / group) * N * D;
    float*       Oh = O + (size_t(b) * Hq  + h)         * N * D;

    float  kr[NK];                           // 下一块 K 暂存在寄存器
    float4 vr[NV];                           // 下一块 V 暂存在寄存器
    auto load_regs = [&](int k0) {           // 发出全局读（LDG），不用等：寄存器真正被用到时才会等
        #pragma unroll
        for (int r = 0; r < NK; ++r) {
            int idx = tid + r * NT;
            kr[r] = (k0 + idx / D < N) ? Kh[size_t(k0) * D + idx] : 0.0f;
        }
        #pragma unroll
        for (int r = 0; r < NV; ++r) {
            int idx = (tid + r * NT) * 4;
            vr[r] = (k0 + idx / D < N) ? *reinterpret_cast<const float4*>(Vh + size_t(k0) * D + idx)
                                       : make_float4(0.f, 0.f, 0.f, 0.f);
        }
    };
    auto store_regs = [&]() {                // 寄存器 → shared（K 转置）
        #pragma unroll
        for (int r = 0; r < NK; ++r) {
            int idx = tid + r * NT;
            KsT[(idx % D) * KP + idx / D] = kr[r];
        }
        #pragma unroll
        for (int r = 0; r < NV; ++r)
            *reinterpret_cast<float4*>(&Vs[(tid + r * NT) * 4]) = vr[r];
    };

    float m[4], l[4], o[4][D / 8];
    fa3_load_q_init<D, BR>(QsT, Qh, q0, N, tid, m, l, o);

    const int kend = causal ? min(N, q0 + BR) : N;
    load_regs(0);
    store_regs();
    __syncthreads();
    for (int k0 = 0; k0 < kend; k0 += BC) {
        const bool more = (k0 + BC < kend);
        if (more) load_regs(k0 + BC);        // 下一块在路上，同时算这一块
        fa3_tile<D, BR, BC>(QsT, KsT, Vs, PsT, m, l, o, q0, k0, N, scale, causal, ty, tx);
        __syncthreads();                     // 大家都读完 KsT/Vs/PsT
        if (more) {
            store_regs();                    // 这时下一块多半已经到寄存器了
            __syncthreads();
        }
    }
    fa3_store_o<D>(Oh, l, o, q0, N, ty, tx);
}

template <int D, bool CPASYNC>
inline bool launch_flash4_d(const float* Q, const float* K, const float* V, float* O,
                            const AttnShape& sh, cudaStream_t s) {
    constexpr int BR = 64, BC = 32, NT = 128;
    const int kv = D * (BC + 4) + BC * D;
    const size_t smem = (D * (BR + 4) + (CPASYNC ? 2 : 1) * kv + BC * (BR + 4)) * sizeof(float);  // d=64: 60 / 43.5 KB
    auto kern = CPASYNC ? flash_v4<D, BR, BC> : flash_v4r<D, BR, BC>;
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, int(smem));
    dim3 grid((sh.N + BR - 1) / BR, sh.B * sh.Hq);
    kern<<<grid, NT, smem, s>>>(Q, K, V, O, sh.N, sh.Hq, sh.Hkv, sh.group(), sh.scale(), sh.causal);
    return true;
}

template <bool CPASYNC>
inline bool launch_attn_flash4(const float* Q, const float* K, const float* V, float* O,
                               const AttnShape& sh, cudaStream_t s) {
    switch (sh.d) {
        case 32:  return launch_flash4_d<32, CPASYNC>(Q, K, V, O, sh, s);
        case 64:  return launch_flash4_d<64, CPASYNC>(Q, K, V, O, sh, s);
        case 128: return launch_flash4_d<128, CPASYNC>(Q, K, V, O, sh, s);
        default:  return false;
    }
}
