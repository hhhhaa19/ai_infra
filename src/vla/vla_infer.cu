// 【练习骨架】带 TODO 的地方是自己写的部分（1b–1d、2a–2c、3a–3h）；其余（RAII、读输入、计时、输出）是现成的。
// SmolVLA 完整推理管线：引擎 A（视觉）→ 引擎 B（前缀 → K/V cache）各跑一次，引擎 C（一步去噪）+ Euler 更新跑 10 次，
// 从 3 路相机图像得到 50×32 的动作。写法沿用 src/tensorrt_intro/infer_async.cpp。
// 用法（在 Orin 仓库根目录；先 python src/vla/dump_bins.py dump）：
//   build-orin/vla_infer <vision.engine> <prefix.engine> <denoise.engine> [数据目录，默认 data/vla]
//   例：build-orin/vla_infer build-onnx/vla/vision_fp16ln.engine build-onnx/vla/prefix_fp16nr.engine \
//          build-onnx/vla/denoise_fp16.engine
// 输出 <数据目录>/actions.bin 和 img_emb_out.bin，然后 python src/vla/dump_bins.py check 和 PyTorch 对答案
// （先查 A 的 img_emb，再查动作）。
//
// 一次观测做的事（全在一个 stream 上排队，最后只同步一次；整段录成一张 CUDA Graph 回放）：
//   H2D：pixels, lang_tokens, lang_mask, state；noise → x
//   A：  pixels → img_emb
//   B：  (img_emb, lang_tokens, lang_mask, state) → k_cache, v_cache
//   10 次：C 的 t_emb 指向时间编码表第 i 行；C：(x, t_emb, k_cache, v_cache, lang_mask) → v；x += dt·v
//   D2H：x → 动作
// 显存：按张量名分配，同名张量只分配一次——A 输出的 img_emb 就是 B 输入的那块，B 输出的 k_cache/v_cache 就是 C 输入的那块，
// 引擎之间不拷贝；先后顺序由同一个 stream 的排队顺序保证。
#include <NvInfer.h>
#include <cuda_runtime_api.h>
#include <algorithm>
#include <chrono>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <numeric>
#include <string>
#include <vector>

#define CHECK_CUDA(call)\
    do {\
        cudaError_t err = call;\
        if (err != cudaSuccess){\
            std::cerr <<"CUDA Error at " << __FILE__ <<":" << __LINE__\
                      << "-" << cudaGetErrorString(err) << std::endl;\
            return 1;\
        }\
    }while (0)

class Logger : public nvinfer1::ILogger {
public:
    void log(Severity severity, const char* message) noexcept override {
        if (severity <= Severity::kWARNING) {
            std::cerr << "[TensorRT] " << message << '\n';
        }
    }
};

// 离开作用域时自动释放 GPU 显存。
struct DeviceBuffer {
    void* ptr = nullptr;
    std::size_t bytes = 0;

    DeviceBuffer() = default;
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    ~DeviceBuffer() {
        if (ptr) {
            cudaFree(ptr);
        }
    }
};

// 离开作用域时先等待 GPU 工作，再销毁流。
struct CudaStream {
    cudaStream_t stream = nullptr;

    CudaStream() = default;
    CudaStream(const CudaStream&) = delete;
    CudaStream& operator=(const CudaStream&) = delete;

    ~CudaStream() {
        if (stream) {
            cudaStreamSynchronize(stream);
            cudaStreamDestroy(stream);
        }
    }
};

// 锁页的 CPU 内存，提前返回时也会释放。
struct HostBuffer {
    void* ptr = nullptr;
    std::size_t bytes = 0;

    HostBuffer() = default;
    HostBuffer(const HostBuffer&) = delete;
    HostBuffer& operator=(const HostBuffer&) = delete;

    ~HostBuffer() {
        if (ptr) {
            cudaFreeHost(ptr);
        }
    }
};

struct CudaEvent {
    cudaEvent_t event = nullptr;

    CudaEvent() = default;
    CudaEvent(const CudaEvent&) = delete;
    CudaEvent& operator=(const CudaEvent&) = delete;

    ~CudaEvent() {
        if (event) {
            cudaEventDestroy(event);
        }
    }
};

// ===== TODO(2a)：CUDA Graph 的两个 RAII 小结构，照着上面 CudaEvent 写 =====
// 录制得到的图（cudaGraph_t）和实例化后可执行的图（cudaGraphExec_t），离开作用域时自动销毁。
struct CudaGraph {
    cudaGraph_t graph = nullptr;

    CudaGraph() = default;
    CudaGraph(const CudaGraph&) = delete;
    CudaGraph& operator=(const CudaGraph&) = delete;

    ~CudaGraph() {
        // TODO(2a)：graph 非空就 cudaGraphDestroy(graph)
        if (graph){
            cudaGraphDestroy(graph);
        }
    }
};

struct CudaGraphExec {
    cudaGraphExec_t exec = nullptr;

    CudaGraphExec() = default;
    CudaGraphExec(const CudaGraphExec&) = delete;
    CudaGraphExec& operator=(const CudaGraphExec&) = delete;

    ~CudaGraphExec() {
        // TODO(2a)：exec 非空就 cudaGraphExecDestroy(exec)
        if (exec){
            cudaGraphExecDestroy(exec);
        }
    }
};

struct Engine {
    std::unique_ptr<nvinfer1::ICudaEngine> engine;
    std::unique_ptr<nvinfer1::IExecutionContext> context;
};

// 整个文件读进 CPU 内存。
static bool readFile(const std::string& path, std::vector<char>& data) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) {
        std::cerr << "Failed to open " << path << '\n';
        return false;
    }
    const std::streamoff size = file.tellg();
    if (size <= 0) {
        std::cerr << "Empty file " << path << '\n';
        return false;
    }
    data.resize(static_cast<std::size_t>(size));
    file.seekg(0, std::ios::beg);
    return static_cast<bool>(file.read(data.data(), size));
}

// 反序列化引擎并建执行上下文。一个 runtime 可以加载多个引擎。
static bool loadEngine(nvinfer1::IRuntime& runtime, const std::string& path, Engine& out) {
    // TODO(1b)：用 readFile 读引擎文件 → runtime.deserializeCudaEngine → createExecutionContext，
    //   结果放进 out.engine / out.context（unique_ptr 用 reset 接管裸指针）。任何一步失败打印原因并 return false。
    //   参考你 src/tensorrt_intro/infer_async.cpp 的第 1–6 步。
    std::vector<char> data;
    if (!readFile(path, data)) {
        return false;
    }
    out.engine.reset(
        runtime.deserializeCudaEngine(data.data(), data.size())
    );

    if (!out.engine) {
        std::cerr << "Failed to deserialize engine: " << path << '\n';
        return false;
    }

    out.context.reset(out.engine->createExecutionContext());
    if (!out.context) {
        std::cerr << "Failed to create execution context: " << path << '\n';
        return false;
    }
    return true;
}

// 张量字节数。我们的引擎 I/O 只有 float32 和 int32，都是 4 字节，其他类型直接报错。
static std::size_t tensorBytes(const nvinfer1::ICudaEngine& engine, const char* name) {
    auto dtype = engine.getTensorDataType(name);

    if (dtype != nvinfer1::DataType::kFLOAT &&
        dtype != nvinfer1::DataType::kINT32) {
        return 0;
    }

    auto dims = engine.getTensorShape(name);
    if (dims.nbDims < 0) {
        return 0;
    }

    std::size_t count = 1;
    for (int i = 0; i < dims.nbDims; ++i) {
        if (dims.d[i] <= 0) {
            return 0;
        }
        count *= static_cast<std::size_t>(dims.d[i]);
    }

    return count * 4;

}

// Euler 一步：x ← x + dt·v（50×32 = 1600 个数，一个 block 就够）。
__global__ void eulerStep(float* x, const float* v, float dt, int n) {
    // TODO(1d)：每个线程算自己的下标 i，越界（i >= n）就返回，否则 x[i] += dt * v[i]。
    int idx = threadIdx.x + blockIdx.x* blockDim.x;
    if (idx >= n) return;
    x[idx] += v[idx]* dt; 
}

int main(int argc, char** argv) {
    // TODO(3a)：参数多一个视觉引擎，放最前面：vla_infer <vision.engine> <prefix.engine> <denoise.engine> [data_dir]
    //   argc 至少 4；dataDir 改成 argv[4]；Usage 那行字符串一起改。
    if (argc < 4) {
        std::cerr << "Usage: vla_infer <vision.engine> <prefix.engine> <denoise.engine> [data_dir]\n";
        return 1;
    }
    const std::string dataDir = argc > 4 ? argv[4] : "data/vla";
    constexpr int numSteps = 10;
    constexpr float dt = -1.0f / numSteps;

    Logger logger;
    std::unique_ptr<nvinfer1::IRuntime> runtime{nvinfer1::createInferRuntime(logger)};
    if (!runtime) {
        std::cerr << "Failed to create runtime\n";
        return 1;
    }
    // TODO(3b)：多一个 Engine vision，用 argv[1] 加载；prefix、denoise 改成 argv[2]、argv[3]。
    Engine vision,prefix, denoise;
    if (!loadEngine(*runtime, argv[1], vision) || !loadEngine(*runtime, argv[2], prefix) || !loadEngine(*runtime,argv[3],denoise)) {
        return 1;
    }

    // 1. 按张量名分配显存：B、C 的同名张量（k_cache、v_cache、lang_mask）共用一块。
    // TODO(1c)：对 prefix、denoise 两个引擎，遍历 getNbIOTensors() 个张量：
    //   - getIOTensorName(i) 取名字，tensorBytes() 算字节数（返回 0 就报错退出）
    //   - device[name] 取到这个名字的 DeviceBuffer（map 的 [] 会就地默认构造，不需要拷贝）
    //   - 已经分配过（ptr 非空）：字节数必须相同，否则报错；相同就打印 "  shared: <name>" 并跳过
    //   - 没分配过：cudaMalloc，并记下 bytes
    //   想一想：为什么共用之后 B 的输出不需要再拷给 C？

    // TODO(3c)：下面循环的 {&prefix, &denoise} 前面加上 &vision。
    //   想一想：加了以后运行时会多打印一行 "shared: img_emb"，为什么？哪个引擎先分配、哪个是共用的？
    std::map<std::string, DeviceBuffer> device;
    for (Engine* e : {&prefix, &denoise,&vision}) {
        for (int i = 0; i < e->engine->getNbIOTensors(); ++i) {          // ① 计数 for：getNbIOTensors() 是个数字
            const char* name = e->engine->getIOTensorName(i);
            const std::size_t bytes = tensorBytes(*e->engine, name);      // ④ 字节数用 std::size_t
            if (bytes == 0) {                                             // ③ 类型不支持
                std::cerr << "Unsupported dtype for tensor " << name << '\n';
                return 1;
            }
            DeviceBuffer& buf = device[name];
            if (buf.ptr) {                       // 指针非空，说明已经分配过
                if (buf.bytes != bytes) {
                    std::cerr << "Size mismatch for " << name << '\n';
                    return 1;                    // 在 main 里，return 1 就是报错退出
                }
                std::cout << "  shared: " << name << " (" << bytes << " bytes)\n";
                continue;                        // 跳到下一个张量
            }
            CHECK_CUDA(cudaMalloc(&buf.ptr, bytes));                      // ② 没分配过：真正分配显存
            buf.bytes = bytes;
        }
    }

    // t_emb 表单独一块：10 行，C 每步把 t_emb 指向其中一行（见下面循环）。
    const std::size_t tEmbRowBytes = device.at("t_emb").bytes;
    DeviceBuffer tEmbTable;
    CHECK_CUDA(cudaMalloc(&tEmbTable.ptr, tEmbRowBytes * numSteps));
    tEmbTable.bytes = tEmbRowBytes * numSteps;
    // 噪声留一份在显存里，每次观测开始时拷进 x（x 会被 Euler 原地改掉）。
    DeviceBuffer noise;
    CHECK_CUDA(cudaMalloc(&noise.ptr, device.at("x_t").bytes));
    noise.bytes = device.at("x_t").bytes;

    // 2. 绑定地址。
    // TODO(1c)：对两个引擎的每个 I/O 张量调 context->setTensorAddress(name, device.at(name).ptr)，失败就报错退出。
    //   t_emb 这里先绑到 device["t_emb"]，每一步在 runOnce 里再改指向（见下面）。
    // TODO(3d)：这里同样加上 &vision（A 的 pixels、img_emb 也要绑定地址）。
   for (Engine* e : {&prefix, &denoise,&vision}) {
        for (int i = 0; i < e->engine->getNbIOTensors(); ++i) {
            const char* name = e->engine->getIOTensorName(i);
            if (!e->context->setTensorAddress(name, device.at(name).ptr)) {
                std::cerr << "SetTensorAddress for " << name << '\n';
                return 1;
            }
        }
    }


    // 3. 读输入（锁页内存，H2D 才能真正异步）。
    // TODO(3e)：把 "img_emb" 换成 "pixels"（9,437,184 字节，A 的输入）。
    //   想一想：img_emb 为什么不再需要从文件读、也不需要 H2D？

    const std::vector<std::string> inputNames = {"pixels","lang_tokens", "lang_mask", "state"};
    std::map<std::string, HostBuffer> host;
    auto loadBin = [&](const std::string& name, std::size_t bytes) -> bool {
        std::vector<char> data;
        if (!readFile(dataDir + "/" + name + ".bin", data) || data.size() != bytes) {
            std::cerr << name << ".bin missing or size " << data.size() << " != " << bytes << '\n';
            return false;
        }
        HostBuffer& h = host[name];
        if (cudaMallocHost(&h.ptr, bytes) != cudaSuccess) {
            return false;
        }
        h.bytes = bytes;
        std::copy(data.begin(), data.end(), static_cast<char*>(h.ptr));
        return true;
    };
    for (const auto& name : inputNames) {
        if (!loadBin(name, device.at(name).bytes)) {
            return 1;
        }
    }
    if (!loadBin("noise", noise.bytes) || !loadBin("t_emb", tEmbTable.bytes)) {
        return 1;
    }
    HostBuffer actions;
    CHECK_CUDA(cudaMallocHost(&actions.ptr, noise.bytes));
    actions.bytes = noise.bytes;

    // 噪声和时间编码表每次观测都一样，只拷一次。
    CHECK_CUDA(cudaMemcpy(noise.ptr, host.at("noise").ptr, noise.bytes, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(tEmbTable.ptr, host.at("t_emb").ptr, tEmbTable.bytes, cudaMemcpyHostToDevice));

    CudaStream stream;
    CHECK_CUDA(cudaStreamCreate(&stream.stream));
    // TODO(3f)：多一个 evAfterA，和其他 event 一样 cudaEventCreate。
    CudaEvent evStart, evAfterA,evAfterB, evEnd;
    CHECK_CUDA(cudaEventCreate(&evStart.event));
    CHECK_CUDA(cudaEventCreate(&evAfterA.event));
    CHECK_CUDA(cudaEventCreate(&evAfterB.event));
    CHECK_CUDA(cudaEventCreate(&evEnd.event));

    float* x = static_cast<float*>(device.at("x_t").ptr);
    const float* v = static_cast<const float*>(device.at("v_t").ptr);
    const int n = static_cast<int>(noise.bytes / sizeof(float));

    // 4. 一次观测：只排队，不同步。返回 false 表示 TensorRT 排队失败。
    // 普通运行用 Default；录制 Graph 时改成 External，event 才会变成图里真正的记录节点（否则只用作录制时的依赖，回放不打时间戳）。
    unsigned int eventFlags = cudaEventRecordDefault;
    auto runOnce = [&]() -> bool {
        // TODO(1d)：按顺序往 stream.stream 里排队，全程不同步（同步在外面的计时循环里做）：
        //   1) cudaEventRecord(evStart)
        //   2) inputNames 里每个输入：host → device 的 cudaMemcpyAsync
        //   3) noise → x 的 cudaMemcpyAsync（Device→Device；x 每次观测都要从噪声重新开始）
        //   4) prefix.context->enqueueV3；然后  (evAfterB)
        //   5) 循环 numSteps 次：
        //        row = tEmbTable.ptr + step * tEmbRowBytes（按字节偏移，先转成 char*）
        //        denoise.context->setTensorAddress("t_emb", row)，再 enqueueV3
        //        eulerStep<<<格子数, 256, 0, stream.stream>>>(x, v, dt, n)
        //   6) x → actions.ptr 的 cudaMemcpyAsync（Device→Host）；cudaEventRecord(evEnd)
        //   任何 TensorRT 调用返回 false 就 return false。
        //   想一想：如果在第 5 步每一步后面都加 cudaStreamSynchronize，会慢在哪？
        cudaEventRecordWithFlags(evStart.event, stream.stream, eventFlags);
        for (const auto& name : inputNames) {
            cudaError_t err = cudaMemcpyAsync(
                device.at(name).ptr,       // 目标：GPU 地址
                host.at(name).ptr,         // 来源：CPU 地址
                host.at(name).bytes,       // 拷贝多少字节
                cudaMemcpyHostToDevice,   // 方向：CPU → GPU
                stream.stream             // 排到哪个 stream
            );

            if (err != cudaSuccess) {
                std::cerr << "H2D failed for " << name << ": "
                        << cudaGetErrorString(err) << '\n';
                return false;
            }
        }
        cudaMemcpyAsync(x,noise.ptr, noise.bytes,cudaMemcpyDeviceToDevice,stream.stream);
        // TODO(3f)：在这里（H2D、noise→x 之后，B 之前）排 A：vision.context->enqueueV3，失败就报错 return false；
        //   然后 cudaEventRecordWithFlags(evAfterA.event, stream.stream, eventFlags)。
        //   想一想：B 没有显式等 A，凭什么保证 B 读到的是 A 写完的 img_emb？
        //   答：同一个 stream 里的操作按排队顺序执行，前一个做完后一个才开始；录成 Graph 后这条顺序变成图里的依赖边。
        if (!vision.context->enqueueV3(stream.stream)) {
            std::cerr << "Vision enqueue failed\n";
            return false;
        }
        cudaEventRecordWithFlags(evAfterA.event, stream.stream, eventFlags);
        if (!prefix.context->enqueueV3(stream.stream)) {
            std::cerr << "Prefix enqueue failed\n";
            return false;
        }
        cudaEventRecordWithFlags(evAfterB.event, stream.stream, eventFlags);
        for (int step =0;step<numSteps;step++){
            char* row = static_cast<char*>(tEmbTable.ptr)+ step* tEmbRowBytes;
            if (!denoise.context->setTensorAddress("t_emb", row) ||    // ⑤ 检查返回值
                !denoise.context->enqueueV3(stream.stream)) {
                std::cerr << "Denoise step " << step << " enqueue failed\n";
                return false;
            }
            eulerStep<<<(n + 255) / 256, 256, 0, stream.stream>>>(
                x, v, dt, n
            );
        }
        cudaMemcpyAsync(
            actions.ptr, x, actions.bytes,
            cudaMemcpyDeviceToHost, stream.stream
        );
        cudaEventRecordWithFlags(evEnd.event, stream.stream, eventFlags);
        return true;                              // ③ 全部排完队才返回
    };

    constexpr int warmupCount = 20;
    constexpr int repeatCount = 100;
    for (int i = 0; i < warmupCount; ++i) {
        if (!runOnce()) {
            std::cerr << "Warmup enqueue failed\n";
            return 1;
        }
        CHECK_CUDA(cudaStreamSynchronize(stream.stream));
    }
    CHECK_CUDA(cudaGetLastError());

    // CPU 墙钟：排队 + 等 GPU 做完（每次观测同步一次）；GPU 事件：B 和 10 步 C 各花多少。
    // TODO(3g)：计时分三段：aMs = evStart→evAfterA（H2D + A），bMs 改成 evAfterA→evAfterB（只有 B），cMs 不变。
    //   下面 Graph 那段（gBMs…）同样多一个 gAMs；两处 report 都多一行，标签也改对（"H2D + B" → "B"）。
    //   Graph 部分不用改录制代码：A 在 runOnce 里，录制时自动进图。
    std::vector<double> wallMs, aMs, bMs, cMs;
    for (int i = 0; i < repeatCount; ++i) {
        const auto t0 = std::chrono::steady_clock::now();
        if (!runOnce()) {
            std::cerr << "Enqueue failed\n";
            return 1;
        }
        CHECK_CUDA(cudaStreamSynchronize(stream.stream));
        const auto t1 = std::chrono::steady_clock::now();
        wallMs.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        float a = 0, b = 0, c = 0;
        CHECK_CUDA(cudaEventElapsedTime(&a, evStart.event, evAfterA.event));
        CHECK_CUDA(cudaEventElapsedTime(&b, evAfterA.event, evAfterB.event));
        CHECK_CUDA(cudaEventElapsedTime(&c, evAfterB.event, evEnd.event));
        aMs.push_back(a);
        bMs.push_back(b);
        cMs.push_back(c);
    }
    CHECK_CUDA(cudaGetLastError());

    auto report = [](const char* label, std::vector<double> t) {
        std::sort(t.begin(), t.end());
        const std::size_t m = t.size();
        const double mean = std::accumulate(t.begin(), t.end(), 0.0) / m;
        const double median = (t[m / 2 - 1] + t[m / 2]) / 2.0;
        const std::size_t p95 = (95 * m + 99) / 100 - 1;   // nearest-rank
        std::cout << label << ": mean " << mean << "  median " << median << "  P95 " << t[p95] << " ms\n";
    };
    std::cout << "Runs: " << warmupCount << " warmup, " << repeatCount << " measured\n";
    report("Wall (H2D + A + B + 10x(C + Euler) + D2H + sync)", wallMs);
    report("GPU  H2D + A                                   ", aMs);
    report("GPU  B                                         ", bMs);
    report("GPU  10x(C + Euler) + D2H                      ", cMs);

    // ===== TODO(2b)：把一次观测（runOnce）录成 CUDA Graph =====
    // 录制期间 stream 上的操作只记录、不执行，所以 runOnce 里不能有同步、cudaMalloc、CPU 读 GPU 结果（现在都没有）。
    // 步骤：
    //   1) CHECK_CUDA(cudaStreamBeginCapture(stream.stream, cudaStreamCaptureModeGlobal));
    //   2) 调 runOnce()；返回 false 就报错退出
    //   3) CHECK_CUDA(cudaStreamEndCapture(stream.stream, &graph.graph));
    //   4) CHECK_CUDA(cudaGraphInstantiate(&graphExec.exec, graph.graph, nullptr, nullptr, 0));   // CUDA 11.4 的 5 参数版本
    //   5) 先 cudaGraphLaunch 一次 + 同步，当作 Graph 的预热
    // 想一想：录制时第 i 步的 setTensorAddress("t_emb", 第 i 行) 之后紧跟 enqueueV3，回放时第 i 步用的是哪一行？

    CudaGraph graph;
    CudaGraphExec graphExec;
    eventFlags = cudaEventRecordExternal;
    CHECK_CUDA(cudaStreamBeginCapture(stream.stream, cudaStreamCaptureModeGlobal));
    if (!runOnce()) {
        std::cerr << "Enqueue failed during graph capture\n";
        return 1;
    }
    CHECK_CUDA(cudaStreamEndCapture(stream.stream, &graph.graph));
    eventFlags = cudaEventRecordDefault;
    CHECK_CUDA(cudaGraphInstantiate(&graphExec.exec, graph.graph, nullptr, nullptr, 0));
    CHECK_CUDA(cudaGraphLaunch(graphExec.exec, stream.stream));   // 预热：第一次 launch 偏慢
    CHECK_CUDA(cudaStreamSynchronize(stream.stream));



    // ===== TODO(2c)：用 Graph 再计时 repeatCount 次 =====
    // 照抄上面的计时循环，只把 runOnce() 换成 CHECK_CUDA(cudaGraphLaunch(graphExec.exec, stream.stream));
    // 结果放进下面三个数组。event 只有录制时用 cudaEventRecordExternal 才会成为图里的记录节点（见 eventFlags），
    // 普通 cudaEventRecord 在录制中只表示依赖，回放时不打时间戳，cudaEventElapsedTime 会报 invalid argument。
    std::vector<double> gWallMs, gAMs, gBMs, gCMs;
    for (int i = 0; i < repeatCount; ++i) {
        const auto t0 = std::chrono::steady_clock::now();
        CHECK_CUDA(cudaGraphLaunch(graphExec.exec, stream.stream));
        CHECK_CUDA(cudaStreamSynchronize(stream.stream));
        const auto t1 = std::chrono::steady_clock::now();
        gWallMs.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        float a = 0, b = 0, c = 0;
        CHECK_CUDA(cudaEventElapsedTime(&a, evStart.event, evAfterA.event));
        CHECK_CUDA(cudaEventElapsedTime(&b, evAfterA.event, evAfterB.event));
        CHECK_CUDA(cudaEventElapsedTime(&c, evAfterB.event, evEnd.event));
        gAMs.push_back(a);
        gBMs.push_back(b);
        gCMs.push_back(c);
    }
    CHECK_CUDA(cudaGetLastError());

    if (!gWallMs.empty()) {
        std::cout << "--- with CUDA Graph ---\n";
        report("Wall (graph launch + sync)                     ", gWallMs);
        report("GPU  H2D + A                                   ", gAMs);
        report("GPU  B                                         ", gBMs);
        report("GPU  10x(C + Euler) + D2H                      ", gCMs);
    }
    // 想一想：Graph 回放时，拷贝输入用的是录制那一刻的 host 指针。真实部署每次观测图像不同，新图像该怎么喂进去？

    // TODO(3h)：写完 actions.bin 后，再把 device.at("img_emb") 用 cudaMemcpy（同步版即可，这里已在计时之外）
    //   拷到一块 std::vector<char>，写成 dataDir + "/img_emb_out.bin"，给 dump_bins.py check 单独检查 A。
    const std::string outPath = dataDir + "/actions.bin";
    std::ofstream out(outPath, std::ios::binary | std::ios::trunc);
    out.write(static_cast<const char*>(actions.ptr), static_cast<std::streamsize>(actions.bytes));
    out.close();
    if (!out) {
        std::cerr << "Failed to write " << outPath << '\n';
        return 1;
    }
    const float* a = static_cast<const float*>(actions.ptr);
    std::cout << "First action (6 joints):";
    for (int j = 0; j < 6; ++j) {
        std::cout << ' ' << a[j];
    }
    std::cout << "\nSaved " << outPath << '\n';

    // 引擎 A 的输出单独拷回来，给 dump_bins.py check 分层检查（已在计时之外，用同步拷贝即可）。
    const DeviceBuffer& embDev = device.at("img_emb");
    std::vector<char> emb(embDev.bytes);
    CHECK_CUDA(cudaMemcpy(emb.data(), embDev.ptr, embDev.bytes, cudaMemcpyDeviceToHost));
    const std::string embPath = dataDir + "/img_emb_out.bin";
    std::ofstream embOut(embPath, std::ios::binary | std::ios::trunc);
    embOut.write(emb.data(), static_cast<std::streamsize>(emb.size()));
    embOut.close();
    if (!embOut) {
        std::cerr << "Failed to write " << embPath << '\n';
        return 1;
    }
    std::cout << "Saved " << embPath << '\n';
    // stream、event、显存、context、engine、runtime 自动依次清理。
    return 0;
}
