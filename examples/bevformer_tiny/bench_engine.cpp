// Bench a serialized TensorRT engine: per-layer structure via the engine
// inspector, per-layer latency via IProfiler, and clean end-to-end latency.
//
// Usage: bench_engine model.engine plugin.so
//   [--warmup=N] [--profile-iterations=N] [--iterations=N]
//   [--input-dir=dir] [--layer-info=path] [--json=path]
//
// Input bindings are filled from <input-dir>/<binding-name>.bin when given
// (same convention as run_bevformer_engine), otherwise with 0.1f.

#include <NvInfer.h>

#include <cuda_runtime_api.h>

#include <dlfcn.h>

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace
{
class Logger final : public nvinfer1::ILogger
{
public:
    void log(Severity severity, char const* message) noexcept override
    {
        if (severity <= Severity::kWARNING)
        {
            std::cerr << "[TensorRT] " << message << '\n';
        }
    }
};

template <typename T>
struct TrtDestroy
{
    void operator()(T* value) const noexcept
    {
        if constexpr (std::is_same_v<T, nvinfer1::IEngineInspector>)
        {
            delete value;
        }
        else if (value != nullptr)
        {
            value->destroy();
        }
    }
};

template <typename T>
using TrtPtr = std::unique_ptr<T, TrtDestroy<T>>;

class LayerProfiler final : public nvinfer1::IProfiler
{
public:
    struct Entry
    {
        double totalMs{0.0};
        int64_t calls{0};
    };

    void reportLayerTime(char const* layerName, float ms) noexcept override
    {
        Entry& entry = layers_[layerName];
        entry.totalMs += static_cast<double>(ms);
        entry.calls += 1;
    }

    std::map<std::string, Entry> const& layers() const { return layers_; }

private:
    std::map<std::string, Entry> layers_;
};

std::vector<char> readFile(std::string const& path)
{
    std::ifstream stream(path, std::ios::binary | std::ios::ate);
    if (!stream)
    {
        throw std::runtime_error("cannot open " + path);
    }
    std::vector<char> data(static_cast<std::size_t>(stream.tellg()));
    stream.seekg(0);
    if (!stream.read(data.data(), data.size()))
    {
        throw std::runtime_error("cannot read " + path);
    }
    return data;
}

void writeFile(std::string const& path, std::string const& content)
{
    std::ofstream stream(path);
    if (!stream || !stream.good())
    {
        throw std::runtime_error("cannot write " + path);
    }
    stream << content;
}

std::size_t elementSize(nvinfer1::DataType dtype)
{
    switch (dtype)
    {
        case nvinfer1::DataType::kFLOAT: return sizeof(float);
        case nvinfer1::DataType::kINT32: return sizeof(int32_t);
        case nvinfer1::DataType::kINT8: return sizeof(int8_t);
        default: throw std::runtime_error("unsupported binding dtype");
    }
}

std::string jsonEscape(std::string const& value)
{
    std::string escaped;
    for (char const item : value)
    {
        if (item == '"' || item == '\\')
        {
            escaped += '\\';
        }
        escaped += item;
    }
    return escaped;
}

struct Options
{
    std::string engine;
    std::string plugin;
    int warmup{10};
    int profileIterations{30};
    int iterations{100};
    std::string inputDir;
    std::string layerInfo;
    std::string json;
};

Options parseOptions(int argc, char** argv)
{
    if (argc < 3)
    {
        throw std::invalid_argument("engine and plugin paths are required");
    }
    Options options;
    options.engine = argv[1];
    options.plugin = argv[2];
    for (int index = 3; index < argc; ++index)
    {
        std::string const argument{argv[index]};
        if (argument.rfind("--warmup=", 0) == 0)
        {
            options.warmup = std::stoi(argument.substr(9));
        }
        else if (argument.rfind("--profile-iterations=", 0) == 0)
        {
            options.profileIterations = std::stoi(argument.substr(21));
        }
        else if (argument.rfind("--iterations=", 0) == 0)
        {
            options.iterations = std::stoi(argument.substr(13));
        }
        else if (argument.rfind("--input-dir=", 0) == 0)
        {
            options.inputDir = argument.substr(12);
        }
        else if (argument.rfind("--layer-info=", 0) == 0)
        {
            options.layerInfo = argument.substr(13);
        }
        else if (argument.rfind("--json=", 0) == 0)
        {
            options.json = argument.substr(7);
        }
        else
        {
            throw std::invalid_argument("unknown option: " + argument);
        }
    }
    return options;
}

} // namespace

int main(int argc, char** argv)
{
    Options options;
    try
    {
        options = parseOptions(argc, argv);
    }
    catch (std::exception const& error)
    {
        std::cerr << "Usage: " << argv[0] << " model.engine plugin.so"
                  << " [--warmup=N] [--profile-iterations=N] [--iterations=N]"
                  << " [--input-dir=dir] [--layer-info=path] [--json=path]\n"
                  << "ERROR: " << error.what() << '\n';
        return 2;
    }
    Logger logger;
    void* plugin = dlopen(options.plugin.c_str(), RTLD_NOW | RTLD_GLOBAL);
    if (plugin == nullptr)
    {
        std::cerr << "dlopen failed: " << dlerror() << '\n';
        return 1;
    }

    try
    {
        auto engineBytes = readFile(options.engine);
        TrtPtr<nvinfer1::IRuntime> runtime{nvinfer1::createInferRuntime(logger)};
        TrtPtr<nvinfer1::ICudaEngine> engine{
            runtime == nullptr
                ? nullptr
                : runtime->deserializeCudaEngine(engineBytes.data(),
                                                 engineBytes.size(), nullptr)};
        TrtPtr<nvinfer1::IExecutionContext> context{
            engine == nullptr ? nullptr : engine->createExecutionContext()};
        if (engine == nullptr || context == nullptr)
        {
            throw std::runtime_error("failed to deserialize engine");
        }

        if (!options.layerInfo.empty())
        {
            TrtPtr<nvinfer1::IEngineInspector> inspector{
                engine->createEngineInspector()};
            if (inspector == nullptr)
            {
                throw std::runtime_error("failed to create engine inspector");
            }
            writeFile(options.layerInfo,
                      inspector->getEngineInformation(
                          nvinfer1::LayerInformationFormat::kONELINE));
            std::cout << "Layer info: " << options.layerInfo << '\n';
        }

        int32_t const bindings = engine->getNbBindings();
        std::vector<void*> devicePointers(static_cast<std::size_t>(bindings), nullptr);
        std::vector<std::vector<char>> hostInputs;
        std::vector<std::size_t> hostInputIndexes;
        for (int32_t i = 0; i < bindings; ++i)
        {
            nvinfer1::Dims const dims = engine->getBindingDimensions(i);
            int64_t count = 1;
            for (int32_t d = 0; d < dims.nbDims; ++d)
            {
                if (dims.d[d] <= 0)
                {
                    throw std::runtime_error(std::string("dynamic binding ")
                                             + engine->getBindingName(i));
                }
                count *= dims.d[d];
            }
            std::size_t const bytes = static_cast<std::size_t>(count)
                * elementSize(engine->getBindingDataType(i));
            std::vector<char> host(bytes, 0);
            bool loaded = false;
            if (!options.inputDir.empty())
            {
                std::string const path = options.inputDir + '/'
                    + engine->getBindingName(i) + ".bin";
                std::ifstream stream(path, std::ios::binary);
                if (stream.good())
                {
                    stream.read(host.data(), static_cast<std::streamsize>(bytes));
                    loaded = static_cast<std::size_t>(stream.gcount()) == bytes;
                }
            }
            if (!loaded && engine->getBindingDataType(i) == nvinfer1::DataType::kFLOAT)
            {
                float* values = reinterpret_cast<float*>(host.data());
                std::fill(values, values + static_cast<std::size_t>(count), 0.1f);
            }
            if (cudaMalloc(&devicePointers[static_cast<std::size_t>(i)], bytes)
                != cudaSuccess)
            {
                throw std::runtime_error("cudaMalloc failed");
            }
            if (engine->bindingIsInput(i))
            {
                hostInputIndexes.push_back(static_cast<std::size_t>(i));
                hostInputs.push_back(std::move(host));
                cudaMemcpy(devicePointers[static_cast<std::size_t>(i)],
                           hostInputs.back().data(), bytes, cudaMemcpyHostToDevice);
            }
        }

        auto run = [&](int32_t iterations) {
            std::vector<float> elapsed(static_cast<std::size_t>(iterations));
            for (int32_t i = 0; i < iterations; ++i)
            {
                cudaEvent_t start;
                cudaEvent_t stop;
                cudaEventCreate(&start);
                cudaEventCreate(&stop);
                cudaEventRecord(start);
                if (!context->executeV2(devicePointers.data()))
                {
                    throw std::runtime_error("executeV2 failed");
                }
                cudaEventRecord(stop);
                cudaEventSynchronize(stop);
                cudaEventElapsedTime(&elapsed[static_cast<std::size_t>(i)], start,
                                     stop);
                cudaEventDestroy(start);
                cudaEventDestroy(stop);
            }
            return elapsed;
        };

        run(options.warmup);
        std::vector<float> const clean = run(options.iterations);
        // Profiling runs last: TensorRT 8.5 keeps profiling once a profiler is
        // set, so clean end-to-end timing must finish before it is attached.
        LayerProfiler profiler;
        context->setProfiler(&profiler);
        std::vector<float> const profiled = run(options.profileIterations);

        auto average = [](std::vector<float> const& values) {
            double total = 0.0;
            for (float value : values)
            {
                total += static_cast<double>(value);
            }
            return total / static_cast<double>(values.size());
        };
        double const profiledAvg = average(profiled);
        double const cleanAvg = average(clean);
        double layerSum = 0.0;
        for (auto const& item : profiler.layers())
        {
            layerSum += item.second.totalMs;
        }
        std::cout << "Profiled avg ms: " << profiledAvg << '\n'
                  << "Clean avg ms: " << cleanAvg << '\n'
                  << "Iterations: " << options.iterations << '\n';
        for (auto const& [name, entry] : profiler.layers())
        {
            std::cout << "LAYER " << entry.calls << ' ' << entry.totalMs << ' '
                      << name << '\n';
        }

        if (!options.json.empty())
        {
            std::string text = "{\n  \"engine\": \"" + jsonEscape(options.engine)
                + "\",\n  \"warmup\": " + std::to_string(options.warmup)
                + ",\n  \"profile_iterations\": "
                + std::to_string(options.profileIterations)
                + ",\n  \"iterations\": " + std::to_string(options.iterations)
                + ",\n  \"profiled_avg_ms\": " + std::to_string(profiledAvg)
                + ",\n  \"clean_avg_ms\": " + std::to_string(cleanAvg)
                + ",\n  \"layers\": [\n";
            bool first = true;
            for (auto const& [name, entry] : profiler.layers())
            {
                if (!first)
                {
                    text += ",\n";
                }
                first = false;
                double const avgMs = entry.totalMs
                    / static_cast<double>(entry.calls);
                double const percent = layerSum > 0.0
                    ? 100.0 * entry.totalMs / layerSum
                    : 0.0;
                text += "    {\"name\": \"" + jsonEscape(name)
                    + "\", \"calls\": " + std::to_string(entry.calls)
                    + ", \"avg_ms\": " + std::to_string(avgMs)
                    + ", \"pct\": " + std::to_string(percent) + "}";
            }
            text += "\n  ]\n}\n";
            writeFile(options.json, text);
            std::cout << "JSON: " << options.json << '\n';
        }
    }
    catch (std::exception const& error)
    {
        std::cerr << "ERROR: " << error.what() << '\n';
        return 1;
    }
    // Keep the shared object loaded until all TensorRT objects are destroyed.
    return 0;
}
