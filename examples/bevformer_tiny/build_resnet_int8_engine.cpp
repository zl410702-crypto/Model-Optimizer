#include <NvInfer.h>
#include <NvOnnxParser.h>

#include <dlfcn.h>

#include <cstdint>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>

#include "build_engine_options.h"

namespace
{
class Logger final : public nvinfer1::ILogger
{
public:
    void log(Severity severity, char const* message) noexcept override
    {
        if (severity <= Severity::kWARNING)
        {
            std::cerr << "[TensorRT] " << static_cast<int32_t>(severity)
                      << ": " << message << '\n';
        }
    }
};

template <typename T>
struct TrtDestroy
{
    void operator()(T* value) const noexcept
    {
        if (value != nullptr)
        {
            value->destroy();
        }
    }
};

template <typename T>
using TrtPtr = std::unique_ptr<T, TrtDestroy<T>>;

bool save(std::string const& path, nvinfer1::IHostMemory const& engine)
{
    std::ofstream output(path, std::ios::binary);
    output.write(static_cast<char const*>(engine.data()), engine.size());
    return output.good();
}

void printUsage(char const* program)
{
    std::cerr << "Usage: " << program
              << " model.onnx plugin.so model_int8.engine"
              << " [--workspace-mib=N]"
              << " [--tactic-sources=default|reduced]"
              << " [--min-timing-iterations=N]"
              << " [--avg-timing-iterations=N]"
              << " [--expected-plugin-layers=N]\n";
}

} // namespace

int main(int argc, char** argv)
{
    BuilderOptions options;
    try
    {
        options = parseBuilderOptions(argc, argv);
    }
    catch (std::exception const& error)
    {
        printUsage(argv[0]);
        std::cerr << "ERROR: " << error.what() << '\n';
        return 2;
    }
    Logger logger;
    void* plugin = dlopen(options.plugin.c_str(), RTLD_NOW | RTLD_GLOBAL);
    if (plugin == nullptr)
    {
        std::cerr << "dlopen failed: " << dlerror() << '\n';
        return 1;
    }

    TrtPtr<nvinfer1::IBuilder> builder{nvinfer1::createInferBuilder(logger)};
    uint32_t const flags = 1U << static_cast<uint32_t>(
        nvinfer1::NetworkDefinitionCreationFlag::kEXPLICIT_BATCH);
    TrtPtr<nvinfer1::INetworkDefinition> network{
        builder == nullptr ? nullptr : builder->createNetworkV2(flags)};
    TrtPtr<nvonnxparser::IParser> parser{
        network == nullptr ? nullptr : nvonnxparser::createParser(*network, logger)};
    if (builder == nullptr || network == nullptr || parser == nullptr)
    {
        std::cerr << "failed to create TensorRT builder/network/parser\n";
        return 1;
    }
    if (!parser->parseFromFile(options.model.c_str(),
            static_cast<int32_t>(nvinfer1::ILogger::Severity::kINFO)))
    {
        std::cerr << "ONNX parse failed with " << parser->getNbErrors()
                  << " errors\n";
        for (int32_t i = 0; i < parser->getNbErrors(); ++i)
        {
            std::cerr << "  " << parser->getError(i)->desc() << '\n';
        }
        return 1;
    }

    int32_t pluginLayers = 0;
    for (int32_t i = 0; i < network->getNbLayers(); ++i)
    {
        if (network->getLayer(i)->getType() == nvinfer1::LayerType::kPLUGIN_V2)
        {
            ++pluginLayers;
        }
    }
    std::cout << "Parser: PASS\nPluginV2 layers: " << pluginLayers << '\n';
    if (pluginLayers != options.expectedPluginLayers)
    {
        std::cerr << "expected exactly " << options.expectedPluginLayers
                  << " PluginV2 layers\n";
        return 1;
    }

    TrtPtr<nvinfer1::IBuilderConfig> config{builder->createBuilderConfig()};
    if (config == nullptr)
    {
        std::cerr << "failed to create builder config\n";
        return 1;
    }
    // Explicit Q/DQ in the ONNX determines quantized layers when INT8 is on.
    // Keep all unquantized layers in FP32 and leave TF32 disabled in both
    // modes so FP32 vs INT8 timing differs only by quantization.
    if (options.int8)
    {
        config->setFlag(nvinfer1::BuilderFlag::kINT8);
    }
    if (options.fp16)
    {
        config->setFlag(nvinfer1::BuilderFlag::kFP16);
    }
    config->clearFlag(nvinfer1::BuilderFlag::kTF32);
    std::cout << "Precision: "
              << (options.int8 ? "INT8(Q/DQ)" : (options.fp16 ? "FP16" : "FP32"))
              << " INT8 flag: " << config->getFlag(nvinfer1::BuilderFlag::kINT8)
              << " FP16 flag: " << config->getFlag(nvinfer1::BuilderFlag::kFP16)
              << " TF32 flag: " << config->getFlag(nvinfer1::BuilderFlag::kTF32)
              << '\n';
    config->setMaxWorkspaceSize(options.workspaceMiB << 20);
    if (options.reducedTacticSources)
    {
        auto const source = [](nvinfer1::TacticSource value) {
            return 1U << static_cast<uint32_t>(value);
        };
        nvinfer1::TacticSources const sources =
            source(nvinfer1::TacticSource::kCUBLAS) |
            source(nvinfer1::TacticSource::kCUDNN);
        if (!config->setTacticSources(sources))
        {
            std::cerr << "failed to select reduced tactic sources\n";
            return 1;
        }
    }
    if (options.minTimingIterations > 0)
    {
        config->setMinTimingIterations(options.minTimingIterations);
    }
    if (options.avgTimingIterations > 0)
    {
        config->setAvgTimingIterations(options.avgTimingIterations);
    }
    std::cout << "Workspace MiB: " << options.workspaceMiB << '\n'
              << "Tactic sources: "
              << (options.reducedTacticSources ? "reduced(cuBLAS,cuDNN)"
                                               : "TensorRT default")
              << '\n'
              << "Min timing iterations: "
              << (options.minTimingIterations > 0
                      ? std::to_string(options.minTimingIterations)
                      : "TensorRT default")
              << '\n'
              << "Average timing iterations: "
              << (options.avgTimingIterations > 0
                      ? std::to_string(options.avgTimingIterations)
                      : "TensorRT default")
              << '\n';
    TrtPtr<nvinfer1::IHostMemory> serialized{
        builder->buildSerializedNetwork(*network, *config)};
    if (serialized == nullptr)
    {
        std::cerr << "engine build failed\n";
        return 1;
    }
    if (!save(options.engine, *serialized))
    {
        std::cerr << "failed to save engine: " << options.engine << '\n';
        return 1;
    }
    std::cout << "Engine: PASS\nSize: " << serialized->size() << '\n';
    // Keep the shared object loaded until all TensorRT objects are destroyed.
    return 0;
}
