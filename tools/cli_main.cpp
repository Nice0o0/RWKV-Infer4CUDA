#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#ifdef _WIN32
#include <windows.h>
#endif

#include "rwkv/inference/inference_engine.hpp"
#include "rwkv/inference/tokenizer.hpp"
#include "rwkv/runtime/model_backend.hpp"
#include "rwkv/version.hpp"

namespace {

void print_usage(const char* prog) {
  std::cout
      << "Usage: " << prog << " --model <path> --vocab <path> [options]\n\n"
      << "Options:\n"
      << "  --model <path>         Path to RWKV-7 .pth or .rwkvq model file (required)\n"
      << "  --vocab <path>         Path to rwkv_vocab_v20230424.txt (required)\n"
      << "  --prompt <text>        One-shot prompt (omit for interactive chat mode)\n"
      << "  --system <text>        Optional system prompt for chat mode\n"
      << "  --raw                  Pass --prompt directly without chat template\n"
      << "  --max-tokens <n>       Max generated tokens (default: 256)\n"
      << "  --temperature <f>      Sampling temperature (default: 0.7)\n"
      << "  --top-k <n>            Top-k sampling (default: 20)\n"
      << "  --top-p <f>            Top-p nucleus sampling (default: 0.3)\n"
      << "  --chunk-size <n>       Prefill chunk size (default: 128)\n"
      << "  --wkv32                Use FP32 WKV state with FP16 IO\n"
      << "  --chunk-load           Stream weights from disk while loading\n"
      << "  --cmix-sparse <mode>   Cmix sparse mode: no-fc (default) or off\n"
      << "  --tune-cache <path>    W8A16 tuning cache file\n"
      << "  --retune               Force W8A16 retuning\n"
      << "  --version, -v          Print version and exit\n"
      << "  --help, -h             Show this help text\n";
}

void print_stats(const rwkv7_server::InferenceEngine::GenerationStats& stats) {
  const double prefill_tps =
      stats.prefill_seconds > 0.0 ? stats.prompt_tokens / stats.prefill_seconds : 0.0;
  const double decode_tps =
      stats.decode_seconds > 0.0 ? stats.generated_tokens / stats.decode_seconds : 0.0;
  std::cerr << "\n[stats] prompt=" << stats.prompt_tokens
            << " (" << std::fixed << std::setprecision(1) << prefill_tps << " tok/s, "
            << std::setprecision(2) << stats.prefill_seconds * 1000.0 << " ms)"
            << " | gen=" << stats.generated_tokens
            << " (" << std::setprecision(1) << decode_tps << " tok/s, "
            << std::setprecision(2) << stats.decode_seconds * 1000.0 << " ms)\n";
}

}  // namespace

int main(int argc, char* argv[]) {
#ifdef _WIN32
  SetConsoleOutputCP(CP_UTF8);
  SetConsoleCP(CP_UTF8);
#endif
  try {
    std::string model_path;
    std::string vocab_path;
    std::string prompt;
    std::string system_prompt;
    std::string cmix_sparse = "no-fc";
    std::string tune_cache;
    bool raw_prompt = false;
    bool use_wkv32 = false;
    bool chunk_load = false;
    bool retune = false;
    int chunk_size = 128;

    rwkv7_server::GenerateOptions opts;
    opts.max_tokens = 256;
    opts.temperature = 0.7;
    opts.top_k = 20;
    opts.top_p = 0.3;

    for (int i = 1; i < argc; ++i) {
      const std::string arg = argv[i];
      auto need = [&](const std::string& flag) -> std::string {
        if (i + 1 >= argc) throw std::runtime_error("missing value for " + flag);
        return argv[++i];
      };
      if (arg == "--model" || arg == "--model-path") {
        model_path = need(arg);
      } else if (arg == "--vocab" || arg == "--vocab-path") {
        vocab_path = need(arg);
      } else if (arg == "--prompt") {
        prompt = need(arg);
      } else if (arg == "--system") {
        system_prompt = need(arg);
      } else if (arg == "--raw") {
        raw_prompt = true;
      } else if (arg == "--max-tokens") {
        opts.max_tokens = std::stoi(need(arg));
      } else if (arg == "--temperature") {
        opts.temperature = std::stod(need(arg));
      } else if (arg == "--top-k") {
        opts.top_k = std::stoi(need(arg));
      } else if (arg == "--top-p") {
        opts.top_p = std::stod(need(arg));
      } else if (arg == "--chunk-size") {
        chunk_size = std::stoi(need(arg));
      } else if (arg == "--wkv32") {
        use_wkv32 = true;
      } else if (arg == "--chunk-load") {
        chunk_load = true;
      } else if (arg == "--cmix-sparse") {
        cmix_sparse = need(arg);
      } else if (arg == "--tune-cache") {
        tune_cache = need(arg);
      } else if (arg == "--retune") {
        retune = true;
      } else if (rwkv::is_version_flag(arg)) {
        return rwkv::print_version("rwkv_cli");
      } else if (arg == "--help" || arg == "-h") {
        print_usage(argv[0]);
        return 0;
      } else {
        throw std::runtime_error("unknown argument: " + arg);
      }
    }

    if (model_path.empty() || vocab_path.empty()) {
      print_usage(argv[0]);
      return 2;
    }

    auto tokenizer = std::make_shared<rwkv7_server::TrieTokenizer>();
    if (tokenizer->load(vocab_path) != rwkv7_server::kTokenizerSuccess) {
      throw std::runtime_error("failed to load vocab: " + vocab_path);
    }

    auto model = std::make_shared<rwkv7_server::ModelBackend>(
        model_path, use_wkv32, chunk_load, cmix_sparse, tune_cache, retune);
    rwkv7_server::InferenceEngine engine(
        model, tokenizer, model->model_name(), chunk_size, {}, 1);

    auto stream_emit = [](int, const std::string& piece) -> bool {
      std::cout << piece << std::flush;
      return true;
    };

    if (!prompt.empty()) {
      const std::string formatted =
          raw_prompt ? prompt
                     : engine.format_openai_prompt(
                           system_prompt, {{"user", prompt}}, rwkv7_server::ThinkType::None);
      const auto stats = engine.batch_generate_stream({formatted}, opts, 1, stream_emit);
      std::cout << std::endl;
      print_stats(stats);
      return 0;
    }

    std::cerr << "RWKV-Infer4CUDA interactive chat (model=" << model->model_name()
              << "). Type /exit to quit, /reset to clear history.\n";
    std::vector<std::pair<std::string, std::string>> history;
    std::string line;
    while (true) {
      std::cout << "\nUser> " << std::flush;
      if (!std::getline(std::cin, line)) break;
      if (line == "/exit" || line == "/quit") break;
      if (line == "/reset") {
        history.clear();
        std::cerr << "[history cleared]\n";
        continue;
      }
      if (line.empty()) continue;

      history.emplace_back("user", line);
      const std::string formatted =
          engine.format_openai_prompt(system_prompt, history, rwkv7_server::ThinkType::None);
      std::cout << "Assistant> " << std::flush;
      std::string reply;
      const auto stats = engine.batch_generate_stream(
          {formatted}, opts, 1,
          [&](int, const std::string& piece) -> bool {
            reply += piece;
            std::cout << piece << std::flush;
            return true;
          });
      std::cout << std::endl;
      history.emplace_back("assistant", reply);
      print_stats(stats);
    }
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "rwkv_cli: " << e.what() << std::endl;
    return EXIT_FAILURE;
  }
}
