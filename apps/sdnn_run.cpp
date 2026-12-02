#include <omp.h>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "sdnn/backend.hpp"
#include "sdnn/config.hpp"
#include "sdnn/dataset.hpp"
#include "sdnn/phases.hpp"

namespace {

constexpr std::string_view kCsvHeader =
    "backend,neurons,layers,images,threads,seconds,edges_per_second,pass";
constexpr std::string_view kPhasesHeader =
    "backend,neurons,layers,images,threads,rep,phase,ms";

struct Options {
  std::string backend = "serial";
  int neurons = 1024;
  int layers = 120;
  int warmup = 0;
  int repeat = 1;
  std::vector<std::pair<std::string, std::string>> overrides;
  std::filesystem::path data_dir;
  std::filesystem::path csv;
  std::filesystem::path phases;
};

[[noreturn]] void usage(const char *prog) {
  std::cerr << "usage: " << prog
            << " [--backend NAME] [--size N] [--layers L] [--data-dir DIR]"
               " [--csv FILE] [--set KEY=VALUE]... [--warmup N] [--repeat N]"
               " [--phases FILE]\nbackends:";
  for (const auto &backend : sdnn::backends()) {
    std::cerr << ' ' << backend.name;
  }
  std::cerr << '\n';
  std::exit(2);
}

Options parse(int argc, char **argv) {
  Options opts;
  const char *env = std::getenv("SDNN_DATA_DIR");
  opts.data_dir = env ? env : SDNN_DEFAULT_DATA_DIR;
  for (int i = 1; i < argc; i += 2) {
    const std::string_view flag = argv[i];
    if (i + 1 >= argc) {
      usage(argv[0]);
    }
    const std::string value = argv[i + 1];
    if (flag == "--backend") {
      opts.backend = value;
    } else if (flag == "--size") {
      opts.neurons = std::stoi(value);
    } else if (flag == "--layers") {
      opts.layers = std::stoi(value);
    } else if (flag == "--set") {
      const auto eq = value.find('=');
      if (eq == std::string::npos || eq == 0) {
        usage(argv[0]);
      }
      opts.overrides.emplace_back(value.substr(0, eq), value.substr(eq + 1));
    } else if (flag == "--data-dir") {
      opts.data_dir = value;
    } else if (flag == "--csv") {
      opts.csv = value;
    } else if (flag == "--phases") {
      opts.phases = value;
    } else if (flag == "--warmup") {
      opts.warmup = std::stoi(value);
    } else if (flag == "--repeat") {
      opts.repeat = std::stoi(value);
    } else {
      usage(argv[0]);
    }
  }
  if (opts.warmup < 0 || opts.repeat < 1) {
    usage(argv[0]);
  }
  return opts;
}

double median(std::vector<double> values) {
  std::ranges::sort(values);
  const auto n = values.size();
  return n % 2 ? values[n / 2] : (values[n / 2 - 1] + values[n / 2]) / 2;
}

// Appends `rows` to the CSV at `path`, writing `header` first if the file is
// new or empty.
void append_csv(const std::filesystem::path &path, std::string_view header,
                const std::string &rows) {
  const bool fresh =
      !std::filesystem::exists(path) || std::filesystem::file_size(path) == 0;
  std::ofstream out(path, std::ios::app);
  if (fresh) {
    out << header << '\n';
  }
  out << rows;
}

} // namespace

int main(int argc, char **argv) {
  const Options opts = parse(argc, argv);
  const auto backends = sdnn::backends();
  const auto backend = std::ranges::find(
      backends, std::string_view(opts.backend), &sdnn::Backend::name);
  if (backend == backends.end()) {
    usage(argv[0]);
  }

  sdnn::InferOptions options = backend->preset;
  std::string label(backend->name);
  for (const auto &[key, value] : opts.overrides) {
    if (!sdnn::accepts(*backend, key)) {
      std::cerr << "error: option '" << key << "' does not apply to backend '"
                << backend->name << "'\n";
      usage(argv[0]);
    }
    try {
      sdnn::set_option(options, key, value);
    } catch (const std::logic_error &e) {
      std::cerr << "error: " << e.what() << '\n';
      usage(argv[0]);
    }
    label += '+' + key + '=' + value;
  }

  try {
    const auto dir =
        opts.data_dir / "bin" / ("neuron" + std::to_string(opts.neurons));

    const sdnn::Dataset dataset = sdnn::load_dataset(dir);

    const auto truth = dataset.categories.find(opts.layers);
    if (truth == dataset.categories.end() ||
        opts.layers > dataset.layers.num_layers) {
      throw std::runtime_error("no truth categories for " +
                               std::to_string(opts.layers) + " layers");
    }

    // Untimed runs first: the first call in a process pays one-time costs
    // (CUDA context creation, OpenMP thread pool startup) that aren't
    // inference.
    for (int i = 0; i < opts.warmup; ++i) {
      (void)backend->infer(dataset, opts.layers, options);
    }

    // Report the median of the timed runs; it ignores the odd slow run.
    std::vector<double> seconds;
    std::vector<sdnn::PhaseTimes> phases(opts.repeat);
    bool pass = true;
    for (int i = 0; i < opts.repeat; ++i) {
      if (!opts.phases.empty()) {
        options.phases = &phases[i];
      }
      const auto start = std::chrono::steady_clock::now();

      const auto rows = backend->infer(dataset, opts.layers, options);

      const std::chrono::duration<double> elapsed =
          std::chrono::steady_clock::now() - start;
      seconds.push_back(elapsed.count());
      pass = pass && rows == truth->second;
      // The whole call, so the phases can be checked against what they add
      // up to.
      phases[i].add("total", 1e3 * elapsed.count());
    }
    const double elapsed = median(seconds);
    const double edges = static_cast<double>(dataset.images.rows) *
                         dataset.layers.nnz_per_layer * opts.layers;

    std::ostringstream run;
    run << label << ',' << dataset.layers.neurons << ',' << opts.layers << ','
        << dataset.images.rows << ',' << omp_get_max_threads() << ',';

    std::ostringstream row;
    row << run.str() << elapsed << ',' << edges / elapsed << ','
        << (pass ? "true" : "false") << '\n';

    std::cout << kCsvHeader << '\n' << row.str();
    if (!opts.csv.empty()) {
      append_csv(opts.csv, kCsvHeader, row.str());
    }

    if (!opts.phases.empty()) {
      std::ostringstream rows;
      for (int i = 0; i < opts.repeat; ++i) {
        for (const auto &[name, ms] : phases[i].phases) {
          rows << run.str() << i << ',' << name << ',' << ms << '\n';
        }
      }
      append_csv(opts.phases, kPhasesHeader, rows.str());
      if (phases.front().phases.size() == 1) {
        std::cerr << "note: backend '" << backend->name
                  << "' records no phases; " << opts.phases
                  << " has totals only\n";
      }
    }
    return pass ? 0 : 1;
  } catch (const std::exception &e) {
    std::cerr << "error: " << e.what() << '\n';
    return 1;
  }
}
