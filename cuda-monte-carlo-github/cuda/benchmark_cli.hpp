#ifndef BENCHMARK_CLI_HPP
#define BENCHMARK_CLI_HPP

#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

struct BenchmarkRow {
    int season_id;
    int scenarios;
    double generation_ms, h2d_ms, kernel_ms, d2h_ms, device_phase_ms;
    double avg_kernel_ms_per_sim, checksum_cost;
};

struct Options {
    int scenarios = 10;
    bool full = false;
    bool help = false;
    std::string data_dir = "data";
    std::string output;
};

inline std::string input_path(const std::string& directory, const std::string& filename) {
    if (directory.empty()) return filename;
    const char last = directory.back();
    return directory + (last == '/' || last == '\\' ? "" : "/") + filename;
}

inline Options parse_options(int argc, char** argv, const std::string& variant) {
    Options options;
    options.output = "cuda_" + variant + ".csv";
    bool explicit_count = false;
    for (int i = 1; i < argc; ++i) {
        const std::string flag = argv[i];
        if (flag == "--help" || flag == "-h") {
            std::cout << "Usage: " << argv[0]
                      << " [--scenarios N | --full-benchmark] [--data-dir DIR] [--output FILE]\n"
                      << "Default: 10 scenarios per season. Run from repository root.\n"
                      << "Full sweep: 5,000 to 25,000 per season, 300,000 total trajectories.\n";
            options.help = true;
            return options;
        }
        if (flag == "--full-benchmark") {
            if (explicit_count) throw std::invalid_argument("Choose one benchmark mode.");
            options.full = true;
            continue;
        }
        if (flag != "--scenarios" && flag != "--data-dir" && flag != "--output")
            throw std::invalid_argument("Unknown option: " + flag);
        if (i + 1 >= argc) throw std::invalid_argument("Missing value for " + flag);
        const std::string value = argv[++i];
        if (flag == "--scenarios") {
            if (options.full) throw std::invalid_argument("Choose one benchmark mode.");
            std::size_t consumed = 0;
            const int count = std::stoi(value, &consumed);
            // Bound the original int-based indexing and keep within the tested sweep range.
            if (consumed != value.size() || count < 1 || count > 25000)
                throw std::invalid_argument("Scenario count must be between 1 and 25000.");
            options.scenarios = count;
            explicit_count = true;
        } else if (flag == "--data-dir") {
            options.data_dir = value;
        } else {
            options.output = value;
        }
    }
    return options;
}

inline void write_benchmark_csv(const std::string& path, const std::vector<BenchmarkRow>& rows) {
    std::ofstream output(path);
    if (!output) throw std::runtime_error("Cannot open output CSV: " + path);
    output << "season_id,scenarios_per_season,generation_ms,h2d_ms,kernel_ms,d2h_ms,"
              "device_phase_ms,avg_kernel_ms_per_sim,checksum_cost\n";
    output << std::setprecision(17);
    for (const auto& r : rows)
        output << r.season_id << ',' << r.scenarios << ',' << r.generation_ms << ','
               << r.h2d_ms << ',' << r.kernel_ms << ',' << r.d2h_ms << ','
               << r.device_phase_ms << ',' << r.avg_kernel_ms_per_sim << ','
               << r.checksum_cost << '\n';
    if (!output) throw std::runtime_error("Could not finish writing CSV: " + path);
}

#endif
