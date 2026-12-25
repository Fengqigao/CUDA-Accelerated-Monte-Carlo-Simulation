#include <cuda_runtime.h>
#include <device_launch_parameters.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "device_kernels.cuh"
#include "../benchmark_cli.hpp"
#include <cstdlib>

#define CHECK_CUDA(call)                                                     \
    do {                                                                     \
        cudaError_t err = call;                                              \
        if (err != cudaSuccess) {                                            \
            std::cerr << "CUDA Error: " << cudaGetErrorString(err)           \
                      << " at " << __FILE__ << ":" << __LINE__ << std::endl; \
            exit(EXIT_FAILURE);                                              \
        }                                                                    \
    } while (0)

struct SeasonTargets {
    float pv_peak;
    float wind_peak;
    float base_load_level;
    float dc_base_level;
    float dc_sigma;
    std::string solar_date;
    std::string wind_date;
};

constexpr float BASE_LOAD_SCALE = 3.0f;
constexpr float DC_LOAD_SCALE   = 12.0f;
constexpr float RENEWABLE_SCALE = 8.0f;

std::string SOLAR_CSV;
std::string WIND_CSV;
std::string PRICE_CSV;

SeasonTargets getSeasonTargets(int season_id) {
    if (season_id == 0) return {140.0f, 28.0f, 72.0f, 42.0f, 3.0f, "2024-04-16", "2020-05-07"};
    if (season_id == 1) return {175.0f, 23.0f, 88.0f, 50.0f, 4.0f, "2024-08-12", "2020-06-14"};
    if (season_id == 2) return {120.0f, 32.0f, 68.0f, 40.0f, 3.0f, "2024-10-22", "2020-11-26"};
    return {95.0f, 39.0f, 82.0f, 46.0f, 3.5f, "2024-01-04", "2020-12-02"};
}

std::vector<std::string> split_csv_line(const std::string& line) {
    std::vector<std::string> fields;
    std::string field;
    bool in_quotes = false;

    for (char c : line) {
        if (c == '"') {
            in_quotes = !in_quotes;
        } else if (c == ',' && !in_quotes) {
            fields.push_back(field);
            field.clear();
        } else {
            field.push_back(c);
        }
    }
    // std::getline may retain CR from a Windows-format CSV.
    if (!field.empty() && field.back() == '\r') field.pop_back();
    fields.push_back(field);
    return fields;
}

int find_col(const std::vector<std::string>& header, const std::string& name) {
    for (int i = 0; i < static_cast<int>(header.size()); ++i) {
        if (header[i] == name) return i;
    }
    return -1;
}

std::vector<float> resample_to_steps(const std::vector<float>& arr, int target_len) {
    if (static_cast<int>(arr.size()) == target_len) return arr;
    if (arr.empty()) return std::vector<float>(target_len, 0.0f);

    std::vector<float> out(target_len, 0.0f);

    if (arr.size() == 1) {
        std::fill(out.begin(), out.end(), arr[0]);
        return out;
    }

    for (int i = 0; i < target_len; ++i) {
        float pos = static_cast<float>(i) * static_cast<float>(arr.size() - 1)
                  / static_cast<float>(target_len - 1);
        int left = static_cast<int>(floorf(pos));
        int right = std::min(left + 1, static_cast<int>(arr.size()) - 1);
        float w = pos - left;
        out[i] = (1.0f - w) * arr[left] + w * arr[right];
    }
    return out;
}

std::vector<float> normalize_to_peak(const std::vector<float>& arr, float peak) {
    float max_val = 0.0f;
    for (float v : arr) max_val = std::max(max_val, v);

    std::vector<float> out(arr.size(), 0.0f);
    if (max_val <= 1e-8f) return out;

    for (size_t i = 0; i < arr.size(); ++i) {
        out[i] = peak * arr[i] / max_val;
    }
    return out;
}

std::vector<float> load_solar_day(const std::string& csv_path, const std::string& target_date, int season_id) {
    std::ifstream fin(csv_path);
    if (!fin) throw std::runtime_error("Cannot open solar CSV: " + csv_path);

    std::string line;
    std::getline(fin, line); // metadata 1
    std::getline(fin, line); // metadata 2
    std::getline(fin, line); // header
    auto header = split_csv_line(line);

    int year_col = find_col(header, "Year");
    int month_col = find_col(header, "Month");
    int day_col = find_col(header, "Day");
    int ghi_col = find_col(header, "GHI");

    if (year_col < 0 || month_col < 0 || day_col < 0 || ghi_col < 0) {
        throw std::runtime_error("Required solar columns not found.");
    }

    std::vector<float> solar_raw;
    while (std::getline(fin, line)) {
        auto fields = split_csv_line(line);
        if (static_cast<int>(fields.size()) <= std::max({year_col, month_col, day_col, ghi_col})) continue;

        int y = std::stoi(fields[year_col]);
        int m = std::stoi(fields[month_col]);
        int d = std::stoi(fields[day_col]);

        char buf[16];
        std::snprintf(buf, sizeof(buf), "%04d-%02d-%02d", y, m, d);

        if (target_date == buf) {
            solar_raw.push_back(std::stof(fields[ghi_col]));
        }
    }

    if (solar_raw.empty()) {
        throw std::runtime_error("No solar rows found for date " + target_date);
    }

    auto solar_5min = resample_to_steps(solar_raw, STEPS_PER_DAY);
    auto cfg = getSeasonTargets(season_id);
    return normalize_to_peak(solar_5min, cfg.pv_peak * RENEWABLE_SCALE);
}

std::vector<float> load_wind_day(const std::string& csv_path, const std::string& target_date, int season_id) {
    std::ifstream fin(csv_path);
    if (!fin) throw std::runtime_error("Cannot open wind CSV: " + csv_path);

    std::string line;
    std::getline(fin, line); // metadata
    std::getline(fin, line); // header
    auto header = split_csv_line(line);

    int year_col = find_col(header, "Year");
    int month_col = find_col(header, "Month");
    int day_col = find_col(header, "Day");
    int ws_col = find_col(header, "wind speed at 100m (m/s)");
    if (ws_col < 0) ws_col = find_col(header, "windspeed_100m");
    if (ws_col < 0) ws_col = find_col(header, "wind_speed_100m");

    if (year_col < 0 || month_col < 0 || day_col < 0 || ws_col < 0) {
        throw std::runtime_error("Required wind columns not found.");
    }

    std::vector<float> ws_raw;
    while (std::getline(fin, line)) {
        auto fields = split_csv_line(line);
        if (static_cast<int>(fields.size()) <= std::max({year_col, month_col, day_col, ws_col})) continue;

        int y = std::stoi(fields[year_col]);
        int m = std::stoi(fields[month_col]);
        int d = std::stoi(fields[day_col]);

        char buf[16];
        std::snprintf(buf, sizeof(buf), "%04d-%02d-%02d", y, m, d);

        if (target_date == buf) {
            ws_raw.push_back(std::stof(fields[ws_col]));
        }
    }

    if (ws_raw.empty()) {
        throw std::runtime_error("No wind rows found for date " + target_date);
    }

    auto ws_5min = resample_to_steps(ws_raw, STEPS_PER_DAY);

    std::vector<float> wind_norm(STEPS_PER_DAY, 0.0f);
    constexpr float cut_in = 3.0f;
    constexpr float rated = 12.0f;
    constexpr float cut_out = 25.0f;

    for (int i = 0; i < STEPS_PER_DAY; ++i) {
        float ws = ws_5min[i];
        if (ws >= cut_in && ws < rated) {
            wind_norm[i] = powf((ws - cut_in) / (rated - cut_in), 3.0f);
        } else if (ws >= rated && ws <= cut_out) {
            wind_norm[i] = 1.0f;
        }
    }

    auto cfg = getSeasonTargets(season_id);
    return normalize_to_peak(wind_norm, cfg.wind_peak * RENEWABLE_SCALE);
}

int parse_hour_ending_to_int(const std::string& s_in) {
    std::string s = s_in;
    auto pos = s.find(':');
    if (pos != std::string::npos) return std::stoi(s.substr(0, pos));
    return static_cast<int>(std::stof(s));
}

std::vector<float> load_price_30days(const std::string& csv_path, const std::string& settlement_point = "HB_NORTH") {
    std::ifstream fin(csv_path);
    if (!fin) throw std::runtime_error("Cannot open price CSV: " + csv_path);

    std::string line;
    std::getline(fin, line);
    auto header = split_csv_line(line);

    int sp_col = find_col(header, "SettlementPoint");
    int price_col = find_col(header, "SettlementPointPrice");
    int hour_col = find_col(header, "HourEnding");

    if (sp_col < 0 || price_col < 0 || hour_col < 0) {
        throw std::runtime_error("Required price columns not found.");
    }

    std::vector<float> hourly(24, 0.0f);
    std::vector<int> count(24, 0);

    while (std::getline(fin, line)) {
        auto fields = split_csv_line(line);
        if (static_cast<int>(fields.size()) <= std::max({sp_col, price_col, hour_col})) continue;
        if (fields[sp_col] != settlement_point) continue;

        int he = parse_hour_ending_to_int(fields[hour_col]);
        if (he < 1 || he > 24) continue;

        hourly[he - 1] += std::stof(fields[price_col]) / 1000.0f; // $/kWh
        count[he - 1] += 1;
    }

    for (int i = 0; i < 24; ++i) {
        if (count[i] == 0) {
            throw std::runtime_error("Missing hourly price for hour " + std::to_string(i + 1));
        }
        hourly[i] /= static_cast<float>(count[i]);
    }

    std::vector<float> price(T, 0.0f);
    for (int d = 0; d < NUM_DAYS; ++d) {
        for (int h = 0; h < 24; ++h) {
            for (int k = 0; k < 12; ++k) {
                price[d * STEPS_PER_DAY + h * 12 + k] = hourly[h];
            }
        }
    }
    return price;
}

void generate_scenarios_for_season(
    int season_id,
    int N,
    float dt,
    const std::vector<float>& pv_day,
    const std::vector<float>& wind_day,
    std::vector<float>& pv,
    std::vector<float>& wind,
    std::vector<float>& base_load,
    std::vector<float>& dc
) {
    SeasonTargets cfg = getSeasonTargets(season_id);

    pv.resize(static_cast<size_t>(T) * N);
    wind.resize(static_cast<size_t>(T) * N);
    base_load.resize(static_cast<size_t>(T) * N);
    dc.resize(static_cast<size_t>(T) * N);

    std::mt19937 rng(42 + season_id);

    for (int s = 0; s < N; ++s) {
        std::mt19937 local_rng(rng());
        std::normal_distribution<float> dc_noise(0.0f, cfg.dc_sigma * 3.0f);

        for (int d = 0; d < NUM_DAYS; ++d) {
            for (int k = 0; k < STEPS_PER_DAY; ++k) {
                int t_global = d * STEPS_PER_DAY + k;
                float x = k * dt;

                float pv_val = pv_day[k];
                float wind_val = wind_day[k];

                float morning_peak = 18.0f * expf(-0.5f * powf((x - 8.0f) / 1.8f, 2.0f));
                float noon_peak    = 10.0f * expf(-0.5f * powf((x - 13.0f) / 2.2f, 2.0f));
                float evening_peak = 28.0f * expf(-0.5f * powf((x - 19.0f) / 2.0f, 2.0f));

                float base_val = cfg.base_load_level
                               + morning_peak
                               + noon_peak
                               + evening_peak
                               + 4.0f * sinf(2.0f * 3.1415926f * (x - 6.0f) / 24.0f);
                base_val *= BASE_LOAD_SCALE;

                float dc_day_shape = 1.0f + 0.35f * expf(-0.5f * powf((x - 14.0f) / 3.0f, 2.0f));
                float burst1 = 25.0f * expf(-0.5f * powf((x - 13.5f) / 1.2f, 2.0f));
                float burst2 = 18.0f * expf(-0.5f * powf((x - 17.5f) / 1.0f, 2.0f));

                float dc_base = cfg.dc_base_level * dc_day_shape + burst1 + burst2;
                float dc_val = std::max(dc_base + dc_noise(local_rng), 0.0f);
                dc_val *= DC_LOAD_SCALE;

                size_t idx = static_cast<size_t>(t_global) * N + s;
                pv[idx] = pv_val;
                wind[idx] = wind_val;
                base_load[idx] = base_val;
                dc[idx] = dc_val;
            }
        }
    }
}

BenchmarkRow run_one_case(int season_id, int N, const std::vector<float>& h_price) {
    const float dt = 5.0f / 60.0f;

    const float P_ch_max = 1000.0f;
    const float P_dis_max = 1000.0f;
    const float SOC_init = 4000.0f;
    const float SOC_min = 1000.0f;
    const float SOC_max = 8000.0f;
    const float eta_ch = 0.95f;
    const float eta_dis = 0.95f;
    const float alpha_dis_min = 0.20f;
    const float alpha_dis_max = 0.80f;
    const float alpha_ch_min = 0.30f;
    const float alpha_ch_max = 0.90f;

    SeasonTargets cfg = getSeasonTargets(season_id);
    std::vector<float> pv_day = load_solar_day(SOLAR_CSV, cfg.solar_date, season_id);
    std::vector<float> wind_day = load_wind_day(WIND_CSV, cfg.wind_date, season_id);

    std::vector<float> h_pv, h_wind, h_base_load, h_dc;
    std::vector<float> h_cost(N);

    auto gen_start = std::chrono::high_resolution_clock::now();
    generate_scenarios_for_season(season_id, N, dt, pv_day, wind_day, h_pv, h_wind, h_base_load, h_dc);
    auto gen_end = std::chrono::high_resolution_clock::now();
    double gen_ms = std::chrono::duration<double, std::milli>(gen_end - gen_start).count();

    size_t data_bytes = static_cast<size_t>(T) * N * sizeof(float);
    size_t out_bytes  = static_cast<size_t>(N) * sizeof(float);

    float *d_pv = nullptr, *d_wind = nullptr, *d_base_load = nullptr, *d_dc = nullptr, *d_cost = nullptr;

    auto total_start = std::chrono::high_resolution_clock::now();

    CHECK_CUDA(cudaMemcpyToSymbol(d_price, h_price.data(), T * sizeof(float)));

    CHECK_CUDA(cudaMalloc(&d_pv, data_bytes));
    CHECK_CUDA(cudaMalloc(&d_wind, data_bytes));
    CHECK_CUDA(cudaMalloc(&d_base_load, data_bytes));
    CHECK_CUDA(cudaMalloc(&d_dc, data_bytes));
    CHECK_CUDA(cudaMalloc(&d_cost, out_bytes));

    cudaEvent_t h2d_start, h2d_stop, kernel_start, kernel_stop, d2h_start, d2h_stop;
    CHECK_CUDA(cudaEventCreate(&h2d_start));
    CHECK_CUDA(cudaEventCreate(&h2d_stop));
    CHECK_CUDA(cudaEventCreate(&kernel_start));
    CHECK_CUDA(cudaEventCreate(&kernel_stop));
    CHECK_CUDA(cudaEventCreate(&d2h_start));
    CHECK_CUDA(cudaEventCreate(&d2h_stop));

    CHECK_CUDA(cudaEventRecord(h2d_start));
    CHECK_CUDA(cudaMemcpy(d_pv, h_pv.data(), data_bytes, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_wind, h_wind.data(), data_bytes, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_base_load, h_base_load.data(), data_bytes, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_dc, h_dc.data(), data_bytes, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaEventRecord(h2d_stop));
    CHECK_CUDA(cudaEventSynchronize(h2d_stop));

    float h2d_ms = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&h2d_ms, h2d_start, h2d_stop));

    int threads = 256;
    int blocks = (N + threads - 1) / threads;

    CHECK_CUDA(cudaEventRecord(kernel_start));
    microgrid_baseline_kernel<<<blocks, threads>>>(
        d_pv, d_wind, d_base_load, d_dc, d_cost, N,
        P_ch_max, P_dis_max, SOC_init, SOC_min, SOC_max,
        eta_ch, eta_dis,
        alpha_dis_min, alpha_dis_max, alpha_ch_min, alpha_ch_max,
        dt
    );
    CHECK_CUDA(cudaEventRecord(kernel_stop));
    CHECK_CUDA(cudaEventSynchronize(kernel_stop));
    CHECK_CUDA(cudaGetLastError());

    float kernel_ms = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&kernel_ms, kernel_start, kernel_stop));

    CHECK_CUDA(cudaEventRecord(d2h_start));
    CHECK_CUDA(cudaMemcpy(h_cost.data(), d_cost, out_bytes, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaEventRecord(d2h_stop));
    CHECK_CUDA(cudaEventSynchronize(d2h_stop));

    float d2h_ms = 0.0f;
    CHECK_CUDA(cudaEventElapsedTime(&d2h_ms, d2h_start, d2h_stop));

    auto total_end = std::chrono::high_resolution_clock::now();
    double total_ms = std::chrono::duration<double, std::milli>(total_end - total_start).count();

    double checksum = 0.0;
    for (int i = 0; i < N; ++i) checksum += h_cost[i];

    std::cout << "Season " << season_id
              << " | N = " << std::setw(6) << N
              << " | Gen = " << std::fixed << std::setprecision(2) << gen_ms << " ms"
              << " | H2D = " << std::fixed << std::setprecision(2) << h2d_ms << " ms"
              << " | Kernel = " << std::fixed << std::setprecision(4) << kernel_ms << " ms"
              << " | D2H = " << std::fixed << std::setprecision(4) << d2h_ms << " ms"
              << " | Total = " << std::fixed << std::setprecision(2) << total_ms << " ms"
              << " | AvgKernel = " << std::fixed << std::setprecision(6) << (kernel_ms / N) << " ms/sim"
              << " | Checksum = " << std::fixed << std::setprecision(4) << checksum
              << std::endl;

    CHECK_CUDA(cudaFree(d_pv));
    CHECK_CUDA(cudaFree(d_wind));
    CHECK_CUDA(cudaFree(d_base_load));
    CHECK_CUDA(cudaFree(d_dc));
    CHECK_CUDA(cudaFree(d_cost));

    CHECK_CUDA(cudaEventDestroy(h2d_start));
    CHECK_CUDA(cudaEventDestroy(h2d_stop));
    CHECK_CUDA(cudaEventDestroy(kernel_start));
    CHECK_CUDA(cudaEventDestroy(kernel_stop));
    CHECK_CUDA(cudaEventDestroy(d2h_start));
    CHECK_CUDA(cudaEventDestroy(d2h_stop));
    return {season_id, N, gen_ms, h2d_ms, kernel_ms, d2h_ms,
            total_ms, static_cast<double>(kernel_ms) / N, checksum};
}



int main(int argc, char** argv) {
    try {
        const auto options = parse_options(argc, argv, "baseline");
        if (options.help) return 0;
        SOLAR_CSV = input_path(options.data_dir, "solar.csv");
        WIND_CSV = input_path(options.data_dir, "wind.csv");
        PRICE_CSV = input_path(options.data_dir, "electricity_prices.csv");

        const std::vector<int> scenario_list = options.full
            ? std::vector<int>{5000, 10000, 15000, 20000, 25000}
            : std::vector<int>{options.scenarios};

        std::cout << "Running 30-day baseline CUDA microgrid simulation...\n";
        std::cout << "T = " << T << " steps\n";
        // Preserve the original timing boundary: price loading is excluded.
        const auto h_price = load_price_30days(PRICE_CSV, "HB_NORTH");
        std::vector<BenchmarkRow> rows;
        rows.reserve(scenario_list.size() * 4);

        const auto all_start = std::chrono::high_resolution_clock::now();
        for (int N : scenario_list) {
            for (int season_id = 0; season_id < 4; ++season_id) {
                rows.push_back(run_one_case(season_id, N, h_price));
            }
            std::cout << "---------------------------------------------------------------" << std::endl;
        }
        const auto all_end = std::chrono::high_resolution_clock::now();
        const double all_sec = std::chrono::duration<double>(all_end - all_start).count();
        std::cout << "Overall wall-clock time: " << std::fixed
                  << std::setprecision(2) << all_sec << " s" << std::endl;

        // Export after timing; never mix historical logs and new measurements.
        write_benchmark_csv(options.output, rows);
        std::cout << "CSV saved to: " << options.output << std::endl;
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << std::endl;
        return 1;
    }
}
