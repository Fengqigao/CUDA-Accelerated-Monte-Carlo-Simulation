#ifndef DEVICE_KERNELS_CUH
#define DEVICE_KERNELS_CUH

#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <math.h>

#define STEPS_PER_DAY 288
#define NUM_DAYS 30
#define T (STEPS_PER_DAY * NUM_DAYS)

__constant__ float d_price[T];

__device__ inline float clamp_device(float x, float lo, float hi) {
    return fmaxf(lo, fminf(x, hi));
}

__global__ void microgrid_baseline_kernel(
    const float* pv,
    const float* wind,
    const float* base_load,
    const float* dc,
    float* total_cost,
    int N,
    float P_ch_max,
    float P_dis_max,
    float SOC_init,
    float SOC_min,
    float SOC_max,
    float eta_ch,
    float eta_dis,
    float alpha_dis_min,
    float alpha_dis_max,
    float alpha_ch_min,
    float alpha_ch_max,
    float dt
) {
    int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= N) return;

    float soc = SOC_init;
    float cost = 0.0f;

    for (int t = 0; t < T; t++) {
        int idx = t * N + s;

        float p_ren  = pv[idx] + wind[idx];
        float p_load = base_load[idx] + dc[idx];
        float p_net  = p_load - p_ren;

        float soc_ratio = (soc - SOC_min) / (SOC_max - SOC_min);
        soc_ratio = clamp_device(soc_ratio, 0.0f, 1.0f);

        float alpha_dis = alpha_dis_min + (alpha_dis_max - alpha_dis_min) * soc_ratio;
        float alpha_ch  = alpha_ch_min  + (alpha_ch_max  - alpha_ch_min)  * (1.0f - soc_ratio);

        float batt_power = 0.0f;

        if (p_net > 0.0f && soc > SOC_min) {
            float max_discharge_by_soc = (soc - SOC_min) * eta_dis / dt;
            batt_power = alpha_dis * fminf(p_net, fminf(P_dis_max, max_discharge_by_soc));
            soc -= (batt_power / eta_dis) * dt;
        } else if (p_net < 0.0f && soc < SOC_max) {
            float surplus = -p_net;
            float max_charge_by_soc = (SOC_max - soc) / (eta_ch * dt);
            batt_power = -alpha_ch * fminf(surplus, fminf(P_ch_max, max_charge_by_soc));
            soc -= batt_power * eta_ch * dt;
        }

        soc = clamp_device(soc, SOC_min, SOC_max);

        float p_grid = fmaxf(0.0f, p_net - batt_power);
        cost += p_grid * d_price[t] * dt;
    }

    total_cost[s] = cost;
}

#endif
