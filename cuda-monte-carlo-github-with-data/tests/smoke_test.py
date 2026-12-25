"""Host-only smoke tests. Does not compile or run CUDA device code.

Requires Python dependencies plus a C++14 compiler (g++ by default).
The host-function extraction is deliberately limited to the source region
before run_one_case, allowing an environment without NVCC to check data and
scenario preparation. On a CUDA system, also build and run both binaries.
"""
import argparse
import csv
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def command(*args):
    subprocess.run([str(arg) for arg in args], cwd=ROOT, check=True)


def compile_host_harness(variant, work, compiler):
    source = (ROOT / "cuda" / variant / "microgrid_simulation.cu").read_text()
    host = source[source.index("struct SeasonTargets"):source.index("BenchmarkRow run_one_case")]
    includes = "\n".join(line for line in source.splitlines()
                         if line.startswith("#include <") and "cuda" not in line
                         and "device_launch_parameters" not in line)
    call = """
        std::vector<float> a,b,c,d;
        generate_scenarios_for_season(season, N, dt, pv, wind, a,b,c,d);
        std::vector<float> net(a.size());
        for (size_t i=0; i<a.size(); ++i) net[i]=(c[i]+d[i])-(a[i]+b[i]);
    """ if variant == "baseline" else """
        std::vector<float> net;
        generate_scenarios_for_season(season, N, dt, pv, wind, net);
    """
    harness = r'''
int main(int argc, char** argv) {
    const auto options = parse_options(argc, argv, "host");
    if (options.help) return 0;
    const int N=options.scenarios;
    const float dt=5.0f/60.0f;
    const auto price=load_price_30days(input_path(options.data_dir,"electricity_prices.csv"));
    std::ofstream out(options.output, std::ios::binary);
    if (!out || price.size()!=T) return 1;
    out.write(reinterpret_cast<const char*>(price.data()),price.size()*sizeof(float));
    for(int season=0;season<4;++season) {
        auto cfg=getSeasonTargets(season);
        auto pv=load_solar_day(input_path(options.data_dir,"solar.csv"),cfg.solar_date,season);
        auto wind=load_wind_day(input_path(options.data_dir,"wind.csv"),cfg.wind_date,season);
        if(pv.size()!=STEPS_PER_DAY || wind.size()!=STEPS_PER_DAY) return 2;
        HOST_CALL
        if(net.size()!=static_cast<size_t>(T)*N) return 3;
        for(float v:net) if(!std::isfinite(v)) return 4;
        out.write(reinterpret_cast<const char*>(net.data()),net.size()*sizeof(float));
    }
    return !out;
}
'''.replace("HOST_CALL", call)
    cpp = work / f"{variant}_host.cpp"
    cpp.write_text(includes + '\n#include "benchmark_cli.hpp"\n'
                   + "#define STEPS_PER_DAY 288\n#define NUM_DAYS 30\n#define T (STEPS_PER_DAY * NUM_DAYS)\n"
                   + host + harness)
    exe = work / f"{variant}_host"
    command(compiler, "-std=c++14", "-O3", "-I", ROOT/"cuda", cpp, "-o", exe)
    return exe


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, help="Use authorized real data instead of synthetic fixtures.")
    p.add_argument("--compiler", default=os.environ.get("CXX", "g++"))
    args=p.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        work=Path(tmp)
        data=args.data_dir.resolve() if args.data_dir else work/"demo"
        if not args.data_dir:
            command(sys.executable, ROOT/"scripts/create_demo_data.py", "--output-dir", data)
        cpu=work/"cpu"
        command(sys.executable,ROOT/"cpu/monte_carlo_baseline.py",
                "--scenarios","2","--data-dir",data,"--output-dir",cpu)
        with (cpu/"cpu_benchmark.csv").open() as f:
            rows=list(csv.DictReader(f))
        assert len(rows)==1 and int(rows[0]["total_simulations"])==8
        signatures=[]
        for variant in ["baseline","optimized"]:
            exe=compile_host_harness(variant,work,args.compiler)
            command(exe,"--help")
            output=work/f"{variant}.bin"
            command(exe,"--scenarios","2","--data-dir",data,"--output",output)
            signatures.append(output.read_bytes())
        assert signatures[0]==signatures[1], "Host-generated net-load arrays differ."
        print("PASS: CPU smoke test and host-generated net-load equality for both CUDA variants.")
        print("No GPU kernel execution or CUDA compilation was performed.")


if __name__=="__main__":
    main()
