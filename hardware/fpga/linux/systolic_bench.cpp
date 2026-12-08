// Offline-packed SYS GEMM benchmark. No board access unless --run is supplied.
// Build: g++ -O2 -std=c++17 hardware/fpga/linux/systolic_bench.cpp -o build/systolic-bench
#include "device.hpp"
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <sstream>

using namespace cereals_linux;
namespace fs = std::filesystem;
struct Stage {
    std::string phase;
    std::vector<uint32_t> words;
    Frame input{}, expected{};
    size_t input_bytes = 0;
    bool output = false;
};
static std::vector<uint8_t> read_bytes(const fs::path& root, const std::string& name) {
    if (name.find('/') != std::string::npos || name.find("..") != std::string::npos)
        throw std::runtime_error("Invalid bundle filename");
    std::ifstream in(root/name, std::ios::binary | std::ios::ate);
    if (!in) throw std::runtime_error("Cannot read " + name);
    auto n = in.tellg();
    if (n < 0 || n > 32768) throw std::runtime_error("Invalid file size: " + name);
    std::vector<uint8_t> out(static_cast<size_t>(n)); in.seekg(0);
    if (!in.read(reinterpret_cast<char*>(out.data()), out.size()))
        throw std::runtime_error("Short read: " + name);
    return out;
}
template<class F> static int64_t timed(F operation) {
    auto begin = Clock::now(); operation();
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-begin).count();
}
int main(int argc, char** argv) {
    try {
        if (argc < 2 || std::string(argv[1]) == "--help") {
            std::cout << "systolic-bench BUNDLE [--run --firmware-sha256 HASH --clock-hz HZ --repeat N]\n"
                         "Default: validate files only; no device access. Verify manifest hashes first.\n"
                         "Timing excludes offline packing/unpacking and file I/O; weights reload each repeat.\n";
            return argc < 2 ? 2 : 0;
        }
        const fs::path root(argv[1]);
        bool run = false; std::string firmware; uint64_t hz = 0; int repetitions = 1;
        for (int i=2; i<argc; ++i) {
            std::string option(argv[i]);
            if (option == "--run") run = true;
            else if (i+1 < argc && option == "--firmware-sha256") firmware = argv[++i];
            else if (i+1 < argc && option == "--clock-hz") hz = std::stoull(argv[++i]);
            else if (i+1 < argc && option == "--repeat") repetitions = std::stoi(argv[++i]);
            else throw std::runtime_error("Unknown/incomplete option: " + option);
        }
        if (repetitions < 1 || repetitions > 10000) throw std::runtime_error("repeat must be 1..10000");
        std::ifstream plan(root/"plan.txt");
        if (!plan) throw std::runtime_error("Missing plan.txt");
        std::vector<Stage> stages; std::string line;
        while (std::getline(plan,line)) {
            Stage s; std::string binary,input,expected,extra; std::istringstream row(line);
            if (!(row>>s.phase>>binary>>input>>expected) || row>>extra)
                throw std::runtime_error("Malformed plan row");
            if (s.phase!="stage_a" && s.phase!="stage_b" && s.phase!="compute" && s.phase!="capture")
                throw std::runtime_error("Unknown phase");
            auto bytes = read_bytes(root,binary);
            if (bytes.empty() || bytes.size()%4) throw std::runtime_error("Invalid instruction binary");
            for (size_t i=0; i<bytes.size(); i+=4)
                s.words.push_back(uint32_t(bytes[i]) | uint32_t(bytes[i+1])<<8 |
                                  uint32_t(bytes[i+2])<<16 | uint32_t(bytes[i+3])<<24);
            if (input!="-") {
                auto data=read_bytes(root,input); s.input_bytes=data.size();
                if (data.size()!=288 && data.size()!=2304) throw std::runtime_error("Bad input frame size");
                std::copy(data.begin(),data.end(),s.input.begin());
            }
            if (expected!="-") {
                auto data=read_bytes(root,expected);
                if (data.size()!=2304) throw std::runtime_error("Bad output frame size");
                std::copy(data.begin(),data.end(),s.expected.begin()); s.output=true;
            }
            stages.push_back(std::move(s));
        }
        if (stages.empty()) throw std::runtime_error("Empty plan");
        if (!run) { std::cout<<"Validated "<<stages.size()<<" stages; no board access.\n"; return 0; }
        if (firmware.size()!=64 || firmware.find_first_not_of("0123456789abcdefABCDEF")!=std::string::npos || !hz)
            throw std::runtime_error("--run requires firmware SHA256 and expected clock; no programming is performed");
        Device d;  // takes the exclusive accelerator-client lock
        if (d.info.clock0_hz != hz || d.info.clock1_hz != hz)
            throw std::runtime_error("Driver-reported clocks differ from the requested benchmark identity");
        std::cout<<"{\"firmware_sha256_operator_supplied\":\""<<firmware
                 <<"\",\"clock0_hz\":"<<d.info.clock0_hz<<",\"clock1_hz\":"<<d.info.clock1_hz
                 <<",\"boundary\":\"offline-packed; host packing/unpacking excluded; weights reloaded\"}\n";
        for (int repetition=0; repetition<repetitions; ++repetition) {
            auto begin=Clock::now(); int64_t hardware_path=0; size_t checked=0;
            for (size_t i=0; i<stages.size(); ++i) {
                const auto& s=stages[i]; int64_t send=0,upload=0,execute=0,receive=0,verify=0;
                if (!(d.read(1)&1)) throw std::runtime_error("Accelerator not idle");
                if (s.input_bytes) send=timed([&]{d.send(s.input,s.input_bytes);});
                upload=timed([&]{
                    for (size_t j=0;j<s.words.size();++j) d.write(10+j,s.words[j]);
                    if (s.words.size()<8192) d.write(10+s.words.size(),0);
                    d.write(2,0); d.write(3,s.words.size());
                });
                execute=timed([&]{
                    auto before=d.read(6); d.write(0,3);
                    d.wait([&]{return d.read(6)!=before;},"SYS kernel completion");
                    if (d.read(6)!=before+1 || !(d.read(1)&1)) throw std::runtime_error("Unexpected completion");
                });
                if (s.output) {
                    Frame got; receive=timed([&]{got=d.receive();});
                    verify=timed([&]{
                        if (got!=s.expected) throw std::runtime_error("Whole-frame output mismatch at stage "+std::to_string(i));
                    }); checked+=got.size();
                }
                hardware_path+=send+upload+execute+receive;
                std::cout<<"{\"repeat\":"<<repetition<<",\"stage\":"<<i<<",\"phase\":\""<<s.phase
                         <<"\",\"send_ns\":"<<send<<",\"upload_ns\":"<<upload<<",\"execute_api_ns\":"<<execute
                         <<",\"receive_ns\":"<<receive<<",\"verify_ns\":"<<verify<<",\"bad_bytes\":0}\n";
            }
            auto elapsed=std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-begin).count();
            std::cout<<"{\"repeat_summary\":"<<repetition<<",\"phase_sum_ns\":"<<hardware_path
                     <<",\"elapsed_including_checks_and_logging_ns\":"<<elapsed<<",\"checked_bytes\":"<<checked<<"}\n";
        }
        return 0;
    } catch (const std::exception& e) { std::cerr<<"systolic-bench: "<<e.what()<<"\n"; return 2; }
}
