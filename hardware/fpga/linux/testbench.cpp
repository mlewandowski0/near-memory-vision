// One native C++ campaign; --emit exports the SAME scenarios for cocotb.
// Generated research/experiments/reports/vectors belong in build/, never in Git.
#include "device.hpp"
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <memory>
#include <random>
#include <sstream>
#include <thread>

using namespace cereals;
using namespace cereals_linux;
namespace fs = std::filesystem;
using Values = std::array<uint32_t, PIXELS>;
// Deployed HWH: design_1_hardware_accelerator_0_0 REDUCTION_WIDTH=32.
// Standalone RTL defaults to 24: replay must override it, not truncate board data.
constexpr unsigned REDUCTION_BITS = 32;

static std::string quote(const std::string& s) {
    std::string out = "\"";
    for (unsigned char c : s) {
        if (c == '"' || c == '\\') out += '\\';
        if (c == '\n') out += "\\n";
        else if (c < 32) throw std::runtime_error("Control character in report text");
        else out += char(c);
    }
    return out + '"';
}
static std::string html(const std::string& s) {
    std::string out;
    for (char c : s) {
        if (c == '&') out += "&amp;";
        else if (c == '<') out += "&lt;";
        else if (c == '>') out += "&gt;";
        else if (c == '"') out += "&quot;";
        else out += c;
    }
    return out;
}
template<class T> static void array_json(std::ostream& out, const T& a) {
    out << '[';
    size_t n = 0;
    for (auto x : a) out << (n++ ? "," : "") << uint64_t(x);
    out << ']';
}
static uint32_t mask(unsigned b) { return b == 32 ? ~0u : (1u << b) - 1; }
static Values filled(uint32_t x) { Values v; v.fill(x); return v; }
static Values pattern(unsigned seed) {
    std::mt19937 rng(seed);
    Values a;
    for (auto& x : a) x = rng();
    const uint32_t edge[] = {0, 1, ~0u, 0x80000000u, 0x7fffffffu, 0xaaaaaaaau, 0x55555555u};
    std::copy(std::begin(edge), std::end(edge), a.begin());
    return a;
}
static Values low(Values a, unsigned bits) { for (auto& x : a) x &= mask(bits); return a; }
static Values shifted(const Values& a, int dir) {
    Values b{};
    const int n = int(SIDE);
    for (int y = 0; y < n; ++y) for (int x = 0; x < n; ++x) {
        int yy = y + (dir == NEWS_NORTH) - (dir == NEWS_SOUTH);
        int xx = x + (dir == NEWS_WEST) - (dir == NEWS_EAST);
        if (yy >= 0 && yy < n && xx >= 0 && xx < n) b[y*n+x] = a[yy*n+xx];
    }
    return b;
}
static int clipped(int64_t acc) {
    // Exact 24-bit deployed accumulator wrap, then arithmetic >>6 and int8 clip.
    acc &= 0xffffff;
    if (acc & 0x800000) acc -= 0x1000000;
    int64_t scaled = acc >= 0 ? acc / 64 : -((-acc + 63) / 64);
    return int(std::clamp<int64_t>(scaled, -128, 127));
}

struct Action {
    std::string op;
    unsigned addr=0, bits=1, start=0;
    bool settle=true;
    Values values{};
    std::vector<uint32_t> words;
};
struct Scenario { std::string name, description; std::vector<Action> actions; };
struct Result { std::string name, description; unsigned checks=0, bad=0; };

// iob60 images (single-BRAM 10 x 10 with the io-boost changes) describe themselves in I/O register 16 (BUILD,
// [31:24] = 0x60) and report a removed instruction (SYS.STEP, PATCH.E, PATCH.HOPS: a one-cycle NOP) in register 17
// (REMOVED_OP: [31] sticky, [15:0] PC of the first one; a write clears it). The I/O window is at byte 0x9800.
constexpr unsigned IO_WORD = 0x9800 / 4, IO_BUILD = IO_WORD + 16, IO_REMOVED = IO_WORD + 17;

class Bench {
    fs::path output;
    std::string match;
    std::unique_ptr<Device> device;
    std::ofstream vectors, records;
    std::vector<Result> results;
    unsigned count=0;
    bool emitting;
    uint32_t build=0;                 // BUILD register (0 on images without it)

    void load(unsigned base, unsigned bits, const Values& values) {
        for (unsigned offset=0; offset<bits; offset+=8) {
            Frame f;
            for (size_t i=0; i<f.size(); ++i) f[i]=values[i]>>offset;
            device->send(f);
            std::vector<uint32_t> p{enc_setp()};
            for (unsigned b=0; b<std::min(8u,bits-offset); ++b) p.push_back(enc_ldg(base+offset+b,b));
            device->execute(p);
        }
    }
    Values read(unsigned base, unsigned bits) {
        Values values{};
        for (unsigned offset=0; offset<bits; offset+=8) {
            unsigned n=std::min(8u,bits-offset);
            std::vector<uint32_t> p{enc_setp()};
            for (unsigned b=0; b<n; ++b) p.push_back(enc_stg(base+offset+b,b));
            device->execute(p);
            Frame f=device->receive();
            for (size_t i=0; i<f.size(); ++i) values[i]|=(uint32_t(f[i])&mask(n))<<offset;
        }
        return values;
    }
    void health() {
        Frame f;
        for (size_t i=0; i<f.size(); ++i) f[i]=19*i+11*(i/SIDE)+7;
        device->load(960,f);
        if (device->store(960)!=f) throw std::runtime_error("DMA/LDG/STG health sentinel failed");
    }
    void serialize(const Scenario& s) {
        vectors << "{\"format\":1,\"side\":" << SIDE << ",\"reduction_bits\":" << REDUCTION_BITS << ",\"name\":" << quote(s.name) << ",\"description\":"
                << quote(s.description) << ",\"actions\":[";
        bool first=true;
        for (size_t i=0; i<s.actions.size(); ++i) {
            const auto& a=s.actions[i];
            if (a.op=="removed") continue;          // native-only check (I/O register)
            vectors << (first?"":",");
            first=false;
            vectors << "" << "{\"op\":" << quote(a.op) << ",\"addr\":" << a.addr
                    << ",\"bits\":" << a.bits << ",\"start\":" << a.start
                    << ",\"settle\":" << (a.settle?"true":"false");
            if (!a.words.empty()) { vectors << ",\"words\":"; array_json(vectors,a.words); }
            if (a.op=="load" || a.op=="check" || a.op=="output" || a.op=="send") {
                vectors << ",\"values\":"; array_json(vectors,a.values);
            }
            vectors << '}';
        }
        vectors << "]}\n";
        if (!vectors) throw std::runtime_error("Cannot write scenarios");
    }
public:
    bool iob60() const { return (build>>24)==0x60; }
    bool has_patch_move() const { return !iob60() || ((build>>5)&1); }
    bool has_systolic() const { return !iob60() || ((build>>4)&1); }
    Bench(fs::path path, bool emit, std::string filter, bool emit_iob60=false)
        :output(std::move(path)),match(std::move(filter)),emitting(emit) {
        // --emit --iob60 exports the iob60 campaign (no PATCH.E / SYS.STEP families, removed-word checks instead).
        if (emitting && emit_iob60) build=0x60000004u;
        if (!fs::create_directory(output)) throw std::runtime_error("Output must be a new directory");
        if (emitting) vectors.open(output/"scenarios.jsonl");
        else {
            records.open(output/"cases.jsonl");
            if (!records) throw std::runtime_error("Cannot open results");
            device=std::make_unique<Device>();
            std::cout << "PL0=" << device->info.clock0_hz << " PL1=" << device->info.clock1_hz << '\n';
            const auto pixels = device->probe_pixels();
            std::cout << "ARRAY " << SIDE << "x" << SIDE << " (frame " << pixels << " bytes)" << '\n';
            if (pixels != PIXELS)
                throw std::runtime_error("Image frame is " + std::to_string(pixels) + " bytes; this testbench is built for " +
                                         std::to_string(PIXELS) + " (CEREALS_PPA)");
            build=device->read(IO_BUILD);
            std::cout << "BUILD=0x" << std::hex << build << std::dec
                      << (iob60()?" (iob60: frame slots "+std::to_string(build&15)+", SYS.STEP "+(has_systolic()?"yes":"no")
                                  +", PATCH.E "+(has_patch_move()?"yes":"no")+")":" (no BUILD register)") << '\n';
            if (iob60()) {
                if (((build>>8)&0xff)!=SIDE) throw std::runtime_error("BUILD register PE side differs from CEREALS_PPA");
                device->write(IO_REMOVED,0);
            }
            health();
        }
    }
    void run(const Scenario& s) {
        if (s.name.find(match)==std::string::npos) return;
        if (emitting) { serialize(s); ++count; return; }
        if (count%32==0) health();
        Result r{s.name,s.description};
        for (size_t index=0; index<s.actions.size(); ++index) {
            const auto& a=s.actions[index];
            if (a.op=="load") load(a.addr,a.bits,a.values);
            else if (a.op=="run") device->execute(a.words,a.start);
            else if (a.op=="slot") device->write(8202+a.addr,a.start);
            else if (a.op=="wait") std::this_thread::sleep_for(std::chrono::milliseconds(1));
            else if (a.op=="removed") {
                // REMOVED_OP must hold the sticky flag and the PC of the first removed word, then clear on a write.
                const uint32_t v=device->read(IO_REMOVED);
                const uint32_t want=(1u<<31)|a.start;
                ++r.checks; if (v!=want) ++r.bad;
                device->write(IO_REMOVED,0);
                if (device->read(IO_REMOVED)!=0) ++r.bad;
                if (v!=want) std::cout << "REMOVED_OP=0x" << std::hex << v << " want 0x" << want << std::dec << '\n';
            }
            else if (a.op=="send") {
                Frame f; for (size_t i=0; i<f.size(); ++i) f[i]=a.values[i]; device->send(f,a.start);
            } else if (a.op=="check" || a.op=="output") {
                Values got;
                if (a.op=="check") got=read(a.addr,a.bits);
                else { auto f=device->receive(); std::copy(f.begin(),f.end(),got.begin()); }
                unsigned bad=0;
                for (size_t i=0; i<got.size(); ++i) if (got[i]!=a.values[i]) ++bad;
                ++r.checks; r.bad+=bad;
                if (bad) {
                    std::ofstream f(output/(s.name+"_check"+std::to_string(index)+".json"));
                    f << "{\"actual\":"; array_json(f,got); f << ",\"expected\":";
                    array_json(f,a.values); f << "}\n";
                }
            } else throw std::runtime_error("Unknown action");
        }
        if (!r.checks) throw std::runtime_error("Vacuous testcase");
        records << "{\"case\":" << quote(r.name) << ",\"description\":" << quote(r.description)
                << ",\"checks\":" << r.checks << ",\"bad_values\":" << r.bad << "}\n";
        records.flush(); results.push_back(r); ++count;
        std::cout << (r.bad?"FAIL ":"PASS ") << r.name << " bad_values=" << r.bad << std::endl;
    }
    int finish(const std::string& abort="") {
        if (emitting) {
            std::cout << "EXPORTED " << count << " scenarios\n";
            return count && abort.empty()?0:2;
        }
        unsigned failed=0;
        for (const auto& r:results) if (r.bad) ++failed;
        std::ofstream out(output/"report.html");
        out << "<!doctype html><meta charset=utf-8><title>CEREALS tests</title><style>"
               "body{font:15px system-ui;max-width:1200px;margin:2em auto}table{border-collapse:collapse;width:100%}"
               "th,td{padding:.5em;border-bottom:1px solid #ddd;text-align:left}.fail{color:#a00}"
               "</style><h1>CEREALS native FPGA test report</h1><p>Unchanged image, raw uploads; no PYNQ. PL0/PL1: "
            << device->info.clock0_hz << " / " << device->info.clock1_hz << " Hz; reducer " << REDUCTION_BITS << " bits (deployed HWH).</p><p>"
            << results.size()-failed << " passed; " << failed << " failed. "
            << (abort.empty()?"Finite selected campaign, not proof of no bugs.":"ABORTED: "+html(abort))
            << "</p><p>Each row is a testcase; mismatch counts are checked values, not distinct bugs. "
               "Memory checks compare all " << PIXELS << " PEs. Linux latency can mask cycle-level completion races. "
               "Queue/backpressure and earliest-unload contracts also require cocotb. Cold PL reload, "
               "physical corner/soak and full native application ports are not part of this finite run.</p>"
               "<table><tr><th>Testcase</th><th>Description</th><th>Checks</th><th>Result</th></tr>";
        for (const auto& r:results) out << "<tr><td>" << html(r.name) << "</td><td>" << html(r.description)
            << "</td><td>" << r.checks << "</td><td class=" << (r.bad?"fail":"pass") << ">"
            << (r.bad?"FAIL "+std::to_string(r.bad):"PASS") << "</td></tr>";
        out << "</table>";
        // QSTAT bit 13: sticky frame_err, set by any input frame whose TLAST is not at a full frame or one tile.
        const uint32_t qstat=device->read(7);
        const bool frame_err=(qstat>>13)&1;
        std::cout << "QSTAT=0x" << std::hex << qstat << std::dec << " frame_err=" << frame_err << '\n';
        std::ofstream(output/"summary.json") << "{\"passed\":" << results.size()-failed
            << ",\"failed\":" << failed << ",\"aborted\":" << (abort.empty()?"false":"true")
            << ",\"pl0_hz\":" << device->info.clock0_hz << ",\"pl1_hz\":" << device->info.clock1_hz
            << ",\"side\":" << SIDE << ",\"qstat\":" << qstat << ",\"frame_err\":" << frame_err << "}\n";
        std::cout << "REPORT " << output/"report.html" << '\n';
        return !abort.empty() || !count?2:(failed||frame_err)?1:0;
    }
    void final_health() { if (!emitting) health(); }
};

static void load(Scenario& s,unsigned addr,const Values& v,unsigned bits=32) { Action a; a.op="load";a.addr=addr;a.bits=bits;a.values=low(v,bits);s.actions.push_back(a); }
static void check(Scenario& s,unsigned addr,const Values& v,unsigned bits=32) { Action a;a.op="check";a.addr=addr;a.bits=bits;a.values=low(v,bits);s.actions.push_back(a); }
static void run(Scenario& s,std::vector<uint32_t> p,unsigned start=0,bool settle=true) { Action a;a.op="run";a.words=std::move(p);a.start=start;a.settle=settle;s.actions.push_back(a); }
static void slot(Scenario& s,unsigned addr,uint32_t value) { Action a;a.op="slot";a.addr=addr;a.start=value;s.actions.push_back(a); }
static void output(Scenario& s,const Values& v) { Action a;a.op="output";a.values=v;a.bits=8;s.actions.push_back(a); }
static void wait(Scenario& s) { Action a;a.op="wait";s.actions.push_back(a); }
static void removed(Scenario& s,unsigned pc) { Action a;a.op="removed";a.start=pc;s.actions.push_back(a); }
static uint32_t repeat(unsigned level,unsigned count,unsigned body) { return enc_raw(0,S_OP,6+level,count-1,body-1); }

static void arithmetic(Bench& b) {
    const auto a=pattern(0xc3ea1506), src=pattern(0x501), poison=filled(0xa596c369);
    const int ops[]={ALU_OR,ALU_AND,ALU_XOR,ALU_ADD,ALU_SUB,ALU_NEG,ALU_NOT,ALU_MOV};
    const char* names[]={"or","and","xor","add","sub","neg","not","mov"};
    for(unsigned width=1;width<=32;++width) for(unsigned op=0;op<8;++op) for(unsigned imm=0;imm<2;++imm) {
        Scenario s{std::string(imm?"si_":"s_")+names[op]+"_w"+std::to_string(width),"All-PE arithmetic; full 32-bit result, untouched upper planes and source preserved",{}};
        load(s,64,a);load(s,128,src);
        unsigned immediate=(width%5==0?0:width%5==1?1:width%5==2?511:width%5==3?512:1023);
        run(s,{enc_setp(),enc_raw(width-1,imm?SI_INSTR:S_INSTR,ops[op],64,imm?immediate:128)});
        Values expected=a;
        for(size_t i=0;i<a.size();++i) {
            uint32_t y=imm?immediate:src[i],v=0;
            switch(op) {case 0:v=a[i]|y;break;case 1:v=a[i]&y;break;case 2:v=a[i]^y;break;
            case 3:v=a[i]+y;break;case 4:v=a[i]-y;break;case 5:v=0-y;break;case 6:v=~y;break;case 7:v=y;break;}
            expected[i]=(a[i]&~mask(width))|(v&mask(width));
        }
        check(s,64,expected);check(s,128,src);b.run(s);
    }
    for(unsigned width=1;width<=32;++width) for(unsigned ext=0;ext<2;++ext) {
        Scenario s{std::string(ext?"sext":"abs")+"_w"+std::to_string(width),"Signed boundary operation; source unchanged and upper destination bits poisoned",{}};
        load(s,64,src);load(s,128,poison);
        run(s,{enc_setp(),enc_raw(width-1,S_OP,ext?5:4,128,64+(ext?width-1:0))});
        Values expected=poison;
        for(size_t i=0;i<src.size();++i) {
            uint32_t x=src[i]&mask(width),sign=(x>>(width-1))&1;
            uint32_t v=ext?(sign?mask(width):0):(sign?0-x:x);
            expected[i]=(poison[i]&~mask(width))|(v&mask(width));
        }
        check(s,128,expected);check(s,64,src);b.run(s);
    }
}

static void news(Bench& b) {
    auto a=pattern(0x4e455753),src=pattern(43);
    for(unsigned dir=0;dir<4;++dir) for(unsigned width=1;width<=32;++width) {
        Scenario s{"news_d"+std::to_string(dir)+"_w"+std::to_string(width),"One-pixel full-array shift, including every patch seam and zero-filled array edge",{}};
        load(s,64,a);load(s,128,src);
        run(s,{enc_setp(),enc_news(64,128,dir,width)});
        Values expected=a,v=shifted(src,dir);
        for(size_t i=0;i<a.size();++i) expected[i]=(a[i]&~mask(width))|(v[i]&mask(width));
        check(s,64,expected);check(s,128,src);b.run(s);
    }
    for(unsigned dir=0;dir<4;++dir) for(unsigned gap=0;gap<=8;++gap) for(unsigned width:{1u,2u}) {
        Scenario s{"west_then_d"+std::to_string(dir)+"_w"+std::to_string(width)+"_gap"+std::to_string(gap),"RTL-004: WEST followed by NEWS; explicitly named SETP spacing is a diagnostic control",{}};
        load(s,64,a);load(s,128,src);load(s,256,pattern(9));
        std::vector<uint32_t> p{enc_setp(),enc_news(64,128,NEWS_WEST,1)};
        for(unsigned g=0;g<gap;++g)p.push_back(enc_setp());
        p.push_back(enc_news(64,256,dir,width));run(s,p);
        Values expected=a,v=shifted(pattern(9),dir);
        for(size_t i=0;i<a.size();++i)expected[i]=(a[i]&~mask(width))|(v[i]&mask(width));
        check(s,64,expected);b.run(s);
    }
    for(unsigned corner=0;corner<4;++corner) for(unsigned width=1;width<=32;++width) {
        Scenario s{"patch_c"+std::to_string(corner)+"_w"+std::to_string(width),"Broadcast each patch's selected corner; patches contain distinct asymmetric inputs",{}};
        load(s,64,a);load(s,128,src);run(s,{enc_setp(),enc_bcast_patch(64,128,corner,width)});
        Values expected=a;
        for(unsigned y=0;y<SIDE;++y)for(unsigned x=0;x<SIDE;++x) {
            unsigned from=(y/6*6+(corner>=2?5:0))*SIDE+x/6*6+(corner%2?5:0);
            expected[y*SIDE+x]=(a[y*SIDE+x]&~mask(width))|(src[from]&mask(width));
        }
        check(s,64,expected);b.run(s);
    }
}

static void reductions(Bench& b) {
    auto source=pattern(0xd20032);
    for(unsigned width=1;width<=32;++width)for(unsigned op=0;op<4;++op)for(unsigned row=0;row<2;++row)for(unsigned pred=0;pred<3;++pred) {
        Scenario s{"reduce_o"+std::to_string(op)+"_w"+std::to_string(width)+"_row"+std::to_string(row)+"_p"+std::to_string(pred),"SUM/AND/OR/XOR; deployed 32-bit scalar width; global/all row slots; all/none/checker predicates; separate-launch slot observation",{}};
        Values predicate;
        for(size_t i=0;i<predicate.size();++i)predicate[i]=pred==0?1:pred==1?0:((i/SIDE+i%SIDE)&1);
        load(s,64,source);load(s,128,predicate,1);
        run(s,{enc_setp(),enc_movp(128),enc_raw(width-1,REDUCE_OP,op+4*row,20,64)});
        for(unsigned r=0;r<(row?PPA:1u);++r) {
            uint32_t expected=op==1?mask(width):0;
            for(size_t i=row?r*TILE_BYTES:0;i<(row?(r+1)*TILE_BYTES:PIXELS);++i)if(predicate[i]) {
                uint32_t x=source[i]&mask(width);
                if(op==0)expected+=x;else if(op==1)expected&=x;else if(op==2)expected|=x;else expected^=x;
            }
            expected&=mask(REDUCTION_BITS);
            run(s,{enc_setp(),enc_bcast_pe(256,20+r,32)});check(s,256,filled(expected));
        }
        b.run(s);
    }
    for(unsigned width:{1u,2u,8u,16u,31u,32u})for(unsigned value:{0u,1u}) {
        Scenario s{"reduce_bcast_w"+std::to_string(width)+"_lsb"+std::to_string(value),"RTL-001: poisoned slot, truly adjacent REDUCE/BCAST, then separate-launch control",{}};
        Values input{};input[17]=value;load(s,64,input);load(s,256,filled(0xa5a5a5a5));slot(s,20,value^1);
        run(s,{enc_setp(),enc_reduce_sum_slot(20,64,width),enc_bcast_pe(256,20,32)});check(s,256,filled(value));
        run(s,{enc_setp(),enc_bcast_pe(256,20,32)});check(s,256,filled(value));b.run(s);
    }
}

static void loops(Bench& b) {
    for(unsigned level=0;level<2;++level)for(unsigned n:{1u,2u,7u,1024u}) {
        Scenario s{"repeat_l"+std::to_string(level)+"_n"+std::to_string(n),"REPEAT minimum/maximum count, zero stride, carry reset and exact loop exit",{}};
        load(s,64,filled(0),16);
        run(s,{enc_setp(),repeat(level,n,1),enc_repeat_strides(0,0),enc_raw(15,SI_INSTR,ALU_ADD,64,1)});
        check(s,64,filled(n),16);b.run(s);
    }
    for(int stride:{-8,0,8})for(unsigned immediate:{0u,1u}) {
        Scenario s{"repeat_stride"+std::to_string(stride)+"_imm"+std::to_string(immediate),"Signed address strides; memory sources stride, immediate constants do not",{}};
        for(unsigned i=0;i<4;++i){load(s,64+8*i,filled(i+17),8);load(s,256+8*i,filled(0xa5),8);}
        unsigned rd=stride<0?280:256,rs=stride<0?88:64;
        run(s,{enc_setp(),repeat(0,4,1),enc_repeat_strides(stride,stride),immediate?enc_movi(rd,91,8):enc_mov(rd,rs,8)});
        for(unsigned i=0;i<4;++i)check(s,256+8*i,filled(stride==0&&i>0?0xa5:immediate?91:i+17),8);
        b.run(s);
    }
    {
        Scenario s{"repeat_nested","L1 outer and L0 inner address offsets accumulate; six independent output windows",{}};
        for(unsigned i=0;i<6;++i){load(s,64+8*i,filled(21+i),8);load(s,256+8*i,filled(0xa5),8);}
        run(s,{enc_setp(),repeat(1,2,3),enc_repeat_strides(24,24),repeat(0,3,1),enc_repeat_strides(8,8),enc_mov(256,64,8)});
        for(unsigned i=0;i<6;++i)check(s,256+8*i,filled(21+i),8);
        b.run(s);
    }
    for(unsigned n:{1u,2u,4u}) {
        Scenario s{"reduce_repeat_n"+std::to_string(n),"REDUCE at loop end; distinct input/result slot strides, exact values in every written slot",{}};
        for(unsigned i=0;i<n;++i){Values v{};v[i*SIDE+7]=31+i;load(s,64+8*i,v,8);slot(s,20+i,0x123456);}
        run(s,{enc_setp(),repeat(0,n,1),enc_repeat_strides(1,8),enc_reduce_sum_slot(20,64,8)});
        for(unsigned i=0;i<n;++i){run(s,{enc_setp(),enc_bcast_pe(256,20+i,32)});check(s,256,filled(31+i));}b.run(s);
    }
    for(unsigned addr:{0u,992u})for(unsigned start:{0u,8189u}) {
        Scenario s{"boundary_a"+std::to_string(addr)+"_pc"+std::to_string(start),"First/last legal 32-bit scratchpad window, exact-zero NOP and IMEM end 8192",{}};
        load(s,addr,filled(0xa5a5a5a5));run(s,{enc_setp(),0,enc_movi(addr,511,32)},start);check(s,addr,filled(511));b.run(s);
    }
}

static void capture(Bench& b) {
    auto input=low(pattern(0xca971206),8);
    for(unsigned first:{1u,2u})for(unsigned second:{1u,2u})for(unsigned gap:{0u,1u,2u,8u,32u}) {
        Scenario s{"capture_"+std::to_string(first)+"_"+std::to_string(second)+"_gap"+std::to_string(gap),"RTL-002: exactly-once second store; all output bits initialized; explicit post-body drain isolates capture ownership",{}};
        load(s,0,filled(0),8);load(s,64,input,8);
        std::vector<uint32_t> clear{enc_setp()};for(int bit=0;bit<8;++bit)clear.push_back(enc_stg(bit,bit));run(s,clear);
        std::vector<uint32_t> p{enc_setp(),enc_raw(0,S_OP,first,64,0)};
        for(unsigned g=0;g<gap;++g)p.push_back(enc_setp());
        p.push_back(enc_raw(0,S_OP,second,65,1));
        run(s,p,0,false);wait(s);output(s,low(input,2));b.run(s);
    }
    for(unsigned drain:{0u,1u}) {
        Scenario s{"terminal_async_drain"+std::to_string(drain),"RTL-003: terminal async store then unload; Linux latency may mask earliest-edge failure; explicit-drain control labeled",{}};
        load(s,0,filled(0),8);load(s,64,input,8);
        std::vector<uint32_t> clear{enc_setp()};for(int bit=0;bit<8;++bit)clear.push_back(enc_stg(bit,bit));run(s,clear);
        run(s,{enc_setp(),enc_raw(0,S_OP,2,64,0)},0,false);if(drain)wait(s);output(s,low(input,1));b.run(s);
    }
}

static void type2(Bench& b) {
    Values a,src,old;
    for(unsigned i=0;i<PIXELS;++i) {
        unsigned pe=(i/SIDE%6)*6+i%6,lane=pe%4,group=pe/4;
        a[i]=uint8_t(lane==0?127:lane==1?-128:int((13*(i/TILE_BYTES)+17*(i%SIDE/6)+11*group)%31)-15);
        src[i]=uint8_t(lane<2?127:lane==2?3:-2);old[i]=uint8_t(19*i+7);
    }
    for(unsigned group=0;group<9;++group)for(unsigned n:{1u,2u,17u,256u,1024u}) {
        Scenario s{"type2_g"+std::to_string(group)+"_mac"+std::to_string(n),"Packed IMPORT, repeated signed MAC, 24-bit wrap, rounding/saturation, adjacent SCALE_CLIP/EXPORT; other lanes poisoned",{}};
        load(s,64,a,8);load(s,128,src,8);load(s,192,old,8);
        std::vector<uint32_t> p{enc_setp(),enc_t2_import(400,64),enc_t2_import(420,128),enc_t2_import(440,192),enc_t2_start(),repeat(0,n,1),enc_repeat_strides(0,0),enc_t2_mac(400+group,420+group),enc_t2_scale_clip(440+group),enc_t2_export(256,440)};
        run(s,p);Values expected=old;
        for(unsigned i=0;i<PIXELS;++i)if(((i/SIDE%6)*6+i%6)/4==group)
            expected[i]=uint8_t(clipped(32+int64_t(n)*int(int8_t(a[i]))*int(int8_t(src[i]))));
        check(s,256,expected,8);b.run(s);
    }
    for(unsigned repl:{0u,1u}) {
        Scenario s{"import_roundtrip_repl"+std::to_string(repl),"Deployed corner-turn style 0 IMPORT/IMPORT.REPL and EXPORT with asymmetric full-frame input",{}};
        load(s,64,a,8);run(s,{enc_setp(),repl?enc_t2_import_repl(400,64):enc_t2_import(400,64),enc_t2_export(256,400)});check(s,256,a,8);b.run(s);
    }
    {
        // Back-to-back corner turns outrun the prefetcher, so some complete under a
        // fetch_wait; the staged index once slid through those bubbles and zeroed the
        // final packed word / plane (fixed 2026-09-30 in patch_2b.sv).
        Scenario s{"import_export_back_to_back6","Six consecutive IMPORTs then six EXPORTs of distinct asymmetric frames; every word/plane survives fetch_wait completions",{}};
        std::vector<Values> in(6);std::vector<uint32_t> p{enc_setp()};
        for(unsigned r=0;r<6;++r){in[r]=pattern(0xb2b000+r);load(s,64+8*r,in[r],8);p.push_back(enc_t2_import(400+9*r,64+8*r));}
        for(unsigned r=0;r<6;++r)p.push_back(enc_t2_export(500+8*r,400+9*r));
        run(s,p);for(unsigned r=0;r<6;++r)check(s,500+8*r,in[r],8);b.run(s);
    }
}

// iob60: removed instructions retire as one-cycle NOPs: nothing in memory changes, the next word runs, and
// REMOVED_OP names the first removed word's PC.
struct RemovedCase { std::string name; std::vector<uint32_t> words; unsigned first_removed_pc; };
static void removed_words(Bench& b,const char* family,const std::vector<RemovedCase>& cases) {
    const auto src=pattern(0x9a7c4f),old=pattern(0x01d0e6),poison=filled(0xa596c369);
    for(const auto& [name,words,pc]:cases) {
        Scenario s{std::string("removed_")+family+"_"+name,"iob60: a removed instruction is a reported NOP: memory unchanged, the next instruction runs, REMOVED_OP holds the PC",{}};
        load(s,64,src);load(s,128,old);load(s,256,poison);
        std::vector<uint32_t> p{enc_setp()};
        p.insert(p.end(),words.begin(),words.end());
        p.push_back(enc_raw(31,S_INSTR,ALU_MOV,256,64));        // the next instruction still runs
        run(s,p);
        check(s,64,src);check(s,128,old);check(s,256,src);removed(s,pc);b.run(s);
    }
}

static void patch_move(Bench& b) {
    if(!b.has_patch_move()) {
        removed_words(b,"patch_move",{{"hops",{enc_patch_hops(2)},1},{"patch_e_w8",{enc_patch_e(128,64,8)},1},
                                      {"hops_then_patch_e_w32",{enc_patch_hops(3),enc_patch_e(128,64,32)},1}});
        return;
    }
    const auto src=pattern(0x9a7c4e),old=pattern(0x01d0e5);
    // 8 x 8 keeps the deployed hop set; larger arrays add PPA-1 (the last patch still receives data) and PPA.
    std::vector<unsigned> hop_set{1u,2u,3u,8u};
    if(PPA!=8){hop_set.push_back(PPA-1);hop_set.push_back(PPA);}
    for(unsigned hops:hop_set)for(unsigned width:{1u,8u,32u})for(unsigned pred=0;pred<2;++pred) {
        Scenario s{"patch_e_k"+std::to_string(hops)+"_w"+std::to_string(width)+"_p"+std::to_string(pred),"PATCH.HOPS/PATCH.E: planes move k whole patches east, zeros enter west; all/checker predicate keeps inactive destinations; source preserved",{}};
        Values predicate;
        for(unsigned i=0;i<PIXELS;++i)predicate[i]=pred==0?1:((i/SIDE+i%SIDE)&1);
        load(s,64,src);load(s,128,old);load(s,256,predicate,1);
        run(s,{enc_setp(),enc_movp(256),enc_patch_hops(int(hops)),enc_patch_e(128,64,int(width))});
        Values expected=old;
        for(unsigned y=0;y<SIDE;++y)for(unsigned x=0;x<SIDE;++x) {
            unsigned i=y*SIDE+x;if(!predicate[i])continue;
            uint32_t moved=x>=6*hops?src[y*SIDE+x-6*hops]:0;
            expected[i]=(old[i]&~mask(width))|(moved&mask(width));
        }
        check(s,128,expected);check(s,64,src);b.run(s);
    }
}

static void systolic(Bench& b) {
    if(!b.has_systolic()) {
        // SYS.INIT is START, an ordinary Type-2 op in this build: the first removed word is the STEP at PC 2.
        removed_words(b,"systolic",{{"sys_step",{enc_raw(1,7,6,301,101)},1},
                                    {"sys_step_after_init",{enc_raw(1,7,1,300,100),enc_raw(1,7,6,301,101)},2}});
        return;
    }
    for(unsigned k:{1u,2u,8u,9u,33u}) {
        // N x N output, N = 2 * PPA (2 x 2 per patch); K + PPA steps, K + PPA + 1 staged frames.
        constexpr unsigned N=2*PPA;
        Scenario s{"sys_gemm_k"+std::to_string(k),"Physical DMA-loaded skewed edge staging; SYS.INIT/REPEAT STEP/DRAIN; independent "+std::to_string(N)+"x"+std::to_string(N)+" integer matrix product",{}};
        std::mt19937 rng(0x5a000+k);std::vector<int> a(N*k),bb(k*N);
        for(auto& x:a)x=int(rng()%17)-8;
        for(auto& x:bb)x=int(rng()%17)-8;
        for(unsigned t=0;t<k+PPA+1;++t) {
            Values av{},bv{};
            for(unsigned py=0;py<PPA;++py)for(unsigned px=0;px<PPA;++px) {
                int ka=int(t)-1-int(py),kb=int(t)-1;uint32_t aw=0,bw=0;
                if(px==0&&ka>=0&&ka<int(k))aw=uint8_t(a[2*py*k+ka])|(uint32_t(uint8_t(a[(2*py+1)*k+ka]))<<8);
                if(py==0&&kb>=0&&kb<int(k))bw=uint8_t(bb[kb*N+2*px])|(uint32_t(uint8_t(bb[kb*N+2*px+1]))<<8);
                for(unsigned pe=0;pe<36;++pe){unsigned i=(py*6+pe/6)*SIDE+px*6+pe%6;av[i]=pe<32?(aw>>pe)&1:0;bv[i]=pe<32?(bw>>pe)&1:0;}
            }
            load(s,100+t,av,1);load(s,300+t,bv,1);
        }
        load(s,800,filled(0),1);
        run(s,{enc_setp(),enc_raw(1,7,1,300,100),repeat(0,k+PPA,1),enc_repeat_strides(1,1),enc_raw(1,7,6,301,101),enc_t2_scale_clip(800)});
        Values expected{};
        for(unsigned py=0;py<PPA;++py)for(unsigned px=0;px<PPA;++px) {
            uint32_t word=0;
            for(unsigned lane=0;lane<4;++lane) {
                int64_t sum=32;unsigned y=2*py+(lane>>1),x=2*px+(lane&1);
                for(unsigned z=0;z<k;++z)sum+=a[y*k+z]*bb[z*N+x];
                word|=uint32_t(uint8_t(clipped(sum)))<<(8*lane);
            }
            for(unsigned pe=0;pe<36;++pe)expected[(py*6+pe/6)*SIDE+px*6+pe%6]=pe<32?(word>>pe)&1:0;
        }
        check(s,800,expected,1);b.run(s);
    }
}

static void extras(Bench& b) {
    auto a=pattern(0x9e1),src=pattern(0x9e2),poison=filled(0xa596c369);
    for(unsigned pred=0;pred<4;++pred)for(unsigned op=0;op<9;++op) {
        Values p,q,expected;
        for(unsigned i=0;i<PIXELS;++i){p[i]=pred==0?1:pred==1?0:pred==2?((i/SIDE+i%SIDE)&1):(i%197==0);q[i]=src[i]&1;}
        Scenario s{"extra_pred_p"+std::to_string(pred)+"_op"+std::to_string(op),"P/MOVP/INVP/SETP/ORP/ANDP/XORP/EVALP and architectural STP readout; all/none/checker/sparse state",{}};
        // STP is predicated: false lanes retain their old destination bit.
        // Initialize bit zero to 0 so the predicate readout is non-vacuous.
        load(s,64,p,1);load(s,128,q,1);load(s,256,filled(0xa4),8);
        std::vector<uint32_t> words{enc_setp(),enc_movp(64)};
        if(op==1)words.push_back(enc_raw(1,P_OP,2,0,0));
        else if(op==2)words.push_back(enc_setp());
        else if(op<6&&op>=3)words.push_back(enc_raw(1,P_OP,8+op-3,0,128));
        else if(op>=6)words.push_back(enc_raw(1,P_OP,4+op-6,64,128));
        words.push_back(enc_raw(1,P_OP,15,0,256));run(s,words);
        for(unsigned i=0;i<PIXELS;++i){unsigned v=op==0?p[i]:op==1?!p[i]:op==2?1:(op==3||op==6)?p[i]|q[i]:(op==4||op==7)?p[i]&q[i]:p[i]^q[i];expected[i]=0xa4|v;}
        check(s,256,expected,8);b.run(s);
    }
    for(unsigned op=0;op<3;++op)for(unsigned m1:{0u,1u,0x15u,0x2au,63u})for(unsigned m2:{0u,1u,0x15u,0x2au,63u}) {
        Scenario s{"extra_pi_o"+std::to_string(op)+"_r"+std::to_string(m1)+"_c"+std::to_string(m2),"PI replaces predicate with row/column immediate OR/AND/XOR; every patch repeats the same 6x6 mask",{}};
        load(s,256,filled(0xa4),8);run(s,{enc_setp(),enc_raw(1,PI_OP,op,m1,m2),enc_raw(1,P_OP,15,0,256)});
        Values expected;for(unsigned i=0;i<PIXELS;++i){unsigned x=(m1>>(i/SIDE%6))&1,y=(m2>>(i%6))&1;expected[i]=0xa4|(op==0?x|y:op==1?x&y:x^y);}
        check(s,256,expected,8);b.run(s);
    }
    for(unsigned old_bit:{0u,1u}) {
        Scenario s{"extra_stp_merge_old"+std::to_string(old_bit),"STP writes 1 to active PEs and preserves inactive PEs; both old destination bits and untouched upper planes",{}};
        Values p,expected;for(unsigned i=0;i<PIXELS;++i){p[i]=(i/SIDE+i%SIDE)&1;expected[i]=0xa4|(p[i]?1:old_bit);}
        load(s,64,p,1);load(s,256,filled(0xa4|old_bit),8);
        run(s,{enc_setp(),enc_movp(64),enc_raw(1,P_OP,15,0,256)});check(s,256,expected,8);b.run(s);
    }
    for(unsigned pred=0;pred<4;++pred)for(unsigned width:{1u,8u,32u}) {
        Values p,expected=poison;for(unsigned i=0;i<PIXELS;++i)p[i]=pred==0?1:pred==1?0:pred==2?((i/SIDE+i%SIDE)&1):(i%197==0);
        Scenario s{"extra_masked_add_p"+std::to_string(pred)+"_w"+std::to_string(width),"Predicate-gated ADD preserves inactive PEs and upper destination planes; carry starts independently",{}};
        load(s,64,src);load(s,128,p,1);load(s,256,poison);run(s,{enc_setp(),enc_movp(128),enc_add(256,64,width)});
        for(unsigned i=0;i<PIXELS;++i)if(p[i])expected[i]=(poison[i]&~mask(width))|((poison[i]+src[i])&mask(width));
        check(s,256,expected);b.run(s);
    }
    for(unsigned width:{1u,8u,32u})for(unsigned port=0;port<2;++port)for(int op:{ALU_ADD,ALU_SUB,ALU_XOR}) {
        Scenario s{"extra_h2_w"+std::to_string(width)+"_port"+std::to_string(port)+"_op"+std::to_string(op),"Raw MOV then adjacent ADD/SUB/XOR consuming either scratchpad read port; no automatic filler",{}};
        load(s,64,a);load(s,128,src);load(s,256,poison);
        run(s,{enc_setp(),enc_mov(256,64,width),enc_raw(width-1,S_INSTR,op,port?128:256,port?256:128)});
        Values expected=port?src:poison;
        for(unsigned i=0;i<PIXELS;++i){uint32_t x=port?src[i]:a[i],y=port?a[i]:src[i],v=op==ALU_ADD?x+y:op==ALU_SUB?x-y:x^y;expected[i]=(expected[i]&~mask(width))|(v&mask(width));}
        check(s,port?128:256,expected);b.run(s);
    }
    for(unsigned width:{1u,8u,32u}) {
        Scenario s{"extra_h2_repeat_w"+std::to_string(width),"Raw MOV/ADD pair inside REPEAT; four strided destinations, including first and final loop iterations",{}};
        load(s,64,a);load(s,128,src);for(unsigned i=0;i<4;++i)load(s,256+32*i,poison);
        run(s,{enc_setp(),repeat(0,4,2),enc_repeat_strides(32,0),enc_mov(256,64,width),enc_add(256,128,width)});
        Values expected=poison;for(unsigned i=0;i<PIXELS;++i)expected[i]=(poison[i]&~mask(width))|((a[i]+src[i])&mask(width));
        for(unsigned i=0;i<4;++i)check(s,256+32*i,expected);
        b.run(s);
    }
    // LDG.TILE's tile field is 3 bits: bands 0-7 only, also at 10 x 10 (bands 8-9 are unreachable).
    for(unsigned tile:{0u,1u,8u})for(unsigned gap:{0u,1u,2u,8u}) {
        Scenario s{"extra_async_ldg_tile"+std::to_string(tile)+"_gap"+std::to_string(gap),"Audit capture data while LDG runs; tile=0 full frame, tile=1/8 TLAST-typed tiles 0/7; also verify loaded plane",{}};
        auto input=low(a,8),incoming=low(src,8);load(s,0,filled(0),8);load(s,64,input,8);load(s,256,filled(0xa5),8);
        std::vector<uint32_t> clear{enc_setp()};for(unsigned bit=0;bit<8;++bit)clear.push_back(enc_stg(bit,bit));run(s,clear);
        Action send;send.op="send";send.bits=8;send.values=incoming;send.start=tile?TILE_BYTES:PIXELS;s.actions.push_back(send);
        std::vector<uint32_t> words{enc_setp(),enc_raw(0,S_OP,2,64,0)};
        for(unsigned i=0;i<gap;++i)words.push_back(enc_setp());
        words.push_back(tile?enc_ldg_tile(256,0,tile-1):enc_ldg(256,0));run(s,words,0,false);wait(s);output(s,low(input,1));
        Values expected;for(unsigned i=0;i<PIXELS;++i){unsigned from=tile?(i/SIDE%6)*SIDE+(tile-1)*6+i%6:i;expected[i]=0xa4|(incoming[from]&1);}
        check(s,256,expected,8);b.run(s);
    }
    for(unsigned width:{1u,2u,8u,32u}) {
        Scenario s{"extra_news_west_inplace_w"+std::to_string(width),"Previously fixed WEST in-place latch/seams; source equals destination",{}};
        load(s,64,a);run(s,{enc_setp(),enc_news(64,64,NEWS_WEST,width)});auto expected=a,v=shifted(a,NEWS_WEST);
        for(unsigned i=0;i<PIXELS;++i)expected[i]=(a[i]&~mask(width))|(v[i]&mask(width));
        check(s,64,expected);b.run(s);
    }
    for(unsigned width:{1u,2u}) {
        Scenario s{"extra_news_repeat_w"+std::to_string(width),"RTL-004 across repeated WEST/NORTH pairs; minimum-width hazard and two-bit control",{}};
        load(s,64,a);load(s,128,src);load(s,256,poison);
        run(s,{enc_setp(),repeat(0,3,2),enc_repeat_strides(0,0),enc_news(256,64,NEWS_WEST,width),enc_news(256,128,NEWS_NORTH,width)});
        auto expected=poison,v=shifted(src,NEWS_NORTH);for(unsigned i=0;i<PIXELS;++i)expected[i]=(poison[i]&~mask(width))|(v[i]&mask(width));
        check(s,256,expected);b.run(s);
    }
}

int main(int argc,char** argv) {
    fs::path output;bool emit=false,emit_iob60=false;std::string match;
    try {
        for(int i=1;i<argc;++i) {
            std::string arg=argv[i];
            if(arg=="--emit")emit=true;
            else if(arg=="--iob60")emit_iob60=true;
            else if(arg=="--output"&&i+1<argc)output=argv[++i];
            else if(arg=="--match"&&i+1<argc)match=argv[++i];
            else throw std::runtime_error("Usage: testbench --output NEW_DIR [--emit [--iob60]] [--match substring]");
        }
        if(output.empty())throw std::runtime_error("Missing --output");
        Bench bench(output,emit,match,emit_iob60);
        try { arithmetic(bench);news(bench);reductions(bench);loops(bench);capture(bench);type2(bench);patch_move(bench);systolic(bench);extras(bench);bench.final_health(); }
        catch(const std::exception& e){return bench.finish(e.what());}
        return bench.finish();
    }catch(const std::exception& e){std::cerr<<"STOP "<<e.what()<<'\n';return 2;}
}
