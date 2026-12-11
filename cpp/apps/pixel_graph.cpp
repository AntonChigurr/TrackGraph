#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <numbers>
#include <stdexcept>
#include <vector>

namespace {
struct Hit {
    unsigned layer{};
    double r{}, z{}, phi{}, eta{};
};
struct Pair {
    unsigned source{}, target{}, kind{}, skips{};
};
constexpr double pi=std::numbers::pi;
constexpr double turn=2*pi;

bool compatible(const Hit& a,const Hit& b,const Pair& p) {
    const double radial=std::abs(b.r-a.r);
    const double longitudinal=std::abs(b.z-a.z);
    const double travel=std::hypot(radial,longitudinal);
    const double angular=std::abs(std::remainder(b.phi-a.phi,turn));
    const double eta=std::abs(b.eta-a.eta);
    if (travel<1. || angular>std::min(.23,.013+.0015*travel) || eta>(p.kind==2 ? .14 : .10)+.06*p.skips)
        return false;
    if (p.kind==1)
        return std::abs(b.z)>std::abs(a.z) && radial<.95*longitudinal+38.;
    if (p.kind==2)
        return (p.target<4 ? false : (b.z*(b.z-a.z)>0 && b.r>a.r-32.));
    return b.r>a.r;
}

int run(int argc,char** argv) {
    if (argc!=6) throw std::runtime_error("usage: trackgraph_pixel hits.txt pairs.txt edges.bin cap indexed|brute");
    const auto start=std::chrono::steady_clock::now();
    std::ifstream hit_file(argv[1]), pair_file(argv[2]);
    std::ofstream file(argv[3],std::ios::binary);
    if (!hit_file || !pair_file || !file) throw std::runtime_error("pixel input/output open failed");
    const std::uint64_t cap=std::stoull(argv[4]);
    const std::string mode=argv[5];
    if (mode!="indexed" && mode!="brute") throw std::runtime_error("invalid backend mode");
    std::vector<Hit> hits;
    std::array<std::vector<std::uint32_t>,18> layers;
    for (Hit h; hit_file>>h.layer>>h.r>>h.z>>h.phi>>h.eta;) {
        if (h.layer>=layers.size() || h.r<=0 || !std::isfinite(h.eta)) throw std::runtime_error("invalid hit");
        layers[h.layer].push_back(static_cast<std::uint32_t>(hits.size()));
        hits.push_back(h);
    }
    if (!hit_file.eof()) throw std::runtime_error("invalid hit row");
    constexpr int bins=96;
    std::array<std::array<std::vector<std::uint32_t>,bins>,18> indexed;
    auto phi_bin=[](double phi) {return std::clamp(static_cast<int>((phi+pi)*bins/turn),0,bins-1);};
    for (std::uint32_t i=0;i<hits.size();++i)
        indexed[hits[i].layer][phi_bin(hits[i].phi)].push_back(i);
    for(auto& layer:indexed)
        for(auto& bin:layer)
            std::sort(bin.begin(),bin.end(),[&](auto a,auto b){return hits[a].eta<hits[b].eta;});
    std::uint64_t total=0,examined=0;
    for(Pair p;pair_file>>p.source>>p.target>>p.kind>>p.skips;) {
        if (p.source>=p.target || p.target>=layers.size() || p.kind>2 || p.skips>1)
            throw std::runtime_error("invalid directed transition");
        for (auto u:layers[p.source]) {
            const auto visit=[&](std::uint32_t v) {
                ++examined;
                if (!compatible(hits[u],hits[v],p)) return;
                if (total>=cap) throw std::runtime_error("pixel edge cap exceeded");
                const std::array record{u,v,static_cast<std::uint32_t>(p.skips)};
                file.write(reinterpret_cast<const char*>(record.data()),sizeof(record));
                ++total;
            };
            if (mode=="brute") {
                for(auto v:layers[p.target]) visit(v);
            } else {
                const auto& h=hits[u];
                const double bound=(p.kind==2 ? .14 : .10)+.06*p.skips+1e-12;
                constexpr int half=4;
                const int center=phi_bin(h.phi);
                for (int offset=-half;offset<=half;++offset) {
                    const auto& bin=indexed[p.target][(center+offset+bins)%bins];
                    const auto first=std::lower_bound(bin.begin(),bin.end(),h.eta-bound,[&](auto v,double eta){return hits[v].eta<eta;});
                    for(auto it=first;it!=bin.end() && hits[*it].eta<=h.eta+bound;++it) visit(*it);
                }
            }
        }
    }
    if (!pair_file.eof() || !file) throw std::runtime_error("pixel transition or output error");
    const double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
    std::cout<<"{\"edges\":"<<total<<",\"examined\":"<<examined<<",\"native_ms\":"<<ms<<"}\n";
    return 0;
}
}
int main(int argc,char** argv) {
    try {return run(argc,argv);}
    catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
}
