#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

int main(int argc,char** argv) {
    try {
        if (argc!=6) throw std::runtime_error("usage: pixel_select paths.bin utility.bin mask.bin hits width");
        const auto hits=std::stoull(argv[4]), width=std::stoull(argv[5]);
        if (width<2 || width>32 || hits>1000000) throw std::runtime_error("invalid shape");
        std::ifstream utility(argv[2],std::ios::binary|std::ios::ate), paths(argv[1],std::ios::binary|std::ios::ate);
        if (!utility || !paths) throw std::runtime_error("input open failed");
        const auto bytes=utility.tellg();
        if (bytes<0 || bytes%sizeof(double)!=0 || bytes/sizeof(double)>800000)
            throw std::runtime_error("invalid utility size");
        const auto count=static_cast<std::size_t>(bytes)/sizeof(double);
        if (paths.tellg()!=static_cast<std::streamoff>(count*width*sizeof(std::int32_t)))
            throw std::runtime_error("invalid path size");
        paths.seekg(0);
        utility.seekg(0);
        std::vector<double> score(count);
        std::vector<std::int32_t> path(count*width);
        if (!utility.read(reinterpret_cast<char*>(score.data()),bytes) ||
            !paths.read(reinterpret_cast<char*>(path.data()),static_cast<std::streamsize>(path.size()*sizeof(std::int32_t))))
            throw std::runtime_error("input read failed");
        if (std::any_of(score.begin(),score.end(),[](double x){return !std::isfinite(x);}) ||
            std::any_of(path.begin(),path.end(),[&](auto x){return x < -1 || (x >= 0 && static_cast<std::uint64_t>(x)>=hits);}))
            throw std::runtime_error("invalid score or hit");
        std::vector<std::uint32_t> order(count);
        std::iota(order.begin(),order.end(),0);
        std::stable_sort(order.begin(),order.end(),[&](auto a,auto b){return score[a]>score[b];});
        std::vector<unsigned char> occupied(hits),selected(count);
        for (auto row:order) {
            if (score[row]<=0.) break;
            const auto first=path.begin()+row*width, last=first+width;
            if (std::any_of(first,last,[&](auto x){return x>=0 && occupied[x];})) continue;
            for (auto it=first;it!=last;++it) if (*it>=0) occupied[*it]=1;
            selected[row]=1;
        }
        std::ofstream output(argv[3],std::ios::binary);
        output.write(reinterpret_cast<const char*>(selected.data()),static_cast<std::streamsize>(selected.size()));
        if (!output) throw std::runtime_error("output write failed");
        return 0;
    } catch(const std::exception& e) {std::cerr<<e.what()<<'\n'; return 1;}
}
