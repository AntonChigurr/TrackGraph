#include "trackgraph/tracks.hpp"
#include <algorithm>
#include <cmath>
#include <functional>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>

using namespace trackgraph;
void check(bool value) {
    if (!value) throw std::runtime_error("track assembly assertion failed");
}
void rejects(auto action) {
    try { action(); } catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("invalid graph accepted");
}
struct ReferencePath { unsigned mask; double score; };
std::vector<ReferencePath> paths(std::size_t n,std::span<const ScoredEdge> edges,double penalties) {
    std::vector<ReferencePath> result;
    std::function<void(Index,unsigned,double)> visit=[&](Index u,unsigned mask,double score) {
        for (const auto& arc : edges) if (arc.edge.source==u) {
            const unsigned extended=mask|(1u<<arc.edge.target);
            result.push_back({extended,score+arc.weight-penalties});
            visit(arc.edge.target,extended,score+arc.weight);
        }
    };
    for (Index i=0;i<n;++i) visit(i,1u<<i,0);
    return result;
}
double exact(std::span<const ReferencePath> candidates,std::size_t index,unsigned used) {
    if (index==candidates.size()) return 0;
    auto best=exact(candidates,index+1,used);
    const auto& next=candidates[index];
    if (!(used&next.mask)) best=std::max(best,next.score+exact(candidates,index+1,used|next.mask));
    return best;
}
int main() try {
    const std::vector<std::uint64_t> ids{std::numeric_limits<std::uint64_t>::max(),2,3,4,5,6,7,8};
    for (auto algorithm : {Assembly::components,Assembly::greedy,Assembly::dp}) {
        check(assemble({}, {}, {},algorithm,.06).tracks.empty());
        check(assemble(std::span(ids).first(1),std::vector{1},{},algorithm,0).tracks.empty());
        auto simple=assemble(std::span(ids).first(4),std::vector{0,1,2,3},
                             std::vector<ScoredEdge>{{{0,1},1},{{1,2},1},{{2,3},1}},algorithm,.06);
        check(simple.tracks.size()==1 && simple.tracks[0].hit_ids.size()==4 &&
              simple.tracks[0].hit_ids[0]==ids[0] && simple.tracks[0].layers==std::vector{2,4,6,8});
        auto disjoint=assemble(std::span(ids).first(4),std::vector{0,0,1,1},
                               std::vector<ScoredEdge>{{{0,2},1},{{1,3},1}},algorithm,0);
        check(disjoint.tracks.size()==2 && disjoint.assignments.size()==4);
        rejects([&]{assemble(std::span(ids).first(2),std::vector{0,2},
                              std::vector<ScoredEdge>{{{0,1},1}},algorithm,0);});
        rejects([&]{assemble(std::span(ids).first(2),std::vector{0,1},
                              std::vector<ScoredEdge>{{{1,0},1}},algorithm,0);});
        rejects([&]{assemble(std::span(ids).first(2),std::vector{0,1},
                              std::vector<ScoredEdge>{{{0,1},1},{{0,1},1}},algorithm,0);});
    }
    const std::vector<int> pair_ranks{0,0,1,1};
    const std::vector<ScoredEdge> conflict{{{0,2},5},{{0,3},4},{{1,2},4}};
    auto reference=paths(4,conflict,0);
    const auto joint=exact(reference,0,0);
    const auto best_first=assemble(std::span(ids).first(4),pair_ranks,conflict,Assembly::dp,0);
    check(joint==8 && best_first.tracks.size()==1 && best_first.tracks[0].score==5);
    const auto component=assemble(std::span(ids).first(4),pair_ranks,conflict,Assembly::components,0);
    check(component.tracks.size()==1 && component.diagnostics.repeated_layers==1);
    const std::vector<ScoredEdge> ties{{{0,2},1},{{0,3},1}};
    for (auto algorithm : {Assembly::greedy,Assembly::dp}) {
        const auto first=assemble(std::span(ids).first(4),pair_ranks,ties,algorithm,0);
        const auto second=assemble(std::span(ids).first(4),pair_ranks,ties,algorithm,0);
        check(first.tracks[0].hit_ids==std::vector<std::uint64_t>{ids[0],ids[2]});
        check(first.tracks[0].hit_ids==second.tracks[0].hit_ids);
    }
    std::mt19937 rng(194713);
    const std::vector<int> ranks{0,0,1,1,2,2,3,3};
    for (int trial=0;trial<100;++trial) {
        std::vector<ScoredEdge> edges;
        for (Index a=0;a<8;++a) for (Index b=0;b<8;++b) {
            if (ranks[b]==ranks[a]+1 && rng()%4) edges.push_back({{a,b},static_cast<double>(rng()%4+1)});
        }
        const auto all=paths(8,edges,.5);
        unsigned used=0;
        const auto got=assemble(ids,ranks,edges,Assembly::dp,.5);
        for (const auto& track : got.tracks) {
            double best=0;
            for (const auto& path : all) if (!(path.mask&used)) best=std::max(best,path.score);
            check(std::abs(best-track.score)<1e-10);
            for (auto id : track.hit_ids) {
                unsigned bit=1u<<static_cast<unsigned>(std::ranges::find(ids,id)-ids.begin());
                check(!(used&bit));
                used|=bit;
            }
        }
        for (const auto& path : all) check((path.mask&used) || path.score<=0);
    }
    std::cout<<"100 independent residual-path enumerations and exact collection counterexample passed\n";
} catch (const std::exception& error) {
    std::cerr<<error.what()<<'\n';
    return 1;
}
