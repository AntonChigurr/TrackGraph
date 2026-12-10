#include "trackgraph/tracks.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numeric>
#include <set>
#include <stdexcept>

namespace trackgraph {
namespace {
constexpr auto none = std::numeric_limits<Index>::max();
class Components {
    std::vector<Index> parent_;
    std::vector<std::size_t> sizes_;
public:
    explicit Components(std::size_t n) : parent_(n), sizes_(n,1) {
        std::iota(parent_.begin(),parent_.end(),Index{0});
    }
    Index root(Index v) {
        while (v != parent_[v]) {
            parent_[v] = parent_[parent_[v]];
            v = parent_[v];
        }
        return v;
    }
    void connect(Index a, Index b) {
        a = root(a);
        b = root(b);
        if (a == b) return;
        if (sizes_[a] < sizes_[b]) std::swap(a,b);
        parent_[b] = a;
        sizes_[a] += sizes_[b];
    }
};
std::vector<TrackCandidate> components(std::span<const int> ranks, std::span<const ScoredEdge> edges) {
    Components sets(ranks.size());
    for (const auto& item : edges) sets.connect(item.edge.source,item.edge.target);
    std::vector<TrackCandidate> partitions(ranks.size());
    for (Index i=0; i<ranks.size(); ++i) {
        if (ranks[i]>=0) partitions[sets.root(i)].nodes.push_back(i);
    }
    for (const auto& [edge,weight] : edges) partitions[sets.root(edge.source)].score += weight;
    std::erase_if(partitions,[](const auto& track){return track.nodes.size()<2;});
    for (auto& candidate : partitions) {
        std::ranges::sort(candidate.nodes,[&](Index a,Index b) {
            return std::pair{ranks[a],a}<std::pair{ranks[b],b};
        });
    }
    return partitions;
}
std::vector<TrackCandidate> greedy(std::size_t n, std::span<const ScoredEdge> edges) {
    std::vector<Index> order(edges.size());
    std::iota(order.begin(),order.end(),Index{0});
    std::ranges::sort(order,[&](Index a,Index b) {
        if (edges[a].weight != edges[b].weight) return edges[a].weight>edges[b].weight;
        return a<b;
    });
    std::vector<Index> previous(n,none), next(n,none);
    for (Index i : order) {
        auto [a,b] = edges[i].edge;
        if (next[a]!=none || previous[b]!=none) continue;
        next[a]=i;
        previous[b]=a;
    }
    std::vector<TrackCandidate> result;
    for (Index start=0;start<n;++start) {
        if (previous[start]!=none || next[start]==none) continue;
        TrackCandidate track{{start},0};
        for (Index u=start;next[u]!=none;) {
            const auto& arc=edges[next[u]];
            u=arc.edge.target;
            track.nodes.push_back(u);
            track.score+=arc.weight;
        }
        result.push_back(std::move(track));
    }
    return result;
}
std::vector<TrackCandidate> dp(std::span<const int> ranks,std::span<const ScoredEdge> edges,
                               TrackScore penalties,TrackDiagnostics& stats) {
    const auto n=ranks.size();
    std::vector<std::vector<Index>> out(n),in(n);
    std::array<std::vector<Index>,4> layers, dirty;
    for (Index u=0;u<n;++u) if (ranks[u]>=0) layers[ranks[u]].push_back(u);
    for (Index i=0;i<edges.size();++i) {
        auto [a,b]=edges[i].edge;
        out[a].push_back(i);
        in[b].push_back(a);
    }
    std::vector<bool> available(n,true), queued(n);
    std::vector<TrackScore> value(n);
    std::vector<Index> chosen(n,none);
    std::set<std::pair<TrackScore,Index>> priority;
    const auto update=[&](Index a) {
        ++stats.dp_recomputations;
        TrackScore best=0;
        Index arc=none;
        for (Index i : out[a]) {
            const auto b=edges[i].edge.target;
            if (!available[b]) continue;
            const auto score=edges[i].weight+value[b];
            if (score>best) { best=score;arc=i; }
        }
        const auto old=value[a];
        if (old>penalties) priority.erase({-old,a});
        value[a]=best;
        chosen[a]=arc;
        if (best>penalties) priority.emplace(-best,a);
        return old!=best;
    };
    for (int rank=3;rank>=0;--rank) for (Index a : layers[rank]) update(a);
    const auto invalidate_predecessors=[&](Index b) {
        for (Index a : in[b]) if (available[a] && !queued[a]) {
            queued[a]=true;
            dirty[ranks[a]].push_back(a);
        }
    };
    std::vector<TrackCandidate> result;
    while (!priority.empty()) {
        const auto [objective,start]=*priority.begin();
        TrackCandidate track{{start},-objective};
        for (Index a=start;chosen[a]!=none;) {
            a=edges[chosen[a]].edge.target;
            track.nodes.push_back(a);
        }
        for (Index a : track.nodes) {
            available[a]=false;
            if (value[a]>penalties) priority.erase({-value[a],a});
        }
        for (Index a : track.nodes) invalidate_predecessors(a);
        for (int rank=2;rank>=0;--rank) {
            for (Index a : dirty[rank]) {
                queued[a]=false;
                if (update(a)) invalidate_predecessors(a);
            }
            dirty[rank].clear();
        }
        result.push_back(std::move(track));
    }
    return result;
}
}

TrackCollection assemble(std::span<const std::uint64_t> hit_ids,std::span<const int> ranks,
                         std::span<const ScoredEdge> edges,Assembly algorithm,TrackScore penalties) {
    if (hit_ids.size()!=ranks.size() || ranks.size()>=none || edges.size()>=none ||
        !std::isfinite(penalties) || penalties<0 ||
        std::ranges::any_of(ranks,[](int r){return r < -1 || r > 3;})) {
        throw std::invalid_argument("invalid track-building input");
    }
    for (std::size_t i=0;i<edges.size();++i) {
        const auto [a,b]=edges[i].edge;
        if (a>=ranks.size() || b>=ranks.size() || ranks[a]<0 || ranks[b]!=ranks[a]+1 ||
            !std::isfinite(edges[i].weight) || edges[i].weight<=0 ||
            (i && !(edges[i-1].edge<edges[i].edge))) {
            throw std::invalid_argument("noncanonical, duplicate or invalid directed edge");
        }
    }
    TrackCollection output;
    const auto tracks=algorithm==Assembly::components ? components(ranks,edges) :
                      algorithm==Assembly::greedy ? greedy(ranks.size(),edges) :
                      dp(ranks,edges,penalties,output.diagnostics);
    std::vector<bool> assigned(ranks.size());
    for (const auto& candidate : tracks) {
        auto id=static_cast<std::uint32_t>(output.tracks.size()+1);
        ReconstructedTrack track{id,{},{},candidate.score-penalties};
        std::array<bool,4> layers{};
        bool repeated=false;
        for (Index node : candidate.nodes) {
            if (assigned[node]) throw std::logic_error("hit assigned more than once");
            assigned[node]=true;
            repeated|=layers[ranks[node]];
            layers[ranks[node]]=true;
            track.hit_ids.push_back(hit_ids[node]);
            track.layers.push_back(2+2*ranks[node]);
            output.assignments.push_back({node,id});
        }
        output.diagnostics.repeated_layers+=repeated;
        output.diagnostics.oversized+=track.hit_ids.size()>4;
        output.diagnostics.largest=std::max(output.diagnostics.largest,track.hit_ids.size());
        output.tracks.push_back(std::move(track));
    }
    output.diagnostics.assigned_hits=output.assignments.size();
    return output;
}
}
