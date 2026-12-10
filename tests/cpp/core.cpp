#include "trackgraph/core.hpp"
#include <cmath>
#include <fstream>
#include <limits>
#include <iostream>
#include <numbers>
#include <random>
#include <source_location>
#include <stdexcept>
#include <string>
#include <string_view>

using namespace trackgraph;
void check(bool value, const std::source_location location = std::source_location::current()) {
    if (!value) throw std::runtime_error("test assertion failed at line " + std::to_string(location.line()));
}
void rejects(auto action) {
    try { action(); }
    catch (const std::exception&) { return; }
    throw std::runtime_error("expected rejection");
}
int main(int argc, char** argv) try {
    if (argc == 2 && std::string_view(argv[1]) == "--fail-check") check(false);
    constexpr double pi = std::numbers::pi;
    check(wrap_phi(pi) == -pi);
    check(std::abs(wrap_phi(-2*pi + .002) - .002) < 1e-12);
    check(cylindrical(3, 4, 5).r == 5);
    check(std::abs(cylindrical(3, 4, 5).eta.value() - std::asinh(1.)) < 1e-12);
    check(!cylindrical(0, 0, 1).eta && !cylindrical(1e-11, 0, 1).eta);
    rejects([] { cylindrical(1, 2, std::numeric_limits<double>::infinity()); });
    {
        std::ofstream f("geometry-fixture.csv");
        f << "volume_id,layer_id,module_id,cx,cy,cz\n8,9,1,20,0,0\n8,20,1,10,0,0\n8,3,1,30,0,0\n";
    }
    const auto geometry = load_geometry("geometry-fixture.csv");
    check(geometry.layers == std::vector<Layer>{{8,20},{8,9},{8,3}});
    {
        std::ofstream f("hits-fixture.csv");
        f << "hit_id,x,y,z,volume_id,layer_id,module_id\n18446744073709551615,3,4,5,8,20,1\n";
    }
    check(load_hits("hits-fixture.csv").at(0).id == std::numeric_limits<std::uint64_t>::max());
    {
        std::ofstream f("hits-fixture.csv", std::ios::app);
        f << "2,NaN,4,5,8,9,1\n";
    }
    rejects([] { load_hits("hits-fixture.csv"); });
    const Cuts cuts{.015, 20, 1e-6, 100000};
    const auto hit = [&](std::uint64_t id, double r, double phi, double z, std::size_t layer) {
        return Hit{id, r * std::cos(phi), r * std::sin(phi), z, geometry.layers[layer], 1};
    };
    check(validate({}, build({}, geometry, cuts, Backend::indexed)).nodes == 0);
    Event event{hit(1, 10, pi-.001, 0, 0), hit(2, 20, -pi+.001, 1, 1),
                hit(3, 10, pi-.001, 0, 1), hit(4, 10+1e-8, pi-.001, 0, 1),
                hit(5, 30, pi-.001, 0, 2)};
    const auto brute = build(event, geometry, cuts, Backend::brute);
    check(brute.edges == std::vector<Edge>{{0,1},{1,4},{2,4},{3,4}});
    check(build(event, geometry, cuts, Backend::indexed).edges == brute.edges);
    auto invalid = brute;
    invalid.edges.insert(invalid.edges.begin(), invalid.edges.front());
    rejects([&] { validate(event, invalid); });
    invalid = brute;
    invalid.edges = {{0,4}};
    rejects([&] { validate(event, invalid); });
    invalid = brute;
    invalid.ranks[0] = std::numeric_limits<int>::max();
    rejects([&] { validate(event, invalid); });
    auto wrong_volume = event;
    wrong_volume[0].layer.volume = 9;
    rejects([&] { validate(wrong_volume, brute); });
    rejects([&] { build(event, geometry, Cuts{.015, 20, 1e-6, 1}, Backend::indexed); });
    // Exercise inclusive slope and intercept boundaries with the actual rounded
    // Cartesian-to-cylindrical values, including pairs across the branch cut.
    for (double sign : {-1., 1.}) {
        Event boundary{hit(1, 10, sign * (pi - .01), 20, 0),
                       hit(2, 19.5, -sign * (pi - .02), 20, 1),
                       hit(3, 30, sign * 1.2, 20, 1)};
        const auto a = cylindrical(boundary[0].x, boundary[0].y, boundary[0].z);
        const auto b = cylindrical(boundary[1].x, boundary[1].y, boundary[1].z);
        const double delta = b.r - a.r;
        const double slope = std::abs(wrap_phi(b.phi - a.phi) / delta);
        for (Cuts cut : {Cuts{slope, 20, delta, 20},
                         Cuts{std::nextafter(slope, 0.), 20, delta, 20},
                         Cuts{slope, std::nextafter(20., 0.), delta, 20},
                         Cuts{slope, 20, std::nextafter(delta, 20.), 20}}) {
            const auto reference = build(boundary, geometry, cut, Backend::brute);
            const auto indexed = build(boundary, geometry, cut, Backend::indexed);
            check(reference.edges == indexed.edges);
            const bool expected = cut.slope == slope && cut.z0 == 20 && cut.min_dr == delta;
            const bool contains = !indexed.edges.empty() && indexed.edges.front() == Edge{0, 1};
            check(expected == contains);
        }
    }
    std::mt19937 random(122);
    std::uniform_real_distribution<double> uniform(0, 1);
    for (int trial = 0; trial < 50; ++trial) {
        event.clear();
        for (std::size_t k = 0; k < 3; ++k) {
            // Circular transverse projection with longitudinal advance proportional to path length.
            const double r = 10. * static_cast<double>(1 + k);
            const double alpha = std::asin(r / 200.);
            event.push_back(hit(1 + k, r, wrap_phi(pi - .02 + alpha), 10 * alpha, k));
            for (int j = 0; j < 50; ++j) {
                event.push_back(hit(event.size() + 100, r + 6 * uniform(random),
                                    -pi + 2*pi*uniform(random), 80*uniform(random)-40, k));
            }
        }
        for (double slope : {0., .003, .015, .2, 10.}) {
            const Cuts varied{slope, cuts.z0, cuts.min_dr, cuts.max_edges};
            const auto reference = build(event, geometry, varied, Backend::brute);
            const auto indexed = build(event, geometry, varied, Backend::indexed);
            check(indexed.edges == reference.edges);
            check(validate(event, indexed).nodes == event.size());
        }
    }
    std::cout << "250 seeded backend comparisons and deterministic CSV/geometry/graph cases passed\n";
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
