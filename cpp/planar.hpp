#pragma once
#include <deque>
#include <set>
#include <map>
#include <cmath>
#include <algorithm>
#include <numeric>

// Indices into caller-owned points remain stable. Adjacency and candidate
// diagonals belong to one triangulation and are discarded on failure.
struct Planar {
    using XY = std::array<double, 2>;
    using Edge = std::array<int, 2>;
    using Triangle = std::array<int, 3>;
    const std::vector<XY> &p;
    const py::function &exact;
    std::map<Edge, std::set<int>> adjacency;
    std::set<Edge> locked;
    std::vector<Triangle> triangles;

    static Edge key(int i, int j) { return {std::min(i, j), std::max(i, j)}; }

    int sign(int a, int b, int c, int d = -1) const {
        auto q = p[d < 0 ? c : d];
        auto x = p[a], y = p[b], z = p[c];
        for (int i = 0; i < 2; ++i) {
            x[i] -= q[i];
            y[i] -= q[i];
            z[i] -= q[i];
        }
        auto det = [](XY u, XY v) { return u[0] * v[1] - u[1] * v[0]; };
        auto norm = [](XY u) { return u[0] * u[0] + u[1] * u[1]; };
        double value = det(x, y);
        double scale = std::max({norm(x), norm(y), norm(z)});
        double bound = 512 * std::numeric_limits<double>::epsilon() * scale;
        if (d >= 0) {
            value = value * norm(z) + det(y, z) * norm(x) + det(z, x) * norm(y);
            bound *= scale;
        }
        if (std::isnormal(bound) && std::isfinite(value) && std::abs(value) > bound)
            return value > 0 ? 1 : -1;
        py::gil_scoped_acquire acquire;
        return exact(a, b, c, d).cast<int>();
    }

    bool crosses(Edge e, Edge f) const {
        auto [a, b] = e;
        auto [c, d] = f;
        return a != c && a != d && b != c && b != d && sign(a, b, c) * sign(a, b, d) < 0 &&
               sign(c, d, a) * sign(c, d, b) < 0;
    }

    void update(int t, bool insert) {
        auto tri = triangles[t];
        for (int i = 0; i < 3; i++) {
            Edge e = key(tri[i], tri[(i + 1) % 3]);
            if (insert)
                adjacency[e].insert(t);
            else if (auto &owners = adjacency.at(e); owners.erase(t) && owners.empty())
                adjacency.erase(e);
        }
    }

    bool flip(Edge edge, bool legalize, std::deque<Edge> &pending) {
        auto it = adjacency.find(edge);
        if (it == adjacency.end() || it->second.size() != 2 || locked.count(edge))
            return false;
        int left = *it->second.begin(), right = *it->second.rbegin();
        auto opposite = [&](int t) {
            for (int v : triangles[t])
                if (v != edge[0] && v != edge[1])
                    return v;
            throw std::invalid_argument("Invalid edge");
        };
        int u = opposite(left), v = opposite(right);
        auto [a, b] = edge;
        if (sign(a, b, u) < 0)
            std::swap(a, b);
        if (legalize && sign(a, b, u, v) <= 0)
            return false;
        if (!crosses(edge, {u, v}))
            return false;
        update(left, false);
        update(right, false);
        triangles[left] = {u, a, v};
        triangles[right] = {v, b, u};
        update(left, true);
        update(right, true);
        if (legalize) {
            for (int x : {u, v})
                for (int y : {a, b})
                    pending.push_back(key(x, y));
        }
        return true;
    }

    std::vector<Triangle> build(const std::vector<Edge> &constraints, size_t limit) {
        std::vector<int> order(p.size());
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](int a, int b) { return p[a] < p[b]; });
        // Monotone hull chains. A collinear point remains a boundary vertex.
        std::vector<int> chains[2];
        for (int id : order) {
            for (int k = 0; k < 2; k++) {
                auto &chain = chains[k];
                while (chain.size() >= 2) {
                    int a = chain[chain.size() - 2], b = chain.back();
                    int direction = sign(a, b, id);
                    if (k ? direction <= 0 : direction >= 0)
                        break;
                    if (triangles.size() >= limit)
                        throw std::invalid_argument("Triangle budget exceeded");
                    triangles.push_back(k ? Triangle{a, b, id} : Triangle{b, a, id});
                    update(int(triangles.size()) - 1, true);
                    chain.pop_back();
                }
                chain.push_back(id);
            }
        }
        if (triangles.empty())
            throw std::invalid_argument("Collinear points");
        std::deque<Edge> pending;
        auto legalize = [&]() {
            for (auto &[edge, owners] : adjacency)
                if (owners.size() == 2)
                    pending.push_back(edge);
            while (!pending.empty()) {
                Edge edge = pending.front();
                pending.pop_front();
                flip(edge, true, pending);
            }
        };
        legalize();
        for (auto segment : constraints) {
            Edge target = key(segment[0], segment[1]);
            std::set<Edge> exchanged;
            while (!adjacency.count(target)) {
                std::vector<Edge> cutting;
                for (auto &[e, owners] : adjacency)
                    if (crosses(e, target)) {
                        if (locked.count(e))
                            throw std::invalid_argument("Constraints intersect");
                        cutting.push_back(e);
                    }
                bool progress = false;
                for (auto e : cutting) {
                    if (!adjacency.count(e))
                        continue;
                    Edge diagonal{};
                    int count = 0;
                    for (int t : adjacency.at(e))
                        for (int v : triangles[t])
                            if (v != e[0] && v != e[1])
                                diagonal.at(count++) = v;
                    if (count == 2 && !crosses(diagonal, target) && flip(e, false, pending))
                        progress = true;
                }
                // Some nonconvex corridors require a temporary crossing
                // diagonal before either end can be unblocked.
                if (!progress) {
                    for (auto e : cutting)
                        if (!exchanged.count(e) && flip(e, false, pending)) {
                            exchanged.insert(e);
                            progress = true;
                            break;
                        }
                }
                if (!progress)
                    throw std::invalid_argument(
                        "Cannot recover segment; split constraints at intermediate vertices");
            }
            locked.insert(target);
        }
        legalize();
        return triangles;
    }
};

inline void bind_planar(py::module_ &m) {
    m.def("planar", [](const std::vector<Planar::XY> &points, const std::vector<Planar::Edge> &segments,
                       size_t limit, const py::function &exact) {
        if (points.size() < 3 || points.size() > 1000000 || !limit || limit > 100000000)
            throw std::invalid_argument("Invalid planar input size");
        for (auto e : segments)
            for (int i : e)
                if (i < 0 || size_t(i) >= points.size() || e[0] == e[1])
                    throw std::invalid_argument("Invalid segment");
        py::gil_scoped_release release;
        return Planar{points, exact, {}, {}, {}}.build(segments, limit);
    });
}
