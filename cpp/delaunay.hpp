#pragma once
#include <set>
#include <unordered_map>
#include <limits>

// Incremental cavity insertion. A visible hull triangle plays the role of
// an infinite tetrahedron, avoiding arbitrary super-tetrahedron dimensions.
struct Triangulation {
    using Face = std::array<int, 3>;
    const std::vector<Point> &points;
    const py::function &exact;
    std::map<Face, Face> hull;

    int sign(Tet t, int query = -1) const {
        const Point &origin = points[query < 0 ? t[0] : query];
        Point rows[4];
        double scale = 0, squared[4] = {};
        for (int i = 0; i < 4; i++) {
            for (int j = 0; j < 3; j++) {
                double v = points[t[i]][j] - origin[j];
                rows[i][j] = v;
                scale = std::max(scale, std::abs(v));
                squared[i] += v * v;
            }
        }
        double value;
        if (query < 0)
            value = orient({}, rows[1], rows[2], rows[3]);
        else
            value = squared[3] * orient({}, rows[0], rows[1], rows[2]) -
                    squared[2] * orient({}, rows[0], rows[1], rows[3]) +
                    squared[1] * orient({}, rows[0], rows[2], rows[3]) -
                    squared[0] * orient({}, rows[1], rows[2], rows[3]);
        // Conservative filter for the degree-three / degree-five determinant.
        // Re-evaluate uncertain signs with integer arithmetic on the input doubles.
        double bound = 4096 * std::numeric_limits<double>::epsilon() * scale * scale * scale;
        if (query >= 0)
            bound *= scale * scale;
        if (std::isnormal(bound) && std::isfinite(value) && std::abs(value) > bound)
            return value > 0 ? 1 : -1;
        py::gil_scoped_acquire acquire;
        return exact(t, query).cast<int>();
    }

    static void toggle(std::map<Face, Face> &table, Face face) {
        auto key = face;
        std::sort(key.begin(), key.end());
        auto [it, inserted] = table.emplace(key, face);
        if (!inserted)
            table.erase(it);
    }

    static void faces(std::map<Face, Face> &table, Tet t, bool reverse) {
        if (reverse)
            std::swap(t[0], t[1]);
        auto [a, b, c, d] = t;
        toggle(table, {a, b, c});
        toggle(table, {a, d, b});
        toggle(table, {a, c, d});
        toggle(table, {b, d, c});
    }

    std::vector<Tet> build(Tet seed, size_t limit) {
        if (sign(seed) < 0)
            std::swap(seed[0], seed[1]);
        struct Hash {
            size_t operator()(const Face &f) const {
                return (size_t(f[0]) * 73856093) ^ (size_t(f[1]) * 19349663) ^ (size_t(f[2]) * 83492791);
            }
        };
        // One-based cell IDs XOR to the opposite owner on a manifold face.
        // Zero represents the exterior. No pointers survive vector growth.
        std::unordered_map<Face, int, Hash> neighbors;
        std::vector<Tet> mesh;
        std::vector<int> free_ids, seen;
        auto facets = [](Tet t) {
            auto [a, b, c, d] = t;
            return std::array<Face, 4>{{{a, b, c}, {a, d, b}, {a, c, d}, {b, d, c}}};
        };
        auto key = [](Face f) {
            std::sort(f.begin(), f.end());
            return f;
        };
        int recent = 0;
        auto insert = [&](Tet tet) {
            if (mesh.size() - free_ids.size() >= limit)
                throw std::invalid_argument("Delaunay cell budget exceeded");
            if (free_ids.empty()) {
                recent = int(mesh.size());
                mesh.push_back(tet);
                seen.push_back(-1);
            } else {
                recent = free_ids.back();
                free_ids.pop_back();
                mesh[recent] = tet;
            }
            for (Face f : facets(tet))
                neighbors[key(f)] ^= recent + 1;
            faces(hull, tet, false);
        };
        insert(seed);
        for (int id = 0; id < int(points.size()); ++id) {
            if (std::find(seed.begin(), seed.end(), id) != seed.end())
                continue;
            std::map<Face, Face> cavity;
            std::vector<int> pending, removed;
            for (const auto &[sorted, face] : hull) {
                if (sign({face[0], face[1], face[2], id}) < 0) {
                    toggle(cavity, face);
                    pending.push_back(neighbors.at(sorted) - 1);
                }
            }
            if (pending.empty()) {
                // Walk across separating faces to find the containing cell.
                int current = recent;
                size_t steps = 0;
                while (true) {
                    int next = current;
                    for (Face f : facets(mesh[current])) {
                        if (sign({f[0], f[1], f[2], id}) < 0) {
                            next = (neighbors.at(key(f)) ^ (current + 1)) - 1;
                            break;
                        }
                    }
                    if (current == next)
                        break;
                    if (next < 0 || ++steps > mesh.size())
                        throw std::invalid_argument("Delaunay point location failed");
                    current = next;
                }
                pending.push_back(current);
            }
            while (!pending.empty()) {
                int index = pending.back();
                pending.pop_back();
                if (index < 0 || seen.at(index) == id)
                    continue;
                seen[index] = id;
                auto tet = mesh[index];
                if (sign(tet, id) >= 0)
                    continue;
                removed.push_back(index);
                for (Face face : facets(tet))
                    pending.push_back((neighbors.at(key(face)) ^ (index + 1)) - 1);
                faces(cavity, tet, false);
                faces(hull, tet, true);
            }
            for (int index : removed) {
                for (Face f : facets(mesh[index])) {
                    auto it = neighbors.find(key(f));
                    if (!(it->second ^= index + 1))
                        neighbors.erase(it);
                }
                free_ids.push_back(index);
                mesh[index][0] = -1;
            }
            bool inserted = false;
            for (const auto &[key, face] : cavity) {
                Tet tet{face[0], face[1], face[2], id};
                int side = sign(tet);
                if (!side)
                    continue;
                if (side < 0)
                    std::swap(tet[0], tet[1]);
                insert(tet);
                inserted = true;
            }
            if (!inserted)
                throw std::invalid_argument("Cannot insert point");
        }
        std::erase_if(mesh, [](const Tet &tet) { return tet[0] < 0; });
        return mesh;
    }
};
