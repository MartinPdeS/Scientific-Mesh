#pragma once
#include <set>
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
        std::vector<Tet> mesh{seed};
        faces(hull, seed, false);
        for (int id = 0; id < int(points.size()); id++) {
            if (std::find(seed.begin(), seed.end(), id) != seed.end())
                continue;
            std::map<Face, Face> cavity;
            for (const auto &[key, face] : hull) {
                if (sign({face[0], face[1], face[2], id}) < 0)
                    toggle(cavity, face);
            }
            size_t keep = 0;
            for (auto tet : mesh) {
                if (sign(tet, id) < 0) {
                    faces(cavity, tet, false);
                    faces(hull, tet, true);
                } else
                    mesh[keep++] = tet;
            }
            mesh.resize(keep);
            bool inserted = false;
            for (const auto &[key, face] : cavity) {
                Tet tet{face[0], face[1], face[2], id};
                int side = sign(tet);
                if (!side)
                    continue;
                if (side < 0)
                    std::swap(tet[0], tet[1]);
                if (mesh.size() >= limit)
                    throw std::invalid_argument("Delaunay cell budget exceeded");
                mesh.push_back(tet);
                faces(hull, tet, false);
                inserted = true;
            }
            if (!inserted)
                throw std::invalid_argument("Cannot insert point");
        }
        return mesh;
    }
};
