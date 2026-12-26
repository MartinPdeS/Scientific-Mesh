#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <map>
#include <future>
#include <limits>
#include <vector>

namespace py = pybind11;
using Point = std::array<double, 3>;
using Tet = std::array<int, 4>;
using Axes = std::array<std::vector<double>, 3>;

double orient(Point a, Point b, Point c, Point d) {
    for (int i = 0; i < 3; i++) {
        b[i] -= a[i];
        c[i] -= a[i];
        d[i] -= a[i];
    }
    return b[0] * (c[1] * d[2] - c[2] * d[1]) + b[1] * (c[2] * d[0] - c[0] * d[2]) +
           b[2] * (c[0] * d[1] - c[1] * d[0]);
}

#include "quality.hpp"

// A build owns its scratch vectors. Only independent NumPy copies cross the
// Python boundary. A failed operation destroys the entire unpublished build.
struct Grid {
    std::vector<Point> points;
    std::vector<Tet> cells;
    std::vector<int> labels;
    size_t limit;

    Grid(const Axes &axes, size_t budget, int workers) : limit(budget) {
        if (limit < 6 || limit > 100000000)
            throw std::invalid_argument("Invalid cell budget");
        size_t count = 6;
        for (const auto &axis : axes) {
            if (axis.size() < 2 || axis.size() - 1 > limit / count)
                throw std::invalid_argument("Grid exceeds cell budget");
            for (size_t i = 0; i < axis.size(); i++) {
                if (!std::isfinite(axis[i]) || (i && axis[i] <= axis[i - 1]))
                    throw std::invalid_argument("Expected increasing finite axes");
            }
            count *= axis.size() - 1;
        }
        int nx = axes[0].size(), ny = axes[1].size(), nz = axes[2].size();
        points.reserve(size_t(nx) * ny * nz);
        cells.resize(count);
        labels.resize(count, -1);
        for (double z : axes[2])
            for (double y : axes[1])
                for (double x : axes[0])
                    points.push_back({x, y, z});
        // Each task writes disjoint z slabs in deterministic order.
        const int stride[] = {1, nx, nx * ny};
        workers = std::min(workers, nz - 1);
        auto fill = [&](int worker) {
            for (int z = worker; z < nz - 1; z += workers)
                for (int y = 0; y < ny - 1; y++)
                    for (int x = 0; x < nx - 1; x++) {
                        int p = x + nx * (y + ny * z);
                        int row = 6 * (x + (nx - 1) * (y + (ny - 1) * z));
                        for (int i = 0; i < 3; i++) {
                            int a = stride[i], b = stride[(i + 1) % 3], c = stride[(i + 2) % 3];
                            cells[row++] = {p, p + a, p + a + b, p + a + b + c};
                            cells[row++] = {p, p + a + c, p + a, p + a + b + c};
                        }
                    }
        };
        std::vector<std::future<void>> tasks;
        for (int i = 1; i < workers; i++)
            tasks.push_back(std::async(std::launch::async, fill, i));
        fill(0);
        for (auto &task : tasks)
            task.get();
    }

    std::vector<double> sample(const py::object &solid, bool centers) {
        const auto n = static_cast<py::ssize_t>(centers ? cells.size() : points.size());
        py::array_t<double> xyz({n, py::ssize_t(3)});
        auto out = xyz.mutable_unchecked<2>();
        for (py::ssize_t i = 0; i < n; ++i) {
            for (int j = 0; j < 3; j++) {
                double v = 0;
                if (centers) {
                    for (int id : cells[i])
                        v += points[id][j] * 0.25;
                } else
                    v = points[i][j];
                out(i, j) = v;
            }
        }
        using Array = py::array_t<double, py::array::c_style | py::array::forcecast>;
        Array values = solid.attr("field")(py::arg("points") = xyz).cast<Array>();
        if (values.ndim() != 1 || values.size() != n)
            throw std::invalid_argument("Expected one field value per sample");
        std::vector<double> result(n);
        std::memcpy(result.data(), values.data(), n * sizeof(double));
        for (auto v : result)
            if (!std::isfinite(v))
                throw std::invalid_argument("Nonfinite field");
        return result;
    }

    void fit(const py::object &solid, int label) {
        const bool aligned = solid.attr("rectilinear").cast<bool>();
        auto values = sample(solid, aligned);
        if (aligned) {
            for (size_t t = 0; t < cells.size(); t++)
                if (values[t] < 0)
                    labels[t] = label;
            return;
        }
        // Snap only numerical noise in distance fields measured in metres.
        double scale = 0;
        for (auto value : values)
            scale = std::max(scale, std::abs(value));
        for (auto &value : values)
            if (std::abs(value) <= scale * 64 * std::numeric_limits<double>::epsilon())
                value = 0;
        // Split a global edge in every incident cell. Selecting endpoints by
        // vertex ID induces the same order on both sides of each shared face.
        std::map<std::pair<int, int>, int> crossings;
        std::vector<size_t> ambiguous;
        {
            py::gil_scoped_release release;
            for (size_t t = 0; t < cells.size(); ++t) {
                while (true) {
                    Tet tet = cells[t];
                    int a = -1, b = -1;
                    for (int k = 0; k < 4; k++) {
                        if (values[tet[k]] < 0 && (a < 0 || tet[k] < tet[a]))
                            a = k;
                        if (values[tet[k]] > 0 && (b < 0 || tet[k] < tet[b]))
                            b = k;
                    }
                    if (a < 0 || b < 0) {
                        if (a >= 0)
                            labels[t] = label;
                        if (a < 0 && b < 0)
                            ambiguous.push_back(t);
                        break;
                    }
                    if (cells.size() >= limit)
                        throw std::invalid_argument("Surface fitting exceeds cell budget");
                    int i = tet[a], j = tet[b];
                    auto [it, fresh] = crossings.try_emplace({i, j}, int(points.size()));
                    if (fresh) {
                        double fraction = -values[i] / (values[j] - values[i]);
                        Point p;
                        for (int k = 0; k < 3; k++)
                            p[k] = std::lerp(points[i][k], points[j][k], fraction);
                        points.push_back(p);
                        values.push_back(0);
                    }
                    cells[t][a] = it->second;
                    tet[b] = it->second;
                    cells.push_back(tet);
                    labels.push_back(labels[t]);
                }
            }
        }
        if (!ambiguous.empty()) {
            auto centers = sample(solid, true);
            for (auto t : ambiguous)
                if (centers[t] < 0)
                    labels[t] = label;
        }
    }

    py::tuple finish(int regions) {
        std::vector<int> ids(points.size(), -1);
        std::vector<bool> present(regions);
        int n = 0, m = 0;
        for (size_t t = 0; t < cells.size(); ++t) {
            if (labels[t] < 0)
                continue;
            present[labels[t]] = true;
            auto [a, b, c, d] = cells[t];
            double volume = orient(points[a], points[b], points[c], points[d]);
            if (!(volume > 0) || !std::isfinite(volume))
                throw std::invalid_argument("Degenerate tetrahedron. Adjust spacing or coordinates.");
            for (auto id : cells[t])
                if (ids[id] < 0)
                    ids[id] = n++;
            m++;
        }
        if (std::find(present.begin(), present.end(), false) != present.end())
            throw std::invalid_argument(
                "Unresolved or fully covered region. Refine spacing or check region order.");
        py::array_t<double> xyz({n, 3});
        py::array_t<int64_t> conn({m, 4});
        py::array_t<int32_t> tags(m);
        auto x = xyz.mutable_unchecked<2>();
        auto c = conn.mutable_unchecked<2>();
        auto l = tags.mutable_unchecked<1>();
        for (size_t i = 0; i < points.size(); i++)
            if (ids[i] >= 0)
                for (int j = 0; j < 3; j++)
                    x(ids[i], j) = points[i][j];
        int row = 0;
        for (size_t t = 0; t < cells.size(); t++) {
            if (labels[t] < 0)
                continue;
            for (int k = 0; k < 4; k++)
                c(row, k) = ids[cells[t][k]];
            l(row++) = labels[t];
        }
        return py::make_tuple(xyz, conn, tags);
    }
};

#include "delaunay.hpp"
#include "planar.hpp"

PYBIND11_MODULE(_native, m) {
    bind_planar(m);
    m.def("delaunay",
          [](const std::vector<Point> &points, Tet seed, size_t budget, const py::function &exact) {
              if (points.size() < 4 || points.size() > 1000000 || !budget || budget > 100000000)
                  throw std::invalid_argument("Invalid point count or budget");
              for (int i : seed)
                  if (i < 0 || size_t(i) >= points.size())
                      throw std::invalid_argument("Bad seed");
              py::gil_scoped_release release;
              return Triangulation{points, exact, {}}.build(seed, budget);
          });
    m.def("generate", [](const Axes &axes, const std::vector<py::object> &solids, size_t budget, int workers,
                         int passes) {
        if (solids.size() > 100000 || solids.empty())
            throw std::invalid_argument("Invalid region count");
        if (workers < 1 || workers > 64 || passes < 0 || passes > 100)
            throw std::invalid_argument("Invalid worker or pass count");
        Grid grid(axes, budget, workers);
        for (size_t i = 0; i < solids.size(); i++)
            grid.fit(solids[i], int(i));
        if (passes) {
            py::gil_scoped_release release;
            smooth(grid.points, grid.cells, grid.labels, passes, workers);
        }
        return grid.finish(int(solids.size()));
    });
}
