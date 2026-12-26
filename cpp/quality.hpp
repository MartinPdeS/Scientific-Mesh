#pragma once
#include <set>

// Improve the worst incident mean ratio without moving exterior or material
// faces. Only the local scratch coordinates change during the line search.
void smooth(std::vector<Point> &points, const std::vector<Tet> &cells, const std::vector<int> &labels,
            int passes, int workers) {
    std::vector<std::vector<int>> stars(points.size());
    std::vector<bool> fixed(points.size());
    std::map<std::array<int, 3>, int> faces;
    for (size_t t = 0; t < cells.size(); t++) {
        if (labels[t] < 0)
            continue;
        auto tet = cells[t];
        for (int i = 0; i < 4; i++) {
            stars[tet[i]].push_back(int(t));
            std::array<int, 3> face = {tet[(i + 1) % 4], tet[(i + 2) % 4], tet[(i + 3) % 4]};
            std::sort(face.begin(), face.end());
            auto [it, inserted] = faces.try_emplace(face, labels[t]);
            if (!inserted) {
                if (it->second != labels[t])
                    for (int id : face)
                        fixed[id] = true;
                faces.erase(it);
            }
        }
    }
    for (const auto &[face, label] : faces)
        for (int id : face)
            fixed[id] = true;
    faces.clear();
    auto quality = [&](int vertex) {
        double worst = 1;
        for (int t : stars[vertex]) {
            auto [a, b, c, d] = cells[t];
            double det = orient(points[a], points[b], points[c], points[d]);
            if (!(det > 0))
                return 0.;
            double sum = 0;
            for (int i : cells[t])
                for (int j : cells[t])
                    if (i < j)
                        for (int k = 0; k < 3; k++) {
                            double delta = points[i][k] - points[j][k];
                            sum += delta * delta;
                        }
            double length = std::cbrt(det * 0.5);
            worst = std::min(worst, 12 * length * length / sum);
        }
        return worst;
    };
    // Nodes sharing a cell must never read each other's trial positions.
    std::vector<int> colors(points.size(), -1);
    std::vector<std::vector<int>> groups;
    for (int id = 0; id < int(points.size()); ++id) {
        if (fixed[id] || stars[id].empty())
            continue;
        std::vector<bool> taken(groups.size());
        for (int t : stars[id])
            for (int j : cells[t])
                if (colors[j] >= 0)
                    taken[colors[j]] = true;
        int color = int(std::find(taken.begin(), taken.end(), false) - taken.begin());
        if (color == int(groups.size()))
            groups.emplace_back();
        colors[id] = color;
        groups[color].push_back(id);
    }
    auto improve = [&](int id) {
        Point original = points[id], best = original, target{};
        std::set<int> neighbors;
        for (int t : stars[id])
            for (int j : cells[t])
                if (id != j)
                    neighbors.insert(j);
        for (int j : neighbors)
            for (int k = 0; k < 3; k++)
                target[k] += points[j][k] / neighbors.size();
        double score = quality(id);
        for (double step : {1., 0.5, 0.25, 0.125}) {
            for (int k = 0; k < 3; k++)
                points[id][k] = std::lerp(original[k], target[k], step);
            double candidate = quality(id);
            if (candidate > score) {
                score = candidate;
                best = points[id];
            }
        }
        points[id] = best;
    };
    for (int pass = 0; pass < passes; ++pass) {
        for (const auto &group : groups) {
            int count = std::min(workers, 1 + int(group.size() / 256));
            auto run = [&](int start) {
                for (size_t i = start; i < group.size(); i += count)
                    improve(group[i]);
            };
            std::vector<std::future<void>> tasks;
            for (int j = 1; j < count; ++j)
                tasks.push_back(std::async(std::launch::async, run, j));
            run(0);
            for (auto &task : tasks)
                task.get();
        }
    }
}
