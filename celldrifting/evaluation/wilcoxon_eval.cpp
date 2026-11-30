#include <algorithm>
#include <cmath>
#include <utility>
#include <vector>

// Sum treated ranks across strictly positive values and the implicit zero tie.
extern "C" void run_unequal(int n_t, int n_c, int size, const int *idx,
                            const int *tp, const double *tv,
                            const int *cp, const double *cv, double *z) {
    std::vector<std::pair<double, bool>> values;
    const double N = static_cast<double>(n_t) + static_cast<double>(n_c);
    for (int j = 0; j < size; ++j) {
        const int g = idx[j];
        const int nt = tp[g + 1] - tp[g];
        const int nc = cp[g + 1] - cp[g];
        const long long zero = static_cast<long long>(n_t) + n_c - nt - nc;
        double ties = static_cast<double>(zero) * (zero - 1) * (zero + 1);
        double rank = static_cast<double>(n_t - nt) * (zero + 1.0) / 2.0;
        values.clear();
        for (int i = tp[g]; i < tp[g + 1]; ++i) {
            values.emplace_back(tv[i], true);
        }
        for (int i = cp[g]; i < cp[g + 1]; ++i) {
            values.emplace_back(cv[i], false);
        }
        std::sort(values.begin(), values.end());
        for (std::size_t i = 0; i < values.size();) {
            const std::size_t a = i;
            const double value = values[a].first;
            double treated = 0.0;
            while (i < values.size() && values[i].first == value) {
                treated += values[i++].second;
            }
            const double k = static_cast<double>(i - a);
            rank += treated * (zero + 0.5 * (a + i + 1));
            ties += k * (k - 1) * (k + 1);
        }
        const double sd = (N > 1.0)
            ? std::sqrt(static_cast<double>(n_t) * n_c / 12.0
                        * (N + 1.0 - ties / (N * (N - 1.0))))
            : 0.0;
        z[j] = (sd > 0.0) ? (rank - static_cast<double>(n_t) * (N + 1.0) / 2.0) / sd : 0.0;
    }
}
