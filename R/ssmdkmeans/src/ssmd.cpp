// SSMD k-means: assignment-update iterations, objective J and greedy refinement (Section 2.2 of the manuscript).
#include <Rcpp.h>
#include <vector>
#include <cmath>
#include <limits>
using namespace Rcpp;

typedef std::vector<double> vec;

// Cholesky factorization of a p x p symmetric positive definite matrix (row-major, in place, lower triangle)
static bool chol(vec &A, int p) {
  for (int j = 0; j < p; j++) {
    double s = A[j * p + j];
    for (int k = 0; k < j; k++) s -= A[j * p + k] * A[j * p + k];
    if (s <= 0) return false;
    double d = std::sqrt(s); A[j * p + j] = d;
    for (int i = j + 1; i < p; i++) {
      double t = A[i * p + j];
      for (int k = 0; k < j; k++) t -= A[i * p + k] * A[j * p + k];
      A[i * p + j] = t / d;
    }
  }
  return true;
}

// d' A^-1 d from the Cholesky factor L of A
static double quad(const vec &L, const double *d, int p) {
  vec z(p); double q = 0;
  for (int i = 0; i < p; i++) {
    double t = d[i];
    for (int k = 0; k < i; k++) t -= L[i * p + k] * z[k];
    z[i] = t / L[i * p + i]; q += z[i] * z[i];
  }
  return q;
}

struct Sums {            // per-cluster counts, sums and sums of outer products
  int K, p; vec cnt, S1, S2;
  Sums(const NumericMatrix &X, const IntegerVector &lab, int K_) : K(K_), p(X.ncol()), cnt(K_, 0.0), S1(K_ * X.ncol(), 0.0), S2(K_ * X.ncol() * X.ncol(), 0.0) {
    for (int i = 0; i < X.nrow(); i++) add(X, i, lab[i], 1.0);
  }
  void add(const NumericMatrix &X, int i, int k, double w) {
    cnt[k] += w;
    for (int a = 0; a < p; a++) {
      S1[k * p + a] += w * X(i, a);
      for (int b = 0; b < p; b++) S2[(k * p + a) * p + b] += w * X(i, a) * X(i, b);
    }
  }
};

// Means, covariances and pooled within-cluster covariance from the sums; false if a cluster has < p + 1 members
static bool cluster_stats(const Sums &s, int n, vec &means, vec &covs, vec &SW) {
  int K = s.K, p = s.p;
  for (int k = 0; k < K; k++) if (s.cnt[k] < p + 1) return false;
  means.assign(K * p, 0.0); covs.assign(K * p * p, 0.0); SW.assign(p * p, 0.0);
  for (int k = 0; k < K; k++) {
    for (int a = 0; a < p; a++) means[k * p + a] = s.S1[k * p + a] / s.cnt[k];
    for (int a = 0; a < p; a++) for (int b = 0; b < p; b++) {
      double c = (s.S2[(k * p + a) * p + b] - s.cnt[k] * means[k * p + a] * means[k * p + b]) / (s.cnt[k] - 1);
      covs[(k * p + a) * p + b] = c; SW[a * p + b] += (s.cnt[k] - 1.0) * c;
    }
  }
  for (int a = 0; a < p * p; a++) SW[a] /= (n - K);
  return true;
}

// J = minimum pairwise maximized SSMD, each covariance shrunk toward S_W with lambda_k = min(0.5, p / n_k).
// With thr finite, pairs involving clusters a and b are evaluated first and -Inf is returned as soon as a pair is
// not above thr (the decision J > thr is unchanged).
static double J_sums(const Sums &s, int n, int a = -1, int b = -1, double thr = -std::numeric_limits<double>::infinity()) {
  int K = s.K, p = s.p; vec means, covs, SW;
  if (!cluster_stats(s, n, means, covs, SW)) return -std::numeric_limits<double>::infinity();
  vec R(K * p * p);
  for (int k = 0; k < K; k++) {
    double lam = std::min(0.5, (double)p / s.cnt[k]);
    for (int u = 0; u < p * p; u++) R[k * p * p + u] = (1 - lam) * covs[k * p * p + u] + lam * SW[u];
  }
  double vmin = std::numeric_limits<double>::infinity(); vec A(p * p), d(p);
  for (int stage = 0; stage < 2; stage++)
    for (int i = 0; i < K; i++) for (int j = i + 1; j < K; j++) {
      bool first = (i == a) || (i == b) || (j == a) || (j == b);
      if ((stage == 0) != first) continue;
      for (int u = 0; u < p * p; u++) A[u] = R[i * p * p + u] + R[j * p * p + u];
      for (int u = 0; u < p; u++) d[u] = means[i * p + u] - means[j * p + u];
      if (!chol(A, p)) return -std::numeric_limits<double>::infinity();
      double v = quad(A, d.data(), p);
      if (std::sqrt(v) <= thr) return -std::numeric_limits<double>::infinity();
      if (v < vmin) vmin = v;
    }
  return std::sqrt(vmin);
}

//' Objective J of a partition (labels 0..K-1)
// [[Rcpp::export]]
double J_cpp(NumericMatrix X, IntegerVector labels, int K) {
  Sums s(X, labels, K); return J_sums(s, X.nrow());
}

// SSMD assignment with the pooled covariance (equivalent to Mahalanobis assignment); empty vector if not defined
static IntegerVector assign_step(const NumericMatrix &X, const IntegerVector &lab, int K) {
  int n = X.nrow(), p = X.ncol(); Sums s(X, lab, K); vec means, covs, SW;
  if (!cluster_stats(s, n, means, covs, SW)) return IntegerVector(0);
  if (!chol(SW, p)) return IntegerVector(0);
  IntegerVector out(n); vec d(p);
  for (int i = 0; i < n; i++) {
    double best = std::numeric_limits<double>::infinity(); int bk = 0;
    for (int k = 0; k < K; k++) {
      for (int u = 0; u < p; u++) d[u] = X(i, u) - means[k * p + u];
      double q = quad(SW, d.data(), p);
      if (q < best) { best = q; bk = k; }
    }
    out[i] = bk;
  }
  return out;
}

//' Assignment-update iterations from a starting partition; returns the partition with the largest J visited
// [[Rcpp::export]]
List iterate_cpp(NumericMatrix X, IntegerVector labels, int K, int max_iter = 100) {
  IntegerVector lab = clone(labels), best_lab = clone(labels);
  double best = -std::numeric_limits<double>::infinity();
  std::vector<std::vector<int>> seen;
  for (int it = 0; it < max_iter; it++) {
    double v = J_cpp(X, lab, K);
    if (v > best) { best = v; best_lab = clone(lab); }
    std::vector<int> key(lab.begin(), lab.end());
    bool rep = false; for (auto &s : seen) if (s == key) { rep = true; break; }
    if (rep) break;
    seen.push_back(key);
    IntegerVector nw = assign_step(X, lab, K);
    if (nw.size() == 0) break;
    bool same = true; for (int i = 0; i < lab.size(); i++) if (nw[i] != lab[i]) { same = false; break; }
    if (same) break;
    lab = nw;
  }
  return List::create(_["labels"] = best_lab, _["J"] = best);
}

//' Greedy single-observation refinement (Step 6): moves that increase J are kept until none remains
// [[Rcpp::export]]
List refine_cpp(NumericMatrix X, IntegerVector labels, int K, double best) {
  int n = X.nrow(); IntegerVector lab = clone(labels); Sums s(X, lab, K);
  bool improved = true;
  while (improved) {
    improved = false;
    for (int i = 0; i < n; i++) {
      int old = lab[i];
      for (int k = 0; k < K; k++) {
        if (k == old) continue;
        s.add(X, i, old, -1.0); s.add(X, i, k, 1.0);
        double v = J_sums(s, n, old, k, best + 1e-12);
        if (v > best + 1e-12) { best = v; improved = true; lab[i] = k; old = k; }
        else { s.add(X, i, k, -1.0); s.add(X, i, old, 1.0); }
      }
    }
  }
  return List::create(_["labels"] = lab, _["J"] = best);
}
