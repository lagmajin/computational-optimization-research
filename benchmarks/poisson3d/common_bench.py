"""Common 3D pressure-Poisson benchmark for the 3-repo joint experiment.

Spec follows provable-skips #19 / wavelet-render-research #12 / OzakiFluids #7:

  unit cube, homogeneous Dirichlet boundary, N^3 interior points,
  A = -div(a grad) with the symmetric 7-point stencil, h = 1/(N+1),
  convergence judged by an independently recomputed FP64 residual
  ||b - A x||_2 / ||b||_2 <= tol.

Conventions (documented so the other repos can reproduce independently):

  index       i = (k*N + r)*N + c  with c = x (fastest), r = y, k = z
  cell coef   a[k,r,c] > 0 at cell centres ((c+0.5)h, (r+0.5)h, (k+0.5)h)
  face coef   arithmetic mean of the two adjacent cells; the face on the
              boundary uses the boundary cell value (a ghost cell equal to it)
  operator    (Au)_i = sum_faces f * u_i - sum_faces f * u_neighbour
              with u = 0 outside the domain (Dirichlet)
  rhs         b = A x_true for a known x_true that vanishes on the boundary

Run:
  python common_bench.py --N 16 32 --coeff const var --frames 30 --repeats 3
"""

import argparse
import json
import math
import time

import numpy as np


# --------------------------------------------------------------------------
# Problem construction
# --------------------------------------------------------------------------
def face_fields(a):
    """Cell coefficients -> x/y/z face coefficients, shape (N, N, N) each.

    fx[..., c] is the face between cell c-1 and cell c for c = 0..N,
    stored with the boundary faces included: fx has N+1 planes along x.
    """
    n = a.shape[0]
    fx = np.empty((n, n, n + 1))
    fx[..., 0] = a[..., 0]
    fx[..., n] = a[..., n - 1]
    fx[..., 1:n] = 0.5 * (a[..., : n - 1] + a[..., 1:])
    fy = np.empty((n, n + 1, n))
    fy[:, 0, :] = a[:, 0, :]
    fy[:, n, :] = a[:, n - 1, :]
    fy[:, 1:n, :] = 0.5 * (a[:, : n - 1, :] + a[:, 1:, :])
    fz = np.empty((n + 1, n, n))
    fz[0, :, :] = a[0, :, :]
    fz[n, :, :] = a[n - 1, :, :]
    fz[1:n, :, :] = 0.5 * (a[: n - 1, :, :] + a[1:, :, :])
    return fx, fy, fz


def diagonal(fx, fy, fz):
    return (fx[..., :-1] + fx[..., 1:]
            + fy[:, :-1, :] + fy[:, 1:, :]
            + fz[:-1, :, :] + fz[1:, :, :])


def apply_A(u, fx, fy, fz, out=None):
    if out is None:
        out = np.empty_like(u)
    np.multiply(diagonal(fx, fy, fz), u, out=out)
    # x faces
    out[..., 1:] -= fx[..., 1:-1] * u[..., :-1]
    out[..., :-1] -= fx[..., 1:-1] * u[..., 1:]
    # y faces
    out[:, 1:, :] -= fy[:, 1:-1, :] * u[:, :-1, :]
    out[:, :-1, :] -= fy[:, 1:-1, :] * u[:, 1:, :]
    # z faces
    out[1:, :, :] -= fz[1:-1, :, :] * u[:-1, :, :]
    out[:-1, :, :] -= fz[1:-1, :, :] * u[1:, :, :]
    return out


def coefficient_field(n, kind, frame):
    """Cell conductivity for a frame.

    const: a = 1
    var:   smooth positive field that also drifts with the frame
    """
    h = 1.0 / (n + 1)
    c = (np.arange(n) + 0.5) * h
    z, y, x = np.meshgrid(c, c, c, indexing="ij")
    if kind == "const":
        return np.ones((n, n, n))
    ph = 0.10 * frame
    a = 1.0 + 0.7 * np.sin(2 * np.pi * (x + ph)) * np.cos(2 * np.pi * y) * np.sin(2 * np.pi * (z - 0.05 * frame))
    return np.maximum(a, 0.05)


def exact_solution(n, frame):
    """Known pressure field: smooth motion, an abrupt collision at frame 15."""
    h = 1.0 / (n + 1)
    c = (np.arange(n) + 0.5) * h
    z, y, x = np.meshgrid(c, c, c, indexing="ij")
    ph = 0.04 * frame
    u = (np.sin(np.pi * x) * np.sin(np.pi * y) * np.sin(np.pi * z)
         * (1.0 + 0.3 * np.sin(2 * np.pi * (x + ph))))
    if frame == 15:
        u += 0.8 * np.exp(-(((x - 0.5) ** 2 + (y - 0.5) ** 2 + (z - 0.5) ** 2) / 0.01))
    return u


# --------------------------------------------------------------------------
# Solvers
# --------------------------------------------------------------------------
def cg(b, apply, precond, x0, tol, maxiter):
    """CG; termination on the independently recomputed residual."""
    x = x0.copy()
    r = b - apply(x)
    nb = np.linalg.norm(b)
    true_rel = np.linalg.norm(r) / nb
    if true_rel <= tol:
        return x, 0, true_rel
    z = precond(r)
    p = z.copy()
    rz = float(np.vdot(r, z))
    for it in range(1, maxiter + 1):
        ap = apply(p)
        alpha = rz / float(np.vdot(p, ap))
        x += alpha * p
        r -= alpha * ap
        true_rel = np.linalg.norm(b - apply(x)) / nb
        if true_rel <= tol:
            return x, it, true_rel
        z = precond(r)
        rz_new = float(np.vdot(r, z))
        p = z + (rz_new / rz) * p
        rz = rz_new
    return x, maxiter, true_rel


def make_precond(fx, fy, fz):
    inv = 1.0 / diagonal(fx, fy, fz)
    return lambda r: inv * r


def solve_frame(fx, fy, fz, b, method, x0, tol, maxiter):
    apply = lambda v: apply_A(v, fx, fy, fz)
    if method == "cg":
        return cg(b, apply, lambda r: r.copy(), x0, tol, maxiter)
    if method == "pcg-jacobi":
        return cg(b, apply, make_precond(fx, fy, fz), x0, tol, maxiter)
    raise ValueError(method)


# --------------------------------------------------------------------------
# Frame series
# --------------------------------------------------------------------------
def run_series(n, coeff_kind, frames, tol, maxiter, repeats):
    methods = ("cg", "pcg-jacobi")
    stats = {m: {"zero": [], "warm": [], "times_zero": [], "times_warm": []} for m in methods}
    prev = {m: None for m in methods}
    for frame in range(frames):
        a = coefficient_field(n, coeff_kind, frame)
        fx, fy, fz = face_fields(a)
        xt = exact_solution(n, frame)
        b = apply_A(xt, fx, fy, fz)
        for m in methods:
            x_zero = None
            for label in ("zero", "warm"):
                if label == "warm" and prev[m] is None:
                    continue
                x0 = np.zeros_like(b) if label == "zero" else prev[m]
                best = None
                for _ in range(repeats if n <= 32 else 1):
                    t0 = time.perf_counter()
                    x, it, rel = solve_frame(fx, fy, fz, b, m, x0, tol, maxiter)
                    dt = time.perf_counter() - t0
                    if best is None or dt < best[2]:
                        best = (x, it, dt, rel)
                stats[m][label].append(best[1])
                stats[m]["times_" + label].append(best[2])
                if label == "zero":
                    x_zero = best[0]
            prev[m] = x_zero
    return stats


def summarize(series):
    s = np.asarray(series, dtype=float)
    return {"mean": float(s.mean()), "median": float(np.median(s)),
            "max": float(s.max()), "total": float(s.sum())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--N", type=int, nargs="+", default=[16, 32])
    ap.add_argument("--coeff", nargs="+", default=["const", "var"], choices=["const", "var"])
    ap.add_argument("--frames", type=int, default=30)
    ap.add_argument("--tol", type=float, default=1e-6)
    ap.add_argument("--maxiter", type=int, default=1000)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    results = {}
    for n in args.N:
        for kind in args.coeff:
            stats = run_series(n, kind, args.frames, args.tol, args.maxiter, args.repeats)
            results[f"N={n},{kind}"] = {
                m: {k: (summarize(v) if k != "prev" else None) for k, v in d.items()}
                for m, d in stats.items()
            }
            print(f"\n== N={n} coeff={kind} tol={args.tol:g} frames={args.frames} repeats={args.repeats}")
            print("| method | init | mean | median | max | total |")
            print("|---|---|---|---|---|---|")
            for m in ("cg", "pcg-jacobi"):
                for lab in ("zero", "warm"):
                    s = summarize(stats[m][lab])
                    print(f"| {m} | {lab} | {s['mean']:.1f} | {s['median']:.1f} | {s['max']:.0f} | {s['total']:.0f} |")
                for lab in ("zero", "warm"):
                    t = summarize(stats[m]["times_" + lab])
                    print(f"| {m} time | {lab} | {t['mean']*1e3:.2f} ms | {t['median']*1e3:.2f} ms | {t['max']*1e3:.2f} ms | |")

    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(results, fh, indent=2, ensure_ascii=False)
        print(f"\nsaved {args.out}")


if __name__ == "__main__":
    main()
