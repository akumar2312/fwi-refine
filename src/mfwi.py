"""Physics refinement of deep-learning velocity models by full-waveform inversion (2D acoustic, JAX).

Everything an inversion needs is in this file: the finite-difference wave-equation solver, data processing,
the bounded cosine parameterisation, the misfits, a batched L-BFGS, the multistart schedule (stage 1),
the pixel-level total-variation stage (stage 2) and the metrics. All costs are counted in shot solves
(one forward or one adjoint wave-equation solve for one source). The true model is never used by an inversion.
"""
import math, time, json, functools
import numpy as np
import jax, jax.numpy as jnp

# ----------------------------------------------------------------------------- physics
def ricker(f0, dt, nt, t0):
    t = np.arange(nt) * dt - t0
    a = (np.pi * f0 * t) ** 2
    return ((1 - 2 * a) * np.exp(-a)).astype(np.float32)


class Solver:
    """Second order in time, fourth order in space, damping layer on all four sides."""

    def __init__(self, nz=70, nx=70, dx=10.0, dt=1e-3, nt=1000, f0=15.0, t0=None,
                 src_x=(0, 17, 34, 52, 69), src_z=0, rec_z=0, npad=40, vmax=4700.0, nseg=25, amp=1.0, order=4, fs=False):
        self.nz, self.nx, self.dx, self.dt, self.nt, self.f0 = nz, nx, dx, dt, nt, f0
        self.order, self.fs = order, fs
        self.t0 = 1.0 / f0 if t0 is None else t0
        self.src_x, self.src_z, self.rec_z, self.npad, self.nseg = np.asarray(src_x), src_z, rec_z, npad, nseg
        self.NZ, self.NX = nz + 2 * npad, nx + 2 * npad
        self.w = jnp.asarray(ricker(f0, dt, nt, self.t0) * amp)
        L = npad * dx
        eta0 = 3 * vmax * np.log(1e3) / (2 * L)
        dz = np.maximum(np.maximum(npad - np.arange(self.NZ), np.arange(self.NZ) - (npad + nz - 1)), 0) * dx
        dh = np.maximum(np.maximum(npad - np.arange(self.NX), np.arange(self.NX) - (npad + nx - 1)), 0) * dx
        if fs: dz[:npad] = 0.0                                   # free surface: no damping above the top row
        self.e = jnp.asarray(eta0 * ((dz[:, None] / L) ** 2 + (dh[None, :] / L) ** 2) * dt / 2, jnp.float32)
        top = np.ones((self.NZ, self.NX), np.float32)
        if fs: top[:npad] = 0.0                                   # pressure-release boundary above the first row
        self.top = jnp.asarray(top)
        assert nt % nseg == 0
        assert vmax * dt / dx < 0.6, "unstable time step"

    def shot(self, c2, sx):
        npad, e = self.npad, self.e
        a, b = 1.0 / (1.0 + e), 1.0 - e
        smask = jnp.zeros((self.NZ, self.NX)).at[self.src_z + npad, sx + npad].set(1.0)
        rz = self.rec_z + npad

        order, top = self.order, self.top

        def lap(u):
            r = jnp.roll
            if order == 2:
                return -4.0 * u + r(u, 1, 0) + r(u, -1, 0) + r(u, 1, 1) + r(u, -1, 1)
            return (-5.0 * u + (4 / 3) * (r(u, 1, 0) + r(u, -1, 0) + r(u, 1, 1) + r(u, -1, 1))
                    - (1 / 12) * (r(u, 2, 0) + r(u, -2, 0) + r(u, 2, 1) + r(u, -2, 1)))

        def step(c, w):
            u, up = c
            un = a * (2 * u - b * up + c2 * (lap(u) + w * smask)) * top
            return (un, u), un[rz, npad:npad + self.nx]

        seg = jax.checkpoint(lambda c, ws: jax.lax.scan(step, c, ws))
        z = jnp.zeros((self.NZ, self.NX))
        _, rec = jax.lax.scan(seg, (z, z), self.w.reshape(self.nseg, -1))
        return rec.reshape(self.nt, self.nx)

    def fwd(self, v, sx):
        """v (nz, nx) in m/s, sx (k,) source columns -> (k, nt, nrec)"""
        vp = jnp.pad(v, self.npad, mode="edge")
        c2 = (vp * self.dt / self.dx) ** 2
        return jax.vmap(lambda s: self.shot(c2, s))(sx)


class Solver3D(Solver):
    """3D version: sources and receivers on the surface; receivers every rstep cells in x and y."""

    def __init__(self, nz=40, ny=40, nx=40, dx=25.0, dt=2.5e-3, nt=480, f0=8.0, t0=None, src_xy=((10, 10), (10, 30), (30, 10), (30, 30), (20, 20)),
                 rstep=2, src_z=0, rec_z=0, npad=20, vmax=6100.0, nseg=24, amp=1.0):
        self.nz, self.ny, self.nx, self.dx, self.dt, self.nt, self.f0 = nz, ny, nx, dx, dt, nt, f0
        self.t0 = 1.0 / f0 if t0 is None else t0
        self.src_x = np.arange(len(src_xy)); self.src_xy = np.asarray(src_xy)
        self.src_z, self.rec_z, self.npad, self.nseg = src_z, rec_z, npad, nseg
        self.N = (nz + 2 * npad, ny + 2 * npad, nx + 2 * npad)
        self.w = jnp.asarray(ricker(f0, dt, nt, self.t0) * amp)
        L = npad * dx; eta0 = 3 * vmax * np.log(1e3) / (2 * L)
        def dist(Nn, n): a = np.arange(Nn); return np.maximum(np.maximum(npad - a, a - (npad + n - 1)), 0) * dx
        d = [dist(Nn, n) for Nn, n in zip(self.N, (nz, ny, nx))]
        eta = eta0 * ((d[0][:, None, None] / L) ** 2 + (d[1][None, :, None] / L) ** 2 + (d[2][None, None, :] / L) ** 2)
        self.e = jnp.asarray(eta * dt / 2, jnp.float32)
        ry, rx = np.meshgrid(np.arange(0, ny, rstep), np.arange(0, nx, rstep), indexing="ij")
        self.ry, self.rx = jnp.asarray(ry.ravel() + npad), jnp.asarray(rx.ravel() + npad); self.nrec = ry.size
        assert nt % nseg == 0 and vmax * dt / dx < 0.49, "unstable time step"

    def shot(self, c2, si):
        npad, e = self.npad, self.e
        a, b = 1.0 / (1.0 + e), 1.0 - e
        sy, sx = jnp.asarray(self.src_xy)[si, 0], jnp.asarray(self.src_xy)[si, 1]
        smask = jnp.zeros(self.N).at[self.src_z + npad, sy + npad, sx + npad].set(1.0)
        rz = self.rec_z + npad

        def lap(u):
            r = jnp.roll; o = 0.0
            for ax in range(3):
                o = o + (4 / 3) * (r(u, 1, ax) + r(u, -1, ax)) - (1 / 12) * (r(u, 2, ax) + r(u, -2, ax))
            return o - 7.5 * u

        def step(c, w):
            u, up = c
            un = a * (2 * u - b * up + c2 * (lap(u) + w * smask))
            return (un, u), un[rz, self.ry, self.rx]

        seg = jax.checkpoint(lambda c, ws: jax.lax.scan(step, c, ws))
        z = jnp.zeros(self.N)
        _, rec = jax.lax.scan(seg, (z, z), self.w.reshape(self.nseg, -1))
        return rec.reshape(self.nt, self.nrec)


# ----------------------------------------------------------------------------- processing
def butter(f, fmin=None, fmax=None, order=6):
    """zero-phase squared-magnitude Butterworth response on frequencies f"""
    H = np.ones_like(f)
    if fmin:
        H = H / (1 + (fmin / np.maximum(f, 1e-6)) ** (2 * order))
    if fmax:
        H = H / (1 + (f / fmax) ** (2 * order))
    return H.astype(np.float32)


def filt(d, H, n):
    """filter along axis -2 (time) with zero padding to length 2n"""
    D = jnp.fft.rfft(d, n=2 * n, axis=-2)
    return jnp.fft.irfft(D * H[:, None], n=2 * n, axis=-2)[..., :n, :]


# ----------------------------------------------------------------------------- parameterisation
class Param:
    """v = vmin + (vmax - vmin) sigmoid(q0 + sum_k s_k z_k phi_k), phi_k separable DCT functions (2D or 3D); z has a
    standard normal prior. Coefficients are nested: a K-model is a Kmax-model whose other coefficients are zero."""

    def __init__(self, q0, K, Kmax=24, vmin=1400.0, vmax=4700.0, kc=6.0, qsd=0.8):
        shape = q0.shape; self.dim = len(shape)
        self.vmin, self.vmax, self.K, self.Kmax, self.n = vmin, vmax, K, Kmax, K ** self.dim
        def dct(N, K):
            i = np.arange(N)[:, None]; k = np.arange(K)[None, :]
            B = np.sqrt(2.0 / N) * np.cos(np.pi * (2 * i + 1) * k / (2 * N)); B[:, 0] /= np.sqrt(2.0)
            return B * np.sqrt(N)                                   # unit RMS per basis function
        Bs = [dct(N, Kmax) for N in shape]
        g = np.meshgrid(*[np.arange(Kmax)] * self.dim, indexing="ij")
        s = 1.0 / (1.0 + sum(x ** 2 for x in g) / kc ** 2)
        if self.dim == 2: var = np.einsum("ik,jl,kl->ij", Bs[0] ** 2, Bs[1] ** 2, s ** 2)
        else: var = np.einsum("ik,jl,mn,kln->ijm", Bs[0] ** 2, Bs[1] ** 2, Bs[2] ** 2, s ** 2)
        s = s * qsd / np.sqrt(var).mean()                           # pointwise prior s.d. of q is qsd at K = Kmax
        sl = (slice(0, K),) * self.dim
        self.B = [jnp.asarray(B[:, :K]) for B in Bs]; self.s = jnp.asarray(s[sl])
        self.q0 = jnp.asarray(q0)

    def v(self, z):
        Z = self.s * z.reshape((self.K,) * self.dim)
        if self.dim == 2: q = self.B[0] @ Z @ self.B[1].T
        else: q = jnp.einsum("ia,jb,kc,abc->ijk", self.B[0], self.B[1], self.B[2], Z)
        return self.vmin + (self.vmax - self.vmin) * jax.nn.sigmoid(self.q0 + q)

    @staticmethod
    def q_of(v, vmin=1400.0, vmax=4700.0):
        p = np.clip((np.asarray(v) - vmin) / (vmax - vmin), 1e-4, 1 - 1e-4)
        return np.log(p / (1 - p)).astype(np.float32)


def embed(z, K_from, K_to, dim=2):
    """nested coefficients: zero padding (K_to >= K_from) or truncation"""
    z = np.asarray(z); lead = z.shape[:-1]
    z = z.reshape(lead + (K_from,) * dim)
    out = np.zeros(lead + (K_to,) * dim, np.float32)
    sl = (Ellipsis,) + (slice(0, min(K_from, K_to)),) * dim
    out[sl] = z[sl]
    return out.reshape(lead + (K_to ** dim,))


# ----------------------------------------------------------------------------- problem and engine
BANDS = (5.0, 7.0, 10.0, 14.0, 20.0, 30.0)                      # fmax of the frequency bands; the last one is the reference band
K_OF_BAND = (8, 8, 16, 16, 24, 24)


class Engine:
    """Wraps the solver into jitted, batched objectives and counts shot solves."""

    def __init__(self, solver, dec=4, fmax_ref=30.0):
        self.S, self.dec = solver, dec
        self.nt_d = solver.nt // dec
        f = np.fft.rfftfreq(2 * solver.nt, solver.dt)
        self.solves = 0
        self.fmax_ref = fmax_ref
        self.f_dec = np.fft.rfftfreq(2 * self.nt_d, solver.dt * dec)
        self._f_raw = f
        self.params = {}
        S = solver

        def proc(v, sx, Href):                                  # raw simulation -> processed reference data
            return filt(S.fwd(v, sx), Href, S.nt)[:, ::dec, :]
        self._proc = proc

        def mis(p, d, w, sig, tau, misfit):
            """p, d (k, nt_d, nrec) band-filtered; w (nrec,) receiver weights"""
            if misfit == "l2":
                return 0.5 * jnp.sum(w * ((p - d) / sig) ** 2)
            if misfit == "env":
                def env(x):
                    X = jnp.fft.fft(x, axis=-2); n = x.shape[-2]
                    h = jnp.zeros(n).at[0].set(1).at[1:(n + 1) // 2].set(2)
                    if n % 2 == 0: h = h.at[n // 2].set(1)
                    a = jnp.fft.ifft(X * h[:, None], axis=-2)
                    return jnp.sqrt(jnp.real(a) ** 2 + jnp.imag(a) ** 2 + 1e-12 * sig ** 2)
                return 0.5 * jnp.sum(w * ((env(p) - env(d)) / sig) ** 2)
            dd = jnp.sum(d ** 2, -2)                             # (k, nrec)
            if misfit == "ncc":
                c = jnp.sum(p * d, -2) / jnp.sqrt(jnp.sum(p ** 2, -2) * dd + 1e-20 * sig ** 4)
                return jnp.sum(w * dd / sig ** 2 * (1 - c))
            if misfit == "w2":                                   # trace-wise 1D W2 with softplus normalisation
                t = jnp.arange(p.shape[-2], dtype=jnp.float32)
                sc = 0.2 * jnp.max(jnp.abs(d), -2, keepdims=True) + 1e-6 * sig
                def pdf(x): f_ = jax.nn.softplus(x / sc); return f_ / jnp.sum(f_, -2, keepdims=True)
                fp, fd = pdf(p), pdf(d)
                Fp, Fd = jnp.cumsum(fp, -2), jnp.cumsum(fd, -2)
                def one(Fp1, fp1, Fd1):
                    Ginv = jnp.interp(Fp1, Fd1, t)
                    return jnp.sum((t - Ginv) ** 2 * fp1)
                W = jax.vmap(jax.vmap(one, in_axes=(1, 1, 1)), in_axes=(0, 0, 0))(Fp, fp, Fd)   # (k, nrec)
                return jnp.sum(w * dd / sig ** 2 * W / tau ** 2)
            raise ValueError(misfit)
        self._mis = mis

        @functools.partial(jax.jit, static_argnames=("misfit",))
        def vg(V, sx, Href, Hb, d, w, sig, tau, misfit):
            def f(v):
                p = filt(proc(v, sx, Href), Hb, self.nt_d)
                return mis(p, d, w, sig, tau, misfit)
            return jax.vmap(jax.value_and_grad(f))(V)
        self._vg = vg

        @jax.jit
        def pred(V, sx, Href):
            return jax.vmap(lambda v: proc(v, sx, Href))(V)
        self._pred = pred

    # --- parameterisation helpers (jitted per K)
    def param_fns(self, P):
        key = (id(P),)
        if key not in self.params:
            vz = jax.jit(jax.vmap(P.v))
            def pull(Z, G):                                      # chain rule from dJ/dv to dJ/dz
                _, f = jax.vjp(jax.vmap(P.v), Z); return f(G)[0]
            self.params[key] = (vz, jax.jit(pull))
        return self.params[key]


class Problem:
    """Observed data, noise model, initial model and everything an inversion may use (not the true model)."""

    def __init__(self, eng, d_raw, sigma_model, noise_frac=0.01, fmin=3.0, v_init=None, seed=0, name="",
                 bands=BANDS, levels=K_OF_BAND, vmin=1400.0, vmax=4700.0, v_low=1500.0):
        self.eng, self.name, self.fmin = eng, name, fmin
        self.bands, self.k_of_band, self.Kmax, self.v_low = tuple(bands), tuple(levels), max(levels), v_low
        self.levels = tuple(sorted(set(levels)))
        S = eng.S
        self.Href = jnp.asarray(butter(eng._f_raw, fmin, eng.fmax_ref))
        d = np.asarray(filt(jnp.asarray(d_raw, jnp.float32), self.Href, S.nt))[:, ::eng.dec, :]
        rng = np.random.default_rng(1000 + seed)
        self.sig_noise = noise_frac * float(np.sqrt(np.mean(d ** 2)))
        self.d = jnp.asarray(d + self.sig_noise * rng.standard_normal(d.shape), jnp.float32)
        self.sigma = float(np.sqrt(self.sig_noise ** 2 + sigma_model ** 2))
        nrec = d.shape[-1]
        val = np.zeros(nrec, np.float32); val[2::5] = 1.0
        self.w_tr, self.w_val = jnp.asarray(1 - val), jnp.asarray(val)
        self.N_tr = int(d.shape[0] * d.shape[1] * (1 - val).sum())
        self.N_val = int(d.shape[0] * d.shape[1] * val.sum())
        self.eps_tol = 2.0 * math.sqrt(self.N_tr / 2.0)        # two standard deviations of J = chi^2 / 2
        self.Hb = [jnp.asarray(butter(eng.f_dec, None, fm) if fm < eng.fmax_ref else np.ones_like(eng.f_dec)) for fm in self.bands]
        self.db = [filt(self.d, H, eng.nt_d) for H in self.Hb]
        self.v_init = np.asarray(v_init, np.float32)
        self.dim = self.v_init.ndim
        self.q0 = Param.q_of(self.v_init, vmin, vmax)
        self.P = {K: Param(self.q0, K, Kmax=self.Kmax, vmin=vmin, vmax=vmax) for K in self.levels}
        self.extent = min(self.v_init.shape) * eng.S.dx
        self.nsrc = d.shape[0]

    def chi2_of_v(self, v):
        """reduced data misfit 2 J_data / N of a velocity model (used only to report the misfit of the true model)"""
        p = self.eng._pred(jnp.asarray(v, jnp.float32)[None], jnp.asarray(self.eng.S.src_x), self.Href)[0]
        return float(jnp.sum(self.w_tr * ((p - self.d) / self.sigma) ** 2) / self.N_tr)

    def n(self, K): return K ** self.dim
    def embed(self, Z, K_from, K_to): return embed(Z, K_from, K_to, self.dim)

    # --- objectives on z (batched); every call is counted
    def vg(self, Z, K, band, shots, misfit="l2", prior=True):
        eng, P = self.eng, self.P[K]
        vz, pull = eng.param_fns(P)
        Z = jnp.asarray(Z, jnp.float32)
        sh = np.asarray(sorted(shots))
        V = vz(Z)
        f, G = eng._vg(V, jnp.asarray(eng.S.src_x[sh]), self.Href, self.Hb[band], self.db[band][sh],
                       self.w_tr, self.sigma, 1.0 / self.bands[band] / (eng.S.dt * eng.dec), misfit)
        eng.solves += 2 * len(Z) * len(sh)
        g = pull(Z, G)
        if prior:
            f = f + 0.5 * jnp.sum(Z ** 2, 1); g = g + Z
        return np.asarray(f, np.float64), np.asarray(g, np.float64)

    def evaluate(self, Z, K, band):
        """one forward solve per member and shot gives band misfit, reference misfit, validation misfit and predictions"""
        eng = self.eng
        vz, _ = eng.param_fns(self.P[K])
        V = vz(jnp.asarray(Z, jnp.float32))
        p = eng._pred(V, jnp.asarray(eng.S.src_x), self.Href)          # (B, ns, nt_d, nrec)
        eng.solves += len(Z) * self.nsrc
        pz = 0.5 * np.sum(np.asarray(Z) ** 2, 1)
        r_ref = (p - self.d[None]) / self.sigma
        pb = filt(p, self.Hb[band], eng.nt_d)
        r_b = (pb - self.db[band][None]) / self.sigma
        out = dict(
            J_ref=np.asarray(0.5 * jnp.sum(self.w_tr * r_ref ** 2, (1, 2, 3))) + pz,
            J_ref_data=np.asarray(0.5 * jnp.sum(self.w_tr * r_ref ** 2, (1, 2, 3))),
            J_band=np.asarray(0.5 * jnp.sum(self.w_tr * r_b ** 2, (1, 2, 3))) + pz,
            E_val=np.asarray(0.5 * jnp.sum(self.w_val * r_b ** 2, (1, 2, 3))) / max(self.N_val, 1),
            E_val_ref=np.asarray(0.5 * jnp.sum(self.w_val * r_ref ** 2, (1, 2, 3))) / max(self.N_val, 1),
            pred_band=np.asarray(pb), V=np.asarray(V))
        out["phase"] = phase_skip(out["pred_band"], np.asarray(self.db[band]), self.bands[band], eng.S.dt * eng.dec)
        return out

def phase_skip(p, d, fmax, dt):
    """energy-weighted fraction of the observed signal whose instantaneous phase differs from the prediction by more than
    a quarter cycle (pi/2), from analytic signals. p (B, ns, nt, nrec), d (ns, nt, nrec) -> (B,). fmax, dt kept for the interface."""
    n = p.shape[-2]
    h = np.zeros(n); h[0] = 1; h[1:(n + 1) // 2] = 2
    if n % 2 == 0: h[n // 2] = 1
    ap = np.fft.ifft(np.fft.fft(p, axis=-2) * h[:, None], axis=-2)
    ad = np.fft.ifft(np.fft.fft(d, axis=-2) * h[:, None], axis=-2)
    dphi = np.abs(np.angle(ap * np.conj(ad)[None]))
    w = np.abs(ad) ** 2
    return np.sum(w[None] * (dphi > np.pi / 2), axis=(1, 2, 3)) / np.sum(w)


# ----------------------------------------------------------------------------- batched L-BFGS
def lbfgs(fg, Z, iters, m=8, max_ls=6, step0=0.5, budget=None, eng=None, state=None):
    """minimise each row of Z independently. fg(Z) -> (f (B,), g (B, n)). Returns Z, f, state."""
    Z = np.array(Z, np.float64); B, n = Z.shape
    if state is None or state["n"] != n:
        f, g = fg(Z); state = dict(S=[], Y=[], n=n, f=f, g=g, first=True)
    f, g = state["f"], state["g"]
    for it in range(iters):
        if budget is not None and eng.solves >= budget: break
        q = g.copy(); al = []
        for s, y in zip(reversed(state["S"]), reversed(state["Y"])):
            rho = 1.0 / np.maximum(np.sum(y * s, 1), 1e-12); a = rho * np.sum(s * q, 1); q -= a[:, None] * y; al.append((rho, a))
        if state["S"]:
            s, y = state["S"][-1], state["Y"][-1]
            q *= (np.sum(s * y, 1) / np.maximum(np.sum(y * y, 1), 1e-12))[:, None]
        else:
            q *= (step0 / np.maximum(np.linalg.norm(g, axis=1), 1e-12))[:, None]
        for (s, y), (rho, a) in zip(zip(state["S"], state["Y"]), reversed(al)):
            b = rho * np.sum(y * q, 1); q += (a - b)[:, None] * s
        p = -q
        dg = np.sum(p * g, 1)
        bad = dg >= 0
        if bad.any():                                            # reset to steepest descent
            p[bad] = -g[bad] * (step0 / np.maximum(np.linalg.norm(g[bad], axis=1), 1e-12))[:, None]; dg = np.sum(p * g, 1)
        t = np.ones(B); done = np.zeros(B, bool); Zn, fn, gn_ = Z.copy(), f.copy(), g.copy()
        for _ in range(max_ls):
            Zt = Z + t[:, None] * p
            ft, gt = fg(Zt)
            ok = (ft <= f + 1e-4 * t * dg) & np.isfinite(ft) & ~done
            Zn[ok], fn[ok], gn_[ok] = Zt[ok], ft[ok], gt[ok]; done |= ok
            if done.all(): break
            t = np.where(done, t, 0.3 * t)
        s, y = Zn - Z, gn_ - g
        good = done & (np.sum(s * y, 1) > 1e-10)
        if good.any():
            s[~good] = 0.0; y[~good] = 0.0
            state["S"].append(s); state["Y"].append(y)
            state["S"], state["Y"] = state["S"][-m:], state["Y"][-m:]
        Z, f, g = Zn, fn, gn_
        if not done.any(): break
    state["f"], state["g"] = f, g
    return Z, f, state



# ----------------------------------------------------------------------------- metrics
def ssim(a, b, rng_=3300.0, s=1.5):
    from scipy.ndimage import gaussian_filter as gf
    C1, C2 = (0.01 * rng_) ** 2, (0.03 * rng_) ** 2
    ma, mb = gf(a, s), gf(b, s)
    va, vb, cab = gf(a * a, s) - ma ** 2, gf(b * b, s) - mb ** 2, gf(a * b, s) - ma * mb
    return float(np.mean(((2 * ma * mb + C1) * (2 * cab + C2)) / ((ma ** 2 + mb ** 2 + C1) * (va + vb + C2))))


def model_metrics(v, v_true, v_init):
    rmse = float(np.sqrt(np.mean((v - v_true) ** 2))); r0 = float(np.sqrt(np.mean((v_init - v_true) ** 2)))
    return dict(rmse=rmse, rmse_init=r0, rel=rmse / r0, ssim=ssim(v, v_true), success=bool(rmse <= 0.5 * r0))


# ----------------------------------------------------------------------------- inversion runner
DEFAULTS = dict(budget=24000, polish_frac=0.8, P=8, init_sd=0.5, refine_iters=5)


class Run:
    """One inversion of one problem with one method. The true model is never seen."""

    def __init__(self, prob, method, seed=0, cfg=None, log=print):
        self.pb, self.method, self.seed = prob, method, seed
        self.c = dict(DEFAULTS, **(cfg or {}))
        self.rng = np.random.default_rng(seed)
        self.eng = prob.eng; self.start = self.eng.solves; self.budget = self.start + self.c["budget"]
        self.hist, self.events, self.log = [], [], log
        self.t0 = time.time()

    def used(self): return self.eng.solves - self.start
    def left(self): return self.budget - self.eng.solves

    def init_pop(self, P, K):
        Z = self.c["init_sd"] * np.random.default_rng(500 + self.seed).standard_normal((P, self.pb.n(K)))
        Z[0] = 0.0
        return Z

    def record(self, ev, K, band, tag):
        i = int(np.argmin(ev["J_ref"]))
        self.hist.append(dict(solves=self.used(), J_ref=float(ev["J_ref"][i]), J_band=float(np.min(ev["J_band"])), band=band, K=K,
                              E_val=float(ev["E_val_ref"][i]), phase=float(ev["phase"].min()), tag=tag, t=time.time() - self.t0))
        return i

    def polish(self, Z, K):
        """exploitation stage of every population method: the best member on the reference objective with the remaining budget"""
        pb = self.pb; nb = len(pb.bands)
        ev = pb.evaluate(Z, K, nb - 1); i = int(np.argmin(ev["J_ref"])); self.record(ev, K, nb - 1, "polish_start")
        zb = Z[i:i + 1].copy(); st = None
        while self.eng.solves < self.budget - 4 * pb.nsrc:
            zb, f, st = lbfgs(lambda X: pb.vg(X, K, nb - 1, range(pb.nsrc), "l2"), zb, self.c["refine_iters"], budget=self.budget - pb.nsrc, eng=self.eng, state=st)
            if len(st["S"]) == 0: break
        Z = Z.copy(); Z[i] = zb[0]
        return Z


    def run_schedule(self, P=1, misfit="l2"):
        """stage 1: multiscale inversion of P members (member 0 = the starting model) in the bounded cosine basis;
        with P > 1 the best member is polished alone with the last (1 - polish_frac) of the budget"""
        pb, c = self.pb, self.c
        nb = len(pb.bands); per_band = c["budget"] * (c["polish_frac"] if P > 1 else 1.0) / nb
        K = pb.k_of_band[0]; Z = self.init_pop(P, K)
        for b in range(nb):
            if pb.k_of_band[b] != K: Z = pb.embed(Z, K, pb.k_of_band[b]); K = pb.k_of_band[b]
            end = self.start + (b + 1) * per_band
            st = None
            while self.eng.solves < end - 2 * P * pb.nsrc:
                fg = lambda X, m=misfit: pb.vg(X, K, b, range(pb.nsrc), m)
                Z, f, st = lbfgs(fg, Z, c["refine_iters"], budget=end, eng=self.eng, state=st)
                if st.get("stalled"): break
            ev = pb.evaluate(Z, K, b); self.record(ev, K, b, "band_end")
        if P > 1: Z = self.polish(Z, K)
        ev = pb.evaluate(Z, K, nb - 1); i = self.record(ev, K, nb - 1, "final")
        out = dict(z=Z[i], K=K, v=ev["V"][i], J_ref=float(ev["J_ref"][i]), chi2=float(2 * ev["J_ref_data"][i] / pb.N_tr),
                   E_val=float(ev["E_val_ref"][i]), all_v=ev["V"], all_J=ev["J_ref"])
        return out


METHODS = {
    "ms_l2":      lambda r: r.run_schedule(P=1, misfit="l2"),          # single start (ablation)
    "multistart": lambda r: r.run_schedule(P=r.c["P"], misfit="l2"),   # stage 1 of the proposed refinement
}


def run_method(prob, method, v_true, seed=0, cfg=None):
    """run one stage-1 method; v_true is used only for the metrics added to the output"""
    r = Run(prob, method, seed, cfg)
    t = time.time()
    out = METHODS[method](r)
    out.update(model_metrics(out["v"], v_true, prob.v_init))
    out["solves"] = r.used(); out["wall"] = time.time() - t; out["hist"] = r.hist; out["events"] = r.events
    return out


def pixel_stage(pb, v0, alphas=(0.01, 0.03, 0.1), budget=9000, vmin=1400.0, vmax=4700.0, eps=10.0, iters=5):
    """Final pixel-level stage: v = vmin + (vmax - vmin) sigmoid(q), one q per cell, started at v0.
    Objective per candidate a: J_data(v) (reference band, training receivers) + lam_a TV_eps(v), with lam_a = a J_data(v0) / TV(v0).
    The candidates run in parallel and share the budget; the returned pick minimises the misfit of the held-out receivers
    (the true model is not used)."""
    eng, S = pb.eng, pb.eng.S
    shape = np.asarray(v0).shape; sx = jnp.asarray(S.src_x)
    tau = 1.0 / pb.bands[-1] / (S.dt * eng.dec)

    def tv(v):
        dz = v[1:, :-1] - v[:-1, :-1]; dx = v[:-1, 1:] - v[:-1, :-1]
        return jnp.sum(jnp.sqrt(dz ** 2 + dx ** 2 + eps ** 2))
    tvg = jax.jit(jax.vmap(jax.value_and_grad(tv)))
    vq = jax.jit(lambda Q: vmin + (vmax - vmin) * jax.nn.sigmoid(Q.reshape((-1,) + shape)))

    def data(Q):
        V = vq(jnp.asarray(Q, jnp.float32))
        f, G = eng._vg(V, sx, pb.Href, pb.Hb[-1], pb.db[-1], pb.w_tr, pb.sigma, tau, "l2")
        eng.solves += 2 * len(Q) * pb.nsrc
        return V, f, G
    q0 = Param.q_of(v0, vmin, vmax).ravel().astype(np.float64)
    V0, f0, _ = data(q0[None]); t0, _ = tvg(V0)
    lam = jnp.asarray([a * float(f0[0]) / float(t0[0]) for a in alphas], jnp.float32)

    def fg(Q):
        V, f, G = data(Q); t, gt = tvg(V)
        g = (G + lam[:, None, None] * gt) * (V - vmin) * (vmax - V) / (vmax - vmin)
        return np.asarray(f + lam * t, np.float64), np.asarray(g.reshape(len(Q), -1), np.float64)
    Q = np.repeat(q0[None], len(alphas), 0); end = eng.solves + budget; st = None
    while eng.solves < end - 4 * len(alphas) * pb.nsrc:
        Q, f, st = lbfgs(fg, Q, iters, budget=end, eng=eng, state=st)
        if len(st["S"]) == 0: break
    V = np.asarray(vq(jnp.asarray(Q, jnp.float32)))
    p = eng._pred(jnp.asarray(V), sx, pb.Href); eng.solves += len(V) * pb.nsrc
    r = (p - pb.d[None]) / pb.sigma
    chi2 = np.asarray(jnp.sum(pb.w_tr * r ** 2, (1, 2, 3))) / pb.N_tr
    E_val = np.asarray(0.5 * jnp.sum(pb.w_val * r ** 2, (1, 2, 3))) / max(pb.N_val, 1)
    pick = int(np.argmin(E_val))
    return V[pick], dict(V=V, chi2=chi2, E_val=E_val, pick=pick, alphas=np.asarray(alphas), lam=np.asarray(lam), chi2_start=2 * float(f0[0]) / pb.N_tr)


def to_json(o):
    if isinstance(o, dict): return {k: to_json(v) for k, v in o.items() if not isinstance(v, np.ndarray) or v.size < 50}
    if isinstance(o, (list, tuple)): return [to_json(v) for v in o]
    if isinstance(o, (np.floating,)): return float(o)
    if isinstance(o, (np.integer,)): return int(o)
    if isinstance(o, np.bool_): return bool(o)
    if isinstance(o, np.ndarray): return o.tolist()
    return o