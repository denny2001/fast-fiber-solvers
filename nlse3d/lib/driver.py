#!/usr/bin/env python
"""nlse3d/lib/driver.py -- driver of one (x, y, t) propagation (the reference driver run3d.py; nlse3d/run.py wraps it) (PLAN_LEVEL_1 "common3d/run3d.py", "Output npz").

    python common3d/run3d.py --params params3d_<tag>.yaml --out rounds/ [--device cuda]
    python common3d/run3d.py --params params3d_<tag>.yaml --out rounds/ --resume [--L <um>]

Reads the YAML (keys of common3d/params3d_template.yaml), builds the 256^2 grid, the modes of
common3d/modes256_<fiber>.npz, the launch, the disorder and the noise seed, runs gp3d_solver.Solver3D, and writes

    <out>/run_<tag>.npz     the saved quantities of PLAN_LEVEL_1 "Output npz" (rewritten at every checkpoint, so that a
                            stopped run leaves its result up to the last checkpoint)
    <out>/ckpt_<tag>.pt     the solver state (carried field, step, disorder knots and generator state, absorbed energy)
                            every checkpoint_every_um and at the end; --resume continues from it bit for bit (test 0.7),
                            and --L extends the run beyond its first length

Launch (PLAN_LEVEL_1 "Launch"): the Gaussian amplitude sqrt(P/(pi sigma^2)) exp(-((x - off_axis)^2 + y^2)/(2 sigma^2))
projected on the Loewdin guided modes of the 256^2 grid, c_L = sqrt(dx dy) sum_xy conj(F_L) gauss (the path of D's
`gaussian_guided` launch, run_3m.py build_launch_modal); the phases of modes 1 and up multiplied by exp(i phi),
phi = numpy.random.RandomState(seed).uniform(0, 2 pi, (1, M_g - 1)) as there; then every c scaled by one factor so that
sum |c|^2 = peak_power exactly. Temporal envelope exp(-2 ln 2 t^2 / tau^2) in amplitude (intensity FWHM tau), the same
for every mode; `pulse: cw` uses 1.

Noise (seed_noise_photons = p): for every guided mode m and frequency bin k, c~_mk complex Gaussian with
<|c~_mk|^2> = p hbar omega_k nt / dt (bin energy (dt/nt) |c~|^2, so p photons per mode and bin), from
numpy.random.default_rng([seed, 7]); psi_noise = IFFT_t( sum_m c~_mk F_L,m / sqrt(dx dy) ).

time_coupling (default true): false runs every operator in D's form with omega/c replaced by k0 (gp3d_solver
`dispersion="uncoupled"`: k(omega) = k0 n0, k_ref = k0 n0, k1_ref = 0, kw = k0), so that each time bin is an
independent 2D trajectory at its own power (the null run of 2null/); true leaves the model unchanged.

spectral_absorber_THz (default null = off, every result bit for bit as without the key) and spectral_absorber_strength
(1/um): the frequency-domain absorber of gp3d_solver (module docstring), a_k = strength ((|df_k| - f_a)/(f_edge - f_a))^2
beyond f_a = spectral_absorber_THz from the carrier; the removed energy is saved as energy_absorbed_spectral.

Seeds: launch phases numpy RandomState(seed); disorder torch.manual_seed(seed) right before the first knot draw (D's
rule); noise numpy default_rng([seed, 7]). All three are stored in `seeds_json`.

Exit status: 0 done, 3 edge rule (the energy fraction in the outer 10 % of the time or frequency window exceeded
edge_stop_fraction at a save point; checkpoint and result written to that z).
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import model3d as g3                                                         # noqa: E402
import fibers as fibersD                                                     # noqa: E402  (D)

DEFAULTS = {
    "fiber": "wu-grin-squeezed", "lambda0_um": 1.064, "peak_power": 35000.0, "pulse": "gaussian",
    "tau_fwhm_ps": 15.0, "nt": 2048, "dt_ps": 0.05, "xy_res": 256, "L": 1.0e6, "dz": 5.0, "sigma": 6.0,
    "off_axis": 5.0, "launch_M": "guided", "seed": 1, "disorder_type": "bandlimited", "disorder_rms": 3.0e-4,
    "disorder_lperp_um": 100.0, "disorder_lz_um": 1.0e4, "disorder_update_steps": 50, "absorber_width_um": 30.0,
    "absorber_strength": 2.5e-3, "seed_noise_photons": 1.0, "output_every_um": 1.0e4, "xy_maps_at_um": [],
    "edge_stop_fraction": 1.0e-5, "kerr_scale": 1.0,
    # keys beyond the PLAN_LEVEL_1 list (defaults are the plan's behavior)
    "dispersion": "full", "checkpoint_every_um": 1.0e5, "compile": True, "modes_file": None, "time_coupling": True,
    "sellmeier_range_check": True, "spectral_absorber_THz": None, "spectral_absorber_strength": None,
}
FLOAT_KEYS = ("lambda0_um", "peak_power", "tau_fwhm_ps", "dt_ps", "L", "dz", "sigma", "off_axis", "disorder_rms",
              "disorder_lperp_um", "absorber_width_um", "seed_noise_photons", "output_every_um", "edge_stop_fraction",
              "kerr_scale", "checkpoint_every_um")
INT_KEYS = ("nt", "xy_res", "seed", "disorder_update_steps")


def load_params(path, L_override=None):
    with open(path) as fh:
        raw = yaml.safe_load(fh) or {}
    unknown = sorted(set(raw) - set(DEFAULTS))
    if unknown:
        raise KeyError(f"{path}: unknown keys {unknown} (see common3d/params3d_template.yaml)")
    p = dict(DEFAULTS)
    p.update(raw)
    for k in FLOAT_KEYS:                    # PyYAML reads 3.0e5 as a string (YAML 1.1); convert explicitly
        p[k] = float(p[k])
    for k in INT_KEYS:
        p[k] = int(p[k])
    if isinstance(p["disorder_lz_um"], str) and p["disorder_lz_um"].strip().lower() not in ("static", "inf"):
        p["disorder_lz_um"] = float(p["disorder_lz_um"])
    elif p["disorder_lz_um"] is not None and not isinstance(p["disorder_lz_um"], str):
        p["disorder_lz_um"] = float(p["disorder_lz_um"])
    if p["absorber_strength"] is not None:
        p["absorber_strength"] = float(p["absorber_strength"])
    for k in ("spectral_absorber_THz", "spectral_absorber_strength"):
        if p[k] is not None:
            p[k] = float(p[k])
    if p["spectral_absorber_THz"] is None and p["spectral_absorber_strength"] is not None:
        raise ValueError("spectral_absorber_strength is set but spectral_absorber_THz is null")
    p["xy_maps_at_um"] = [float(v) for v in (p["xy_maps_at_um"] or [])]
    p["compile"] = bool(p["compile"])
    if not isinstance(p["time_coupling"], bool):
        raise ValueError("time_coupling must be true or false")
    if not isinstance(p["sellmeier_range_check"], bool):
        raise ValueError("sellmeier_range_check must be true or false")
    if not p["time_coupling"] and p["dispersion"] != "full":
        raise ValueError("time_coupling: false sets the operator itself; leave dispersion at full")
    if p["disorder_type"] in (None, "none", "None") or p["disorder_rms"] == 0.0:
        p["disorder_type"] = None
    if L_override is not None:
        p["L"] = float(L_override)
    if abs(p["lambda0_um"] - g3.LAMBDA0) > 1e-12:
        raise ValueError("lambda0_um must be 1.064 (the modes256 file is solved at that carrier)")
    if p["xy_res"] != 256:
        raise ValueError("xy_res must be 256 (the crop of D's 512^2 grid)")
    if p["pulse"] not in ("gaussian", "cw"):
        raise ValueError("pulse must be gaussian or cw")
    if str(p["launch_M"]) != "guided":
        raise ValueError("launch_M must be guided")
    if p["peak_power"] > 1.0e5:
        raise ValueError("peak_power above 100 kW is not allowed in this study")
    for k in ("L", "output_every_um", "checkpoint_every_um"):
        n = p[k] / p["dz"]
        if abs(n - round(n)) > 1e-9 * max(1.0, n):
            raise ValueError(f"{k} = {p[k]} is not a multiple of dz = {p['dz']}")
    if round(p["checkpoint_every_um"] / p["dz"]) % round(p["output_every_um"] / p["dz"]) != 0:
        raise ValueError("checkpoint_every_um must be a multiple of output_every_um")
    return p


def params_tag(path):
    name = os.path.basename(path)
    for suf in (".yaml", ".yml"):
        if name.endswith(suf):
            name = name[:-len(suf)]
    for pre in ("params3d_", "params_"):
        if name.startswith(pre):
            name = name[len(pre):]
    return name


# --------------------------------------------------------------------------------------------- launch and noise
def spatial_launch(x, y, F_L, peak_power, sigma, off_axis, seed, dx, dy):
    """(c [M_g] numpy complex128, field_xy [nx, ny] torch complex128, info) of the launch described in the docstring."""
    dev = F_L.device
    X, Y = np.meshgrid(x, y, indexing="ij")
    amp = np.sqrt(peak_power / (np.pi * sigma ** 2))
    gauss = torch.as_tensor(amp * np.exp(-((X - off_axis) ** 2 + Y ** 2) / (2 * sigma ** 2)), dtype=torch.complex128,
                            device=dev)
    P_gauss = float((gauss.abs() ** 2).sum()) * dx * dy
    c0 = (math.sqrt(dx * dy) * torch.einsum("mxy,xy->m", F_L.conj(), gauss)).cpu().numpy()
    Mg = c0.size
    rng = np.random.RandomState(int(seed))
    phi = rng.uniform(0.0, 2 * np.pi, size=(1, Mg - 1))
    c = c0.copy()
    c[1:] = c[1:] * np.exp(1j * phi[0])
    P_g = float(np.sum(np.abs(c) ** 2))
    c = c * math.sqrt(peak_power / P_g)
    field = torch.einsum("mxy,m->xy", F_L, torch.as_tensor(c, dtype=torch.complex128, device=dev)) / math.sqrt(dx * dy)
    info = {"P_gauss_grid": P_gauss, "P_guided_before_scaling": P_g, "guided_capture": P_g / peak_power,
            "scale_factor_power": peak_power / P_g, "P_field_xy": float((field.abs() ** 2).sum()) * dx * dy}
    return c, field, info


def envelope(t, pulse, tau_fwhm):
    if pulse == "cw":
        return np.ones_like(t)
    return np.exp(-2.0 * np.log(2.0) * t ** 2 / tau_fwhm ** 2)


def noise_field(F_L, omega, nt, dt, photons, seed, dx, dy):
    """psi_noise [nt, nx, ny] (torch, F_L's device) with p photons per guided mode and frequency bin; returns
    (psi_noise, expected energy sum_mk p hbar omega_k, drawn energy (dt/nt) sum |c~|^2)."""
    dev = F_L.device
    Mg = F_L.shape[0]
    rng = np.random.default_rng([int(seed), 7])
    var = photons * g3.HBAR_W_PS2 * np.asarray(omega) * nt / dt                 # <|c~_mk|^2>, [nt]
    ct = (rng.standard_normal((nt, Mg)) + 1j * rng.standard_normal((nt, Mg))) * np.sqrt(var / 2.0)[:, None]
    expected = float(photons * Mg * np.sum(g3.HBAR_W_PS2 * np.asarray(omega)))
    drawn = float((dt / nt) * np.sum(np.abs(ct) ** 2))
    ct_t = torch.as_tensor(ct, dtype=torch.complex128, device=dev)
    pw = (ct_t @ F_L.reshape(Mg, -1)).reshape(nt, F_L.shape[1], F_L.shape[2]) / math.sqrt(dx * dy)
    del ct_t
    return torch.fft.ifft(pw, dim=0), expected, drawn


def build(p, device, modes_file=None, record_disorder=False):
    """Solver, modes and launch field for the parameter set p. Returns (solver, md, psi0, launch_record)."""
    dev = torch.device(device)
    mfile = modes_file or p["modes_file"] or os.path.join(os.path.dirname(HERE), "data", f"modes256_{p['fiber']}.npz")
    md = g3.load_modes256(mfile, device=dev)
    x, y = md["x"], md["y"]
    xg, yg, dx, dy = g3.grid256()
    if not (np.array_equal(x, xg) and np.array_equal(y, yg)):
        raise RuntimeError(f"{mfile}: grid differs from gp3d_solver.grid256()")
    R0_um = float(fibersD.PROFILES[p["fiber"]]["R0"])
    disorder = None
    if p["disorder_type"] is not None:
        disorder = g3.Disorder3D(p["disorder_type"], p["disorder_rms"], p["disorder_lperp_um"], p["disorder_lz_um"],
                                 R0_um, dev, seed=p["seed"], record=record_disorder)
    dispersion = p["dispersion"] if p["time_coupling"] else "uncoupled"
    solver = g3.Solver3D(nt=p["nt"], dt=p["dt_ps"], dz=p["dz"], x=x, y=y, nr=md["nr"], lam00=float(md["lam00"]),
                         dk1=float(md["dk1"]), device=dev, dispersion=dispersion, kerr_scale=p["kerr_scale"],
                         disorder=disorder, disorder_update_steps=p["disorder_update_steps"],
                         absorber_width_um=p["absorber_width_um"], absorber_strength=p["absorber_strength"],
                         compile=p["compile"], sellmeier_range_check=p["sellmeier_range_check"],
                         spectral_absorber_THz=p["spectral_absorber_THz"],
                         spectral_absorber_strength=p["spectral_absorber_strength"])
    F_L = md["F_L_t"]
    c, field_xy, info = spatial_launch(x, y, F_L, p["peak_power"], p["sigma"], p["off_axis"], p["seed"],
                                       solver.dx, solver.dy)
    env = torch.as_tensor(envelope(solver.fv["t"], p["pulse"], p["tau_fwhm_ps"]), dtype=torch.float64, device=dev)
    psi0 = env[:, None, None] * field_xy[None]
    info["energy_pulse"] = float((psi0.abs() ** 2).sum()) * solver.dt * solver.dx * solver.dy
    if p["seed_noise_photons"] > 0:
        pn, expected, drawn = noise_field(F_L, solver.fv["omega"], p["nt"], p["dt_ps"], p["seed_noise_photons"],
                                          p["seed"], solver.dx, solver.dy)
        info["noise_energy_grid"] = float((pn.abs() ** 2).sum()) * solver.dt * solver.dx * solver.dy
        info["noise_energy_expected"] = expected
        info["noise_energy_drawn"] = drawn
        psi0 = psi0 + pn
        del pn
    betas15 = md["betas15"]
    b0 = float(betas15[0])
    f = np.abs(c) ** 2
    info.update(M_g=int(len(c)), H_lin_over_beta0P_guided=float(np.sum(md["betas"][:len(c)] * f) / (b0 * f.sum())),
                P15_over_P=float(f[:15].sum() / f.sum()), f0_over_P=float(f[0] / f.sum()),
                modal_fraction=f / f.sum(), modes_file=os.path.realpath(mfile))
    return solver, md, psi0, {"c": c, "info": info}


def _save_npz(path, arrays):
    tmp = path + ".tmp.npz"
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


def run(args):
    p = load_params(args.params, args.L)
    tag = params_tag(args.params)
    os.makedirs(args.out, exist_ok=True)
    res_path = os.path.join(args.out, f"run_{tag}.npz")
    ckpt_path = os.path.join(args.out, f"ckpt_{tag}.pt")
    dev = torch.device(args.device) if args.device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    t_start = time.time()
    seeds = {"launch_phases": {"generator": "numpy.random.RandomState", "seed": p["seed"]},
             "disorder": {"generator": "torch global generator of the device, torch.manual_seed", "seed": p["seed"]},
             "noise": {"generator": "numpy.random.default_rng", "seed": [p["seed"], 7]}}
    print(f"run3d: {args.params} -> {res_path}\n  params {json.dumps(p, sort_keys=True)}", flush=True)
    solver, md, psi0, launch = build(p, dev)
    info = launch["info"]
    fv = solver.fv
    print(f"  device {dev} ({g3.environment_meta(dev)['gpu']}), nt = {p['nt']}, dt = {p['dt_ps']} ps "
          f"(window {p['nt'] * p['dt_ps']:.3f} ps, frequencies {fv['freq_THz'].min():.2f} to {fv['freq_THz'].max():.2f} "
          f"THz, {fv['lam_um'].min():.4f} to {fv['lam_um'].max():.4f} um), dz = {p['dz']} um, compiled kernels "
          f"{solver.k_pot.compiled}"
          + ("" if p["time_coupling"] else "; time_coupling false (operator 'uncoupled': the time bins do not couple)"),
          flush=True)
    print(f"  launch: M_g = {info['M_g']}, guided capture of the Gaussian {info['guided_capture']:.6f}, "
          f"P15/P = {info['P15_over_P']:.6f}, f0/P = {info['f0_over_P']:.6f}, H_lin/(beta0 P) over the guided modes "
          f"{info['H_lin_over_beta0P_guided']:.6f}, pulse energy {info['energy_pulse']:.8e} W ps"
          + (f", noise {info['noise_energy_grid']:.4e} W ps (expected {info['noise_energy_expected']:.4e})"
             if "noise_energy_grid" in info else ""), flush=True)
    if solver.spectral_on:
        print(f"  spectral absorber: f_a = {p['spectral_absorber_THz']} THz, f_edge = {solver.f_edge_THz:.3f} THz, "
              f"strength {p['spectral_absorber_strength']} /um", flush=True)

    out_every = int(round(p["output_every_um"] / p["dz"]))
    ck_every = int(round(p["checkpoint_every_um"] / p["dz"]))
    n_steps = int(round(p["L"] / p["dz"]))
    xy_steps = [int(round(z / p["dz"])) for z in p["xy_maps_at_um"]]
    rec = g3.Recorder3D(solver, md["F_L_t"], md["betas15"], md["S15"], md["gamma_eff"], xy_map_steps=xy_steps,
                        time_check=(p["pulse"] != "cw"), edge_stop_fraction=p["edge_stop_fraction"])

    meta_static = {"k_ref": float(md["k_ref"]), "k1_ref": float(md["k1_ref"]), "lam00": float(md["lam00"]),
                   "dk1": float(md["dk1"]), "operator": solver.dispersion, "beta2_bulk_ps2_per_km": float(md["beta2_bulk_ps2_per_km"]),
                   "beta3_bulk_ps3_per_km": float(md["beta3_bulk_ps3_per_km"]),
                   "group_delay_ps_per_m": np.asarray(md["group_delay_ps_per_m"]).tolist(),
                   "guided_count": int(md["guided_count"]), "gamma_eff": float(md["gamma_eff"]),
                   "launch": {k: v for k, v in info.items() if k != "modal_fraction"},
                   "absorber": {"width_um": p["absorber_width_um"], "strength_per_um": p["absorber_strength"]},
                   "spectral_absorber": {"f_a_THz": p["spectral_absorber_THz"],
                                         "strength_per_um": p["spectral_absorber_strength"],
                                         "f_edge_THz": solver.f_edge_THz,
                                         "rate": "a_k = strength ((|df_k| - f_a)/(f_edge - f_a))^2 for |df_k| > f_a, "
                                                 "on the field amplitude, factor exp(-dz a_k) once per step",
                                         "energy_key": "energy_absorbed_spectral (W ps)"},
                   "edge_definition": "outer 10 % of each end: |t_j| >= 0.4 nt dt, |Omega_k| >= 0.8 Omega_Nyquist",
                   "cw15_power_units": "|c~_m(omega_k)|^2 with c~ = FFT_t of c_m(t) (torch, unnormalized); the bin "
                                       "energy is (dt/nt) |c~|^2",
                   "spectrum_units": "sum_xy |psi~|^2, psi~ = FFT_t psi (unnormalized); bin energy (dt/nt) dx dy x this",
                   "side_definition": "side_x = mean of the two columns next to y = 0 of sum_t |psi|^2, side_y alike",
                   "save_convention": "z = 0 and every output_every_um, plus the last step"}

    status = {"status": "running"}
    extra_files = [os.path.abspath(__file__)]

    def write_result(final_z, run_status):
        arrays = rec.arrays()
        arrays.update(t=fv["t"], Omega=fv["Omega"], freq_THz=fv["freq_THz"], lambda_um=fv["lam_um"],
                      launch_c=launch["c"], launch_modal_fraction=info["modal_fraction"],
                      seeds_json=json.dumps(seeds), params=json.dumps(p, sort_keys=True),
                      status=run_status, z_end=float(final_z))
        meta = json.loads(g3.provenance_json(dev, extra_files=extra_files, run_seconds=time.time() - t_start,
                                             params=p, seeds=seeds))
        meta.update(meta_static)
        meta["steps_per_s"] = status.get("steps_per_s")
        arrays["meta"] = json.dumps(meta, sort_keys=True, default=str)
        _save_npz(res_path, arrays)

    def on_checkpoint(state):
        state = dict(state)
        state["params"] = json.dumps(p, sort_keys=True)
        tmp = ckpt_path + ".tmp"
        torch.save(state, tmp)
        os.replace(tmp, ckpt_path)
        write_result(state["step"] * p["dz"], "partial")
        print(f"  checkpoint at step {state['step']} (z = {state['step'] * p['dz'] / 1e6:.4f} m) -> {ckpt_path}",
              flush=True)

    if args.resume:
        st = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        p_old = json.loads(st["params"])
        diff = {k: (p_old.get(k, DEFAULTS.get(k)), p[k]) for k in p
                if k != "L" and p_old.get(k, DEFAULTS.get(k)) != p[k]}     # a key absent from an older checkpoint
        #                                                                     counts as its default
        if diff:
            raise RuntimeError(f"--resume: parameters differ from the checkpoint's: {diff}")
        phi, start = solver.load_state(st)
        rec.load(dict(np.load(res_path, allow_pickle=True)))
        # drop saved rows beyond the checkpoint (a result written after the checkpoint by a later save)
        nkeep = int(np.searchsorted(np.asarray(rec.data["z"]), start * p["dz"] + 1e-9))
        for k in rec.KEYS:
            rec.data[k] = rec.data[k][:nkeep]
        keep = [i for i, z in enumerate(rec.xy_maps_z) if z <= start * p["dz"] + 1e-9]
        rec.xy_maps = [rec.xy_maps[i] for i in keep]
        rec.xy_maps_z = [rec.xy_maps_z[i] for i in keep]
        print(f"  resumed from step {start} (z = {start * p['dz'] / 1e6:.4f} m), {nkeep} saved rows kept, "
              f"continuing to {n_steps} steps", flush=True)
        del psi0
    else:
        solver.rebuild(0)                    # the potential (and dn) of the first block, so that H(0) includes dn
        rec.record_phys(0.0, 0, psi0, 0.0)
        phi = solver.carried(psi0)
        del psi0
        start = 0
    t0 = time.time()
    phi, last, run_status = solver.run(phi, n_steps, start_step=start, output_every=out_every, on_save=rec,
                                       checkpoint_every=ck_every, on_checkpoint=on_checkpoint)
    wall = time.time() - t0
    status["steps_per_s"] = (last - start) / wall if last > start else None
    write_result(last * p["dz"], run_status)
    print(f"run3d: {run_status} at step {last} (z = {last * p['dz'] / 1e6:.4f} m); {status['steps_per_s']} steps/s, "
          f"wall {wall:.1f} s, peak device memory {g3.peak_memory_gb(dev):.2f} GB; wrote {res_path}", flush=True)
    return 3 if run_status == "edge_stop" else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--params", required=True)
    ap.add_argument("--out", default="rounds")
    ap.add_argument("--device", default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--L", type=float, default=None, help="override L (um), e.g. to extend a resumed run")
    args = ap.parse_args()
    sys.exit(run(args))


if __name__ == "__main__":
    main()
