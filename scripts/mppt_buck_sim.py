"""
300-500 W Synchronous Buck Converter & MPPT Simulation (P&O vs. IncCond)
For Rural Health Facility Solar-Battery Energy Management Controller

Models:
  - Single-diode PV array (default: 400 Wp @ STC, Vmp=36 V, Imp=11.11 A)
  - 24 V (8S) LiFePO4 battery load (Voc=26.4 V, R_int=0.05 Ohm)
  - Synchronous buck converter (L, Cin, Cout, ESR, DCR, MOSFET Rds_on)
  - Step and ramp irradiance test profiles (matching Section IV metrics)
  - Fixed-step P&O and Incremental Conductance (IncCond) MPPT comparison
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

OUT_DIR = Path(__file__).parent

# ----------------------------------------------------------------------
# 1. SYSTEM PARAMETERS (edit to match your exact PV panel & battery)
# ----------------------------------------------------------------------
# PV Array (400 Wp STC: G=1000 W/m^2, T=25 C)
P_MPP_STC = 400.0
V_MP_STC = 36.0
I_MP_STC = P_MPP_STC / V_MP_STC   # 11.11 A
V_OC_STC = 44.0
I_SC_STC = 11.9
N_S = 60                          # cells in series
N_IDEAL = 1.3                     # diode ideality factor
K_B = 1.380649e-23
Q_E = 1.602176634e-19
T_STC = 298.15
V_T = N_S * N_IDEAL * K_B * T_STC / Q_E

# Solve single-diode I0 and Iph (Rs=0 ideal-Rp approximation for clean speed)
# I = Iph - I0 * (exp(V / V_T) - 1)
# At Voc: Iph = I0 * (exp(Voc / V_T) - 1)
I_0 = I_SC_STC / (np.exp(V_OC_STC / V_T) - 1.0)
I_PH_STC = I_SC_STC


def pv_current(v, g_irrad):
    """Return PV current (A) for terminal voltage v (V) and irradiance g (W/m^2)."""
    i_ph = I_PH_STC * (g_irrad / 1000.0)
    # Clamp exponent to avoid overflow in extreme transient steps
    exp_arg = np.clip(v / V_T, -20.0, 50.0)
    i = i_ph - I_0 * (np.exp(exp_arg) - 1.0)
    return float(max(i, 0.0))


def find_true_mpp(g_irrad):
    """Return (V_mpp, I_mpp, P_mpp) for irradiance g (W/m^2)."""
    vs = np.linspace(0.0, V_OC_STC * 1.05, 2000)
    ps = np.array([v * pv_current(v, g_irrad) for v in vs])
    idx = int(np.argmax(ps))
    v_mpp = vs[idx]
    return v_mpp, pv_current(v_mpp, g_irrad), ps[idx]


# 24 V (8S) LiFePO4 battery bank (simple Thevenin voltage source for MPPT stage)
V_BATT_OC = 26.4                  # ~3.3 V/cell nominal plateau
R_BATT = 0.05                     # pack internal resistance (Ohm)

# Synchronous Buck Power Stage
F_SW = 50_000.0                   # 50 kHz switching frequency
L_BUCK = 68e-6                    # 68 uH inductor
C_IN = 470e-6                     # 470 uF PV input capacitor
R_DCR = 0.025                     # inductor DC resistance (Ohm)
R_DSON = 0.015                    # MOSFET Rds(on) (Ohm), each switch

# Simulation & MPPT Timing
DT = 1e-4                         # 0.1 ms physics integration step
T_END = 2.0                       # 2.0 s total simulation
MPPT_PERIOD = 0.01                # 10 ms MPPT update (100 Hz)
MPPT_STEPS = int(round(MPPT_PERIOD / DT))
D_STEP = 0.008                    # duty-cycle perturbation step
D_MIN, D_MAX = 0.15, 0.95


# ----------------------------------------------------------------------
# 2. IRRADIANCE PROFILE (Step + Ramp)
# ----------------------------------------------------------------------
def irradiance_profile(t):
    """Step drop (1000->600), step recovery (600->1000), then ramp (1000->500)."""
    if t < 0.5:
        return 1000.0
    elif t < 0.9:
        return 600.0
    elif t < 1.3:
        return 1000.0
    else:
        # Linear ramp down from 1000 to 500 W/m^2 over 0.7 s
        return 1000.0 - (500.0 / 0.7) * (t - 1.3)


# ----------------------------------------------------------------------
# 3. MPPT ALGORITHMS
# ----------------------------------------------------------------------
class PandO:
    def __init__(self, d_init=0.72, step=D_STEP):
        self.d = d_init
        self.step = step
        self.v_prev = 0.0
        self.p_prev = 0.0

    def update(self, v, i):
        p = v * i
        dv = v - self.v_prev
        dp = p - self.p_prev
        if dp > 0:
            # Move toward higher power
            self.d += -self.step if dv > 0 else self.step
        elif dp < 0:
            # Reverse direction
            self.d += self.step if dv > 0 else -self.step
        self.d = float(np.clip(self.d, D_MIN, D_MAX))
        self.v_prev, self.p_prev = v, p
        return self.d


class IncCond:
    def __init__(self, d_init=0.72, step=D_STEP, eps=0.05):
        self.d = d_init
        self.step = step
        self.eps = eps
        self.v_prev = 0.0
        self.i_prev = 0.0

    def update(self, v, i):
        dv = v - self.v_prev
        di = i - self.i_prev
        if abs(dv) < 1e-3:
            if abs(di) > 1e-3:
                # Constant voltage, irradiance changed: adjust duty toward MPP
                self.d += -self.step if di > 0 else self.step
        else:
            err = (di / dv) + (i / max(v, 0.1))
            if err > self.eps:
                self.d -= self.step
            elif err < -self.eps:
                self.d += self.step
        self.d = float(np.clip(self.d, D_MIN, D_MAX))
        self.v_prev, self.i_prev = v, i
        return self.d


# ----------------------------------------------------------------------
# 4. AVERAGED SYNCHRONOUS BUCK SIMULATION
# ----------------------------------------------------------------------
def run_simulation(controller_cls):
    n = int(round(T_END / DT))
    ts = np.arange(n) * DT
    gs = np.array([irradiance_profile(t) for t in ts])

    # Precompute true MPP power at each time step for efficiency metric
    p_true = np.zeros(n)
    g_cache = {}
    for k, g in enumerate(gs):
        key = round(g, 1)
        if key not in g_cache:
            g_cache[key] = find_true_mpp(key)[2]
        p_true[k] = g_cache[key]

    # Initial states near nominal operating point
    v_pv = 36.0
    i_l = 12.0
    d = 0.75
    ctrl = controller_cls(d_init=d)

    v_hist = np.zeros(n)
    i_hist = np.zeros(n)
    p_pv_hist = np.zeros(n)
    p_batt_hist = np.zeros(n)
    d_hist = np.zeros(n)
    il_hist = np.zeros(n)

    r_eq = R_DCR + R_DSON + R_BATT

    for k in range(n):
        g = gs[k]
        i_pv = pv_current(v_pv, g)

        # MPPT update at 100 Hz
        if k > 0 and k % MPPT_STEPS == 0:
            d = ctrl.update(v_pv, i_pv)

        # Averaged synchronous buck ODEs (Euler-Cromer for stability)
        dv_pv = (i_pv - d * i_l) / C_IN
        di_l = (d * v_pv - V_BATT_OC - i_l * r_eq) / L_BUCK

        v_pv = float(np.clip(v_pv + dv_pv * DT, 0.0, V_OC_STC * 1.05))
        i_l = float(max(i_l + di_l * DT, 0.0))

        # Power accounting
        p_pv = v_pv * i_pv
        v_batt = V_BATT_OC + i_l * R_BATT
        p_batt = v_batt * i_l

        v_hist[k] = v_pv
        i_hist[k] = i_pv
        p_pv_hist[k] = p_pv
        p_batt_hist[k] = p_batt
        d_hist[k] = d
        il_hist[k] = i_l

    # Metrics (skip initial 0.05 s startup settle for steady comparison)
    s = int(0.05 / DT)
    mppt_eff = 100.0 * np.trapezoid(p_pv_hist[s:], ts[s:]) / np.trapezoid(p_true[s:], ts[s:])
    conv_eff = 100.0 * np.trapezoid(p_batt_hist[s:], ts[s:]) / np.trapezoid(p_pv_hist[s:], ts[s:])

    # Analytical peak-to-peak inductor current ripple at nominal MPP (G=1000 W/m^2)
    v_mpp_stc, _, _ = find_true_mpp(1000.0)
    d_nom = V_BATT_OC / v_mpp_stc
    delta_il = (v_mpp_stc - V_BATT_OC) * d_nom / (L_BUCK * F_SW)

    return {
        "t": ts, "g": gs, "p_true": p_true,
        "v_pv": v_hist, "i_pv": i_hist, "p_pv": p_pv_hist,
        "p_batt": p_batt_hist, "d": d_hist, "i_l": il_hist,
        "mppt_eff": mppt_eff, "conv_eff": conv_eff, "delta_il": delta_il,
    }


def main():
    res_po = run_simulation(PandO)
    res_inc = run_simulation(IncCond)

    # Print summary metrics
    v_mpp_stc, i_mpp_stc, p_mpp_stc = find_true_mpp(1000.0)
    d_nom = V_BATT_OC / v_mpp_stc
    print("=== PV Array @ STC (1000 W/m^2) ===")
    print(f"V_mpp = {v_mpp_stc:.2f} V | I_mpp = {i_mpp_stc:.2f} A | P_mpp = {p_mpp_stc:.2f} W")
    print(f"Nominal Buck Duty Cycle = {d_nom:.3f}")
    print(f"Inductor Ripple (L=68 uH, f_sw=50 kHz) = {res_po['delta_il']:.2f} A p-p")
    print("\n=== MPPT Comparison (t = 0.05 s to 2.0 s, Step + Ramp) ===")
    print(f"P&O     -> MPPT Efficiency: {res_po['mppt_eff']:.2f}% | Converter Efficiency: {res_po['conv_eff']:.2f}%")
    print(f"IncCond -> MPPT Efficiency: {res_inc['mppt_eff']:.2f}% | Converter Efficiency: {res_inc['conv_eff']:.2f}%")

    # Plot results (paper-ready layout)
    fig, axes = plt.subplots(3, 1, figsize=(8.5, 7.2), sharex=True)
    t = res_po["t"]

    axes[0].plot(t, res_po["g"], color="#0F766E", linewidth=2)
    axes[0].set_ylabel("Irradiance\n(W/m²)")
    axes[0].set_title("Synchronous Buck MPPT: P&O vs. IncCond (430 Wp PV → 24 V LiFePO₄)")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(t, res_po["p_true"], "k--", linewidth=1.3, label="True MPP")
    axes[1].plot(t, res_po["p_pv"], color="#EA580C", linewidth=1.4, alpha=0.9, label=f"P&O ({res_po['mppt_eff']:.2f}%)")
    axes[1].plot(t, res_inc["p_pv"], color="#0284C7", linewidth=1.4, alpha=0.9, label=f"IncCond ({res_inc['mppt_eff']:.2f}%)")
    axes[1].set_ylabel("PV Power\n(W)")
    axes[1].legend(loc="lower left", ncol=3, frameon=True)
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(t, res_po["d"], color="#EA580C", linewidth=1.2, label="P&O Duty Cycle")
    axes[2].plot(t, res_inc["d"], color="#0284C7", linewidth=1.2, label="IncCond Duty Cycle")
    axes[2].set_ylabel("Buck Duty\nCycle (D)")
    axes[2].set_xlabel("Time (s)")
    axes[2].legend(loc="upper right", ncol=2, frameon=True)
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    fig_path = OUT_DIR / "mppt_buck_comparison.png"
    plt.savefig(fig_path, dpi=220)
    print(f"\nSaved plot to: {fig_path}")


if __name__ == "__main__":
    main()
