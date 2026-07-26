"""Empirical diagnostic for the state-estimation measurement conventions.

The generated ground-truth power flow can be physically valid while the state
estimation layer is misconfigured, most commonly through the sign convention
of the bus active/reactive measurements or the unit of the voltage-angle (PMU)
measurements. The reference documentation for these conventions is not
consistent across ``pandapower`` versions, so this script resolves them
empirically on the installed version rather than by assumption.

The script builds the microgrid network, runs a single power flow, and then
solves the WLS state estimation under each candidate configuration:

* bus active/reactive measurements as injection-positive vs. consumption-
  positive,
* voltage-angle measurements in degrees vs. radians,
* with and without the PMU angle measurements.

For every combination it reports the voltage, angle and injection errors, the
monotonicity of the estimated voltage profile along the radial feeder, and the
chi-squared bad-data decision. The configuration that reproduces the true state
(near-zero errors, monotonic profile, no false detection) is the correct one.

Usage
-----
    python3 diagnose_se_convention.py

Authors
-------
Ehsan Etesami and Mahsa Mirzaei, University of Genoa. Licensed under MIT.
"""

import numpy as np
import pandas as pd
import pandapower as pp
from pandapower.estimation import estimate, chi2_analysis
import warnings
warnings.simplefilter(action='ignore')

# --- must mirror v17.1 config ------------------------------------------------
CABLE = "NAYY 4x50 SE"
LEN = {"L0-1": 0.12, "L1-2": 0.08, "L2-3": 0.10}
PF = 0.90
V_STD, VA_STD_DEG, PQ_STD = 0.0005, 0.01, 0.0005

# A representative loaded operating point (evening peak, no PV, BESS idle)
LOAD_CRIT_KW, LOAD_NONCRIT_KW = 18.0, 12.0
PV_KW, BESS_KW = 0.0, 0.0


def build_net():
    """Build the microgrid network at the diagnostic operating point.

    Returns
    -------
    pandapowerNet
        A four-bus radial network (grid, PV, BESS, load) with the same cable
        types and topology as the main generator, loaded to a representative
        operating point for the sign-convention test.
    """
    net = pp.create_empty_network()
    b = [pp.create_bus(net, vn_kv=0.4, name=f"Bus{i}") for i in range(4)]
    q_over_p = np.tan(np.arccos(PF))
    pp.create_ext_grid(net, bus=b[0], vm_pu=1.0)
    pp.create_sgen(net, bus=b[1], p_mw=PV_KW / 1000.0, q_mvar=0.0)
    pp.create_storage(net, bus=b[2], p_mw=BESS_KW / 1000.0, max_e_mwh=0.1)
    pp.create_load(net, bus=b[3], p_mw=LOAD_CRIT_KW / 1000.0,
                   q_mvar=LOAD_CRIT_KW / 1000.0 * q_over_p)
    pp.create_load(net, bus=b[3], p_mw=LOAD_NONCRIT_KW / 1000.0,
                   q_mvar=LOAD_NONCRIT_KW / 1000.0 * q_over_p)
    pp.create_line(net, b[0], b[1], length_km=LEN["L0-1"], std_type=CABLE)
    pp.create_line(net, b[1], b[2], length_km=LEN["L1-2"], std_type=CABLE)
    pp.create_line(net, b[2], b[3], length_km=LEN["L2-3"], std_type=CABLE)
    return net


def add_measurements(net, bus_sign, va_in_radians):
    """Attach the measurement set under a chosen convention.

    Parameters
    ----------
    net : pandapowerNet
        Network whose power-flow results supply the true measurement values.
    bus_sign : int
        ``+1`` supplies bus active/reactive measurements consumption-positive
        (the raw ``res_bus`` sign); ``-1`` supplies them injection-positive.
    va_in_radians : bool
        If ``True``, voltage-angle measurements are given in radians, otherwise
        in degrees.
    """
    for b in net.bus.index:
        pp.create_measurement(net, "v", "bus", net.res_bus.at[b, 'vm_pu'], V_STD, element=b)
        pp.create_measurement(net, "p", "bus", bus_sign * net.res_bus.at[b, 'p_mw'], PQ_STD, element=b)
        pp.create_measurement(net, "q", "bus", bus_sign * net.res_bus.at[b, 'q_mvar'], PQ_STD, element=b)
    for l in net.line.index:
        pp.create_measurement(net, "p", "line", net.res_line.at[l, 'p_from_mw'], PQ_STD, element=l, side='from')
        pp.create_measurement(net, "q", "line", net.res_line.at[l, 'q_from_mvar'], PQ_STD, element=l, side='from')
    for b in net.bus.index:
        if b != 0:
            va = net.res_bus.at[b, 'va_degree']
            val = np.deg2rad(va) if va_in_radians else va
            std = np.deg2rad(VA_STD_DEG) if va_in_radians else VA_STD_DEG
            pp.create_measurement(net, "va", "bus", val, std, element=b)


def trial(label, bus_sign, va_in_radians, use_va=True):
    """Run one estimation trial and print its accuracy summary.

    Parameters
    ----------
    label : str
        Human-readable name for the configuration being tested.
    bus_sign : int
        Bus measurement sign convention; see :func:`add_measurements`.
    va_in_radians : bool
        Voltage-angle measurement unit; see :func:`add_measurements`.
    use_va : bool, optional
        Whether to include the PMU voltage-angle measurements. Defaults to
        ``True``.
    """
    net = build_net()
    pp.runpp(net)
    v_true = net.res_bus['vm_pu'].values.copy()
    va_true = net.res_bus['va_degree'].values.copy()
    inj_true = -net.res_bus['p_mw'].values.copy()   # injection convention (gen +)

    if use_va:
        add_measurements(net, bus_sign, va_in_radians)
    else:
        # no angle measurements at all
        for b in net.bus.index:
            pp.create_measurement(net, "v", "bus", net.res_bus.at[b, 'vm_pu'], V_STD, element=b)
            pp.create_measurement(net, "p", "bus", bus_sign * net.res_bus.at[b, 'p_mw'], PQ_STD, element=b)
            pp.create_measurement(net, "q", "bus", bus_sign * net.res_bus.at[b, 'q_mvar'], PQ_STD, element=b)
        for l in net.line.index:
            pp.create_measurement(net, "p", "line", net.res_line.at[l, 'p_from_mw'], PQ_STD, element=l, side='from')
            pp.create_measurement(net, "q", "line", net.res_line.at[l, 'q_from_mvar'], PQ_STD, element=l, side='from')

    try:
        ok = estimate(net)
    except Exception as e:
        print(f"  {label:52s} -> EXCEPTION: {e}")
        return
    if not ok:
        print(f"  {label:52s} -> estimate() returned False (no convergence)")
        return

    v_est = net.res_bus_est['vm_pu'].values
    va_est = net.res_bus_est['va_degree'].values
    inj_est = -net.res_bus_est['p_mw'].values

    dv = np.abs(v_est - v_true).mean()
    dva = np.abs(va_est - va_true).mean()
    dinj = np.abs(inj_est - inj_true).mean() * 1000.0
    mono = all(v_est[i] >= v_est[i + 1] for i in range(3))
    try:
        bad = chi2_analysis(net)
    except Exception:
        bad = "err"

    print(f"  {label:52s} -> |dV|={dv:.6f}pu  |dTheta|={dva:.4f}deg  "
          f"|dInj|={dinj:7.2f}kW  monotonic={str(mono):5s}  chi2_bad={bad}")


if __name__ == "__main__":
    print("=" * 100)
    print(" PHASE-1 STATE ESTIMATION DIAGNOSTIC")
    print(" pandapower version:", pp.__version__)
    print("=" * 100)

    net = build_net()
    pp.runpp(net)
    print("\n GROUND TRUTH (power flow) at the test operating point:")
    print("   V_true   (pu) :", np.round(net.res_bus['vm_pu'].values, 5))
    print("   Theta_true(deg):", np.round(net.res_bus['va_degree'].values, 4))
    print("   res_bus.p_mw   :", np.round(net.res_bus['p_mw'].values, 5),
          "  <- pandapower raw (positive = consumption)")
    print("   injection (kW) :", np.round(-net.res_bus['p_mw'].values * 1000, 2),
          "  <- generation-positive")

    print("\n TARGET: |dV| ~< 0.0005 pu, |dTheta| ~< 0.01 deg, |dInj| ~< 0.5 kW,")
    print("         monotonic = True, chi2_bad = False\n")

    print(" A/B TEST - bus P/Q sign convention and va units:")
    trial("A) bus P/Q = -res_bus.p_mw (v17.1)  | va in DEG", -1, False)
    trial("B) bus P/Q = +res_bus.p_mw          | va in DEG", +1, False)
    trial("C) bus P/Q = -res_bus.p_mw (v17.1)  | va in RAD", -1, True)
    trial("D) bus P/Q = +res_bus.p_mw          | va in RAD", +1, True)
    trial("E) bus P/Q = -res_bus.p_mw (v17.1)  | NO va meas", -1, False, use_va=False)
    trial("F) bus P/Q = +res_bus.p_mw          | NO va meas", +1, False, use_va=False)

    print("\n" + "=" * 100)
    print(" The winning row is the correct convention. Send the whole output back.")
    print("=" * 100)