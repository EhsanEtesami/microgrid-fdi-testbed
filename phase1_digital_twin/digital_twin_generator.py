"""Topological digital twin and ground-truth generator for a smart-microgrid
cyber-physical testbed.

This module builds a 0.4 kV radial low-voltage microgrid in ``pandapower`` and
produces a high-resolution, physically consistent ground-truth dataset used to
study False Data Injection (FDI) attacks against power-system state estimation.
For every time step it (i) solves a Newton-Raphson power flow, (ii) runs a
PMU-based Weighted Least Squares (WLS) state estimation, and (iii) evaluates a
chi-squared Bad Data Detector (BDD). The per-step true state, estimated state,
measurement residuals, and detector statistic are written to a single CSV,
together with the baseline measurement Jacobian ``H``.

Network
-------
Four buses in a radial chain connected by ``NAYY 4x50 SE`` cables::

    Grid(0) --L0-1-- PV(1) --L1-2-- BESS(2) --L2-3-- Load(3)

Bus 0 is the slack (grid) reference, bus 1 hosts a temperature-derated PV
inverter, bus 2 a battery energy storage system (BESS) with Volt-VAR control,
and bus 3 the aggregated critical/non-critical demand.

State estimation
----------------
The measurement set models a synchrophasor (PMU) deployment: voltage magnitude
and angle at the buses, plus active/reactive injection and line-flow
measurements. The WLS estimate minimises

    J(x) = sum_i ( z_i - h_i(x) )^2 / sigma_i^2 ,

whose value at the solution is the chi-squared detection statistic. Under the
no-bad-data hypothesis ``J`` follows a chi-squared distribution with
``m - n`` degrees of freedom (``m`` measurements, ``n = 2*n_bus - 1`` states);
a measurement is flagged when ``J`` exceeds the ``1 - alpha`` critical value.

Outputs
-------
``Master_Microgrid_Spatial_Graph.csv``
    One row per time step: environment, true state, estimated state, residuals,
    and detector columns (``Chi2_Statistic_J``, ``Chi2_Threshold``,
    ``Chi2_Bad_Data_Flag``).
``jacobian_matrix.npy``
    Baseline measurement Jacobian ``H`` at the nominal operating point.

Notes
-----
The simulation is quasi-steady-state (a sequence of balanced, fundamental-
frequency power flows); it does not model electromagnetic transients, machine
inertia, harmonics, or phase unbalance. Results are deterministic for a fixed
random seed.

References
----------
.. [1] A. Abur and A. Gomez-Exposito, *Power System State Estimation: Theory
       and Implementation*, Marcel Dekker, 2004.
.. [2] L. Thurner et al., "pandapower - an open-source Python tool for
       convenient modeling, analysis and optimization of electric power
       systems," *IEEE Trans. Power Syst.*, vol. 33, no. 6, 2018.

Authors
-------
Ehsan Etesami and Mahsa Mirzaei, University of Genoa.

License
-------
MIT. See the LICENSE file at the repository root.
"""

import pandas as pd
import numpy as np
import pandapower as pp
from scipy.stats import chi2 as chi2_dist
import logging
import warnings
import time
from tqdm import tqdm
import gc

warnings.simplefilter(action='ignore')
logging.basicConfig(level=logging.INFO, format='[%(asctime)s] %(levelname)s: %(message)s')
logging.getLogger('pandapower').setLevel(logging.ERROR)

# ===========================================================================
# EXECUTION MODE
# ---------------------------------------------------------------------------
# TEST_MODE = True  -> fast 2-day / 5-min preview: validates the physics
#                      (voltage spread + daily BESS cycle) in seconds.
#                      DO NOT feed this file to the Phase-2 publisher: the C
#                      publisher assumes 1-second rows for interpolation.
# TEST_MODE = False -> full 14-day / 1-second ground truth for the pipeline.
# ===========================================================================
TEST_MODE = True

# ===========================================================================
# PHYSICAL DESIGN PARAMETERS
# ---------------------------------------------------------------------------
# The complete operating point is defined here so that it is explicit and
# reproducible in a single place.
# ===========================================================================

# --- Feeder topology ------------------------------------------------------
# 0.4 kV radial LV feeder. Segment lengths are chosen so the series impedance
# produces a realistic few-percent voltage gradient along the chain (rather
# than a near-zero drop that would make every bus sit at ~1.0 pu).
CABLE_STD_TYPE  = "NAYY 4x50 SE"           # R=0.642, X=0.083 ohm/km, Imax=142 A
LINE_LENGTHS_KM = {"L0-1": 0.12, "L1-2": 0.08, "L2-3": 0.10}  # total 300 m

# --- PV generation --------------------------------------------------------
# The array is sized so that midday generation can exceed demand
# (net demand < 0), which drives a genuine daily battery charge/discharge
# cycle rather than a single discharge to the SoC floor.
PV_AREA_M2      = 250.0                     # -> ~36 kW peak @ 800 W/m^2, 25 C
PV_EFFICIENCY   = 0.18                      # STC module efficiency (at 25 C)

# Temperature coupling. Crystalline-silicon PV derates by ~0.4%/C above the
# 25 C standard test condition. The cell temperature is obtained from ambient
# temperature and irradiance via the Nominal Operating Cell Temperature (NOCT)
# model, so the reported PV power depends causally on ``Temperature_C``.
PV_TEMP_COEFF_PER_C = -0.004                # dP/P per degC above 25 C
PV_NOCT_C           = 45.0                  # Nominal Operating Cell Temperature

# --- Demand ---------------------------------------------------------------
# Base demand ~20 kW with an evening peak ~30 kW, drawing ~48 A and staying
# well within the 142 A thermal rating of the cable.
CRITICAL_BASE_KW    = 12.0
NONCRITICAL_BASE_KW = 8.0
POWER_FACTOR        = 0.90

# --- BESS (AC-side, inverter-coupled) -------------------------------------
# Sized to complete a daily charge/discharge cycle on this feeder.
BESS_CAPACITY_KWH = 100.0                   # was 50
BESS_MAX_P_KW     = 30.0                    # was 15
BESS_S_MAX_KVA    = 40.0                    # inverter apparent-power rating (was 20)
BESS_EFFICIENCY   = 0.92
BESS_SOC_INIT     = 60.0
BESS_SOC_MIN      = 15.0
BESS_SOC_MAX      = 95.0

# --- Bad-Data Detection (chi-squared) -------------------------------------
# The dataset stores the CONTINUOUS detector statistic, not just a binary
# flag, so that studies of stealthy attacks can quantify the margin between
# the statistic and its detection threshold:
#     Chi2_Statistic_J   - weighted sum of squared residuals J(x)
#     Chi2_Threshold     - chi-squared critical value (stored for convenience)
#     Chi2_Bad_Data_Flag - 1 if J > threshold (1 = bad data, 0 = clean)
#
#   J(x) = sum_i (z_i - h_i(x))^2 / sigma_i^2   ~   chi^2(m - n)
#
# with m measurements and n = 2*n_bus - 1 states. This is the standard
# chi-squared detector (Abur & Gomez-Exposito, 2004, Ch. 5) and is evaluated
# directly from the WLS residuals.
CHI2_PROB_FALSE = 0.05                      # designed false-alarm probability

# pandapower's chi2_analysis() re-solves the full state estimation internally,
# which is costly. When enabled it is run alongside the analytic statistic and
# the agreement between the two detectors is reported; it is intended for
# validation runs and disabled for the full-length generation.
VERIFY_AGAINST_PANDAPOWER_CHI2 = True if TEST_MODE else False

# --- Measurement sign convention ------------------------------------------
# Bus active/reactive measurements are supplied to the estimator using the
# CONSUMPTION-POSITIVE convention, i.e. the raw sign of ``res_bus.p_mw`` /
# ``res_bus.q_mvar``. This convention was confirmed empirically on the target
# pandapower version with ``diagnose_se_convention.py``: the alternative
# (injection-positive) sign makes the estimator interpret the load bus as a
# source, yielding a non-monotonic voltage profile along the radial feeder and
# residuals far above the measurement noise. Line measurements use the raw
# ``res_line`` from-side sign, and voltage-angle measurements are in degrees.
#
# The exported ``P_est_*`` / ``Q_est_*`` columns are converted back to the
# injection-positive (generation-positive) convention, which is the natural
# feature convention for the downstream learning stages.
BUS_PQ_MEAS_IS_CONSUMPTION_POSITIVE = True


# PMU / synchrophasor measurement model. Because the publisher streams
# synchronised IEC 61850-9-2LE Sampled Values, the instrument model is a PMU
# that measures both voltage magnitude and voltage angle. Direct angle
# measurements make the voltage angles observable; on this resistive LV feeder
# (R/X ~ 7.7) the active-power estimates would otherwise be dominated by
# angle-estimation error. The same standard deviations are used both as the
# WLS weights and as the injected measurement noise, keeping the chi-squared
# statistic correctly normalised.
V_MEAS_STD_PU   = 0.0005                    # PMU voltage magnitude (0.05%)
VA_MEAS_STD_DEG = 0.01                      # PMU voltage angle (0.01 deg)
PQ_MEAS_STD_MW  = 0.0005                    # P/Q injection & flow noise (0.5 kW)


class CyberPhysicalTestbed:
    def __init__(self):
        """Initialise the testbed: time base, empty network, and measurements.

        The simulation horizon and time resolution are selected from the
        module-level ``TEST_MODE`` flag (a short preview versus the full
        14-day, 1-second run). The ``pandapower`` network and the PMU
        measurement set are constructed immediately so the object is ready to
        generate profiles and run the simulation.
        """
        # Mode-dependent horizon/resolution. The SoC integrator below is
        # resolution-aware (uses self.resolution_sec), so both modes are
        # energetically correct.
        if TEST_MODE:
            self.days, self.resolution_sec = 2, 300      # 2 days @ 5-min -> 576 rows
        else:
            self.days, self.resolution_sec = 14, 1       # 14 days @ 1-s

        self.intervals = int(self.days * 24 * 60 * 60 / self.resolution_sec)

        self.time_index = pd.date_range(start="2026-07-01 00:00:00",
                                        periods=self.intervals,
                                        freq=f'{self.resolution_sec}s')  # lowercase 's'
        self.df = pd.DataFrame(index=self.time_index)
        
        self.net = pp.create_empty_network()
        self.setup_grid()
        self._setup_measurements()

    def setup_grid(self):
        """Build the 0.4 kV radial network in ``pandapower``.

        Creates the four buses, the external grid (slack), the PV static
        generator, the BESS storage element, the two demand loads, and the
        three cable segments that form the radial chain
        ``Grid -- PV -- BESS -- Load``.
        """
        # Radial chain: Grid(0) -- L0-1 -- PV(1) -- L1-2 -- BESS(2) -- L2-3 -- Load(3)
        bus0 = pp.create_bus(self.net, vn_kv=0.4, name="Grid Reference Bus")
        bus1 = pp.create_bus(self.net, vn_kv=0.4, name="Solar PV Bus")
        bus2 = pp.create_bus(self.net, vn_kv=0.4, name="BESS Bus")
        bus3 = pp.create_bus(self.net, vn_kv=0.4, name="Critical Load Bus")

        q_over_p = np.tan(np.arccos(POWER_FACTOR))  # reactive share for the base loads

        pp.create_ext_grid(self.net, bus=bus0, vm_pu=1.0, name="Main Grid")
        pp.create_sgen(self.net, bus=bus1, p_mw=0.0, q_mvar=0.0, name="Solar Inverter")
        pp.create_storage(self.net, bus=bus2, p_mw=0.0,
                          max_e_mwh=BESS_CAPACITY_KWH / 1000.0,
                          soc_percent=BESS_SOC_INIT, name="BESS")

        pp.create_load(self.net, bus=bus3,
                       p_mw=CRITICAL_BASE_KW / 1000.0,
                       q_mvar=(CRITICAL_BASE_KW / 1000.0) * q_over_p,
                       name="Critical Load")
        pp.create_load(self.net, bus=bus3,
                       p_mw=NONCRITICAL_BASE_KW / 1000.0,
                       q_mvar=(NONCRITICAL_BASE_KW / 1000.0) * q_over_p,
                       name="Non-Critical Load")

        pp.create_line(self.net, bus0, bus1, length_km=LINE_LENGTHS_KM["L0-1"],
                       std_type=CABLE_STD_TYPE, name="L0-1")
        pp.create_line(self.net, bus1, bus2, length_km=LINE_LENGTHS_KM["L1-2"],
                       std_type=CABLE_STD_TYPE, name="L1-2")
        pp.create_line(self.net, bus2, bus3, length_km=LINE_LENGTHS_KM["L2-3"],
                       std_type=CABLE_STD_TYPE, name="L2-3")

    def _setup_measurements(self):
        """Create the PMU measurement set and the detector configuration.

        Places voltage-magnitude, active/reactive injection, and line-flow
        measurements, plus direct voltage-angle (PMU) measurements at every
        non-slack bus. The per-type standard deviations are stored as a
        canonical vector (reused for both the WLS weights and the injected
        noise), and the chi-squared detection threshold is precomputed from
        the measurement/state counts.
        """
        # These std devs are the WLS weights; the injected noise later uses
        # the same values so the chi^2 test stays statistically consistent.
        v_std, p_std, q_std = V_MEAS_STD_PU, PQ_MEAS_STD_MW, PQ_MEAS_STD_MW
        
        for b in self.net.bus.index:
            pp.create_measurement(self.net, "v", "bus", 1.0, v_std, element=b)
            pp.create_measurement(self.net, "p", "bus", 0.0, p_std, element=b)
            pp.create_measurement(self.net, "q", "bus", 0.0, q_std, element=b)

        for l in self.net.line.index:
            pp.create_measurement(self.net, "p", "line", 0.0, p_std, element=l, side='from')
            pp.create_measurement(self.net, "q", "line", 0.0, q_std, element=l, side='from')

        # PMU angle (va) measurements at every NON-slack bus. The slack
        # bus (bus 0) angle is the fixed reference (0 deg) and is not estimated,
        # so no va measurement is placed there. These make the angle state
        # directly observable -> correct active-power estimates -> chi^2 BDD no
        # longer false-alarms on clean data. Value in degrees, std in degrees.
        for b in self.net.bus.index:
            if b != 0:
                pp.create_measurement(self.net, "va", "bus", 0.0, VA_MEAS_STD_DEG, element=b)

        # Canonical std vector, in measurement-creation order. Used BOTH to
        # inject the noise and to weight the chi^2 statistic, guaranteeing the
        # two can never drift apart.
        self.meas_std_vector = self.net.measurement['std_dev'].values.astype(float).copy()

        # chi^2 detection threshold. dof = m - n, where n = 2*n_bus - 1
        # (the slack angle is not a free state).
        n_meas = len(self.net.measurement)
        n_states = 2 * len(self.net.bus) - 1
        self.chi2_dof = n_meas - n_states
        self.chi2_threshold = float(chi2_dist.ppf(1.0 - CHI2_PROB_FALSE, self.chi2_dof))
        logging.info(f"BDD configured: m={n_meas}, n={n_states}, dof={self.chi2_dof}, "
                     f"chi2 threshold @ p={CHI2_PROB_FALSE} -> {self.chi2_threshold:.4f}")

    def generate_profiles(self):
        """Generate the 14-day environment and demand time series.

        Produces irradiance (with daytime-only stochastic variation), ambient
        temperature, temperature-derated PV availability, and critical /
        non-critical demand with a diurnal pattern and a weekday/weekend
        factor keyed to the real calendar. All series are stored on
        ``self.df``.
        """
        logging.info("Generating Environmental & Load Profiles...")
        t_hours = np.linspace(0, 24 * self.days, self.intervals)
        time_of_day = t_hours % 24
        day_index = (t_hours // 24).astype(int)
        
        np.random.seed(42)
        cloud_cover_factors = np.random.uniform(0.6, 1.0, size=self.days + 1)
        solar_curve = np.zeros(self.intervals)
        active_hours = (time_of_day >= 6) & (time_of_day <= 18)
        solar_curve[active_hours] = np.sin(np.pi * (time_of_day[active_hours] - 6) / 12) * 800
        solar_curve = solar_curve * cloud_cover_factors[day_index]
        # Inject irradiance noise ONLY during daylight. Previously the noise
        # was added everywhere and then clipped at 0, which rectified into a
        # spurious positive night-time irradiance (a physical impossibility).
        solar_noise = np.zeros(self.intervals)
        solar_noise[active_hours] = np.random.normal(0, 5, active_hours.sum())
        solar_curve = np.clip(solar_curve + solar_noise, 0, None)

        self.df['Irradiance_W_m2'] = solar_curve

        # Ambient temperature profile (peaks mid-afternoon).
        temp_curve = 24.0 + 4.0 * np.sin(np.pi * (time_of_day - 9) / 12)
        temp_curve += np.random.normal(0, 0.5, self.intervals)
        self.df['Temperature_C'] = temp_curve

        # Temperature-derated PV. Cell temperature from the NOCT
        # model; output falls ~0.4%/C above 25 C, so Temperature_C now causally
        # drives generation (~10-11% derating at midday). Peak ~36 kW at STC.
        cell_temp = temp_curve + (PV_NOCT_C - 20.0) / 800.0 * solar_curve
        temp_derate = 1.0 + PV_TEMP_COEFF_PER_C * (cell_temp - 25.0)
        temp_derate = np.clip(temp_derate, 0.0, None)
        self.df['Solar_Available_kW'] = (
            solar_curve * PV_AREA_M2 * PV_EFFICIENCY * temp_derate) / 1000.0

        peak1 = np.exp(-0.5 * ((time_of_day - 9) / 1.5)**2)
        peak2 = np.exp(-0.5 * ((time_of_day - 19) / 2.0)**2)
        # [C] Use the REAL calendar weekday. The old rule (day_index % 7 >= 5)
        # assumed the series started on a Monday; the series starts on
        # 2026-07-01 (a Wednesday), so it was discounting Mon/Tue instead of
        # Sat/Sun. dayofweek: Mon=0 ... Sat=5, Sun=6.
        is_weekend = np.asarray(self.time_index.dayofweek >= 5)
        weekend_multiplier = np.where(is_weekend, 0.85, 1.0)
        daily_pattern = (1.0 + 0.4 * peak1 + 0.5 * peak2) * weekend_multiplier
        
        # Realistic microgrid demand (base ~20 kW, evening peak ~30 kW).
        self.df['Critical_Load_kW'] = CRITICAL_BASE_KW * daily_pattern + np.random.normal(0, 0.1, self.intervals)
        self.df['Non_Critical_Load_kW'] = NONCRITICAL_BASE_KW * daily_pattern + np.random.normal(0, 0.2, self.intervals)
        self.df['Total_Demand_kW'] = self.df['Critical_Load_kW'] + self.df['Non_Critical_Load_kW']

        self.df['Reactive_Demand_kVAR'] = self.df['Total_Demand_kW'] * np.tan(np.arccos(POWER_FACTOR))

    def extract_measurement_jacobian(self):
        """Extract the baseline measurement Jacobian ``H`` and save it.

        Runs a single power flow at the nominal operating point and assembles
        the linearised measurement model ``z = H x`` for the configured
        measurement set (voltage, injection, line-flow, and PMU-angle rows).
        The matrix is written to ``jacobian_matrix.npy`` and is the algebraic
        basis for the stealthy-attack design in later phases.

        Notes
        -----
        The rows are written in the injection-positive linearisation; the bus
        active/reactive rows are negated to match the consumption-positive
        measurement convention used by the estimator.
        """
        logging.info("Extracting Baseline H-Matrix (Safety Backup)...")
        # Extract H at a representative nominal point (base demand, PV & BESS idle).
        q_over_p = np.tan(np.arccos(POWER_FACTOR))
        self.net.load.at[0, 'p_mw'] = CRITICAL_BASE_KW / 1000.0
        self.net.load.at[1, 'p_mw'] = NONCRITICAL_BASE_KW / 1000.0
        self.net.load.at[0, 'q_mvar'] = (CRITICAL_BASE_KW / 1000.0) * q_over_p
        self.net.load.at[1, 'q_mvar'] = (NONCRITICAL_BASE_KW / 1000.0) * q_over_p

        pp.runpp(self.net)
        
        try:
            Ybus = self.net._ppc['internal']['Ybus']
            G, B = Ybus.real.todense(), Ybus.imag.todense()
            V = self.net.res_bus['vm_pu'].values
            Theta = np.deg2rad(self.net.res_bus['va_degree'].values)
            
            n_bus = len(self.net.bus)
            n_meas = len(self.net.measurement)
            n_states = 2 * n_bus - 1
            H = np.zeros((n_meas, n_states))
            
            def get_idx(b, is_v=False):
                if is_v: return n_bus - 1 + b
                return b - 1

            for idx, row in self.net.measurement.iterrows():
                m_type, el_type, el = row['measurement_type'], row['element_type'], int(row['element'])
                if el_type == 'bus' and m_type == 'v':
                    H[idx, get_idx(el, is_v=True)] = 1.0
                elif el_type == 'bus' and m_type == 'va':
                    # PMU angle measurement: d(va_i)/d(theta_i) = 1 in the
                    # angle-state sub-block. NOTE for Phase 4: this row is written
                    # in the radian-consistent linearisation used by the other
                    # rows; if the FDI attack vector is built in DEGREES, scale
                    # this row by (pi/180). Only non-slack buses carry va.
                    if el != 0:
                        H[idx, get_idx(el)] = 1.0
                elif el_type == 'bus' and m_type == 'p':
                    for j in range(n_bus):
                        t_ij = Theta[el] - Theta[j]
                        if j != 0: H[idx, get_idx(j)] = V[el] * V[j] * (G[el, j] * np.sin(t_ij) - B[el, j] * np.cos(t_ij))
                        if el != 0: H[idx, get_idx(el)] += -V[el] * V[j] * (G[el, j] * np.sin(t_ij) - B[el, j] * np.cos(t_ij))
                        H[idx, get_idx(j, is_v=True)] = V[el] * (G[el, j] * np.cos(t_ij) + B[el, j] * np.sin(t_ij))
                        if el == j: H[idx, get_idx(el, is_v=True)] += V[el] * G[el, j]
                    # The rows above are the classical INJECTION-positive
                    # derivatives. The measurement vector z is consumption-
                    # positive, so z = -P_inj and the row must be negated to stay
                    # consistent with the estimator (critical for the Phase-4
                    # stealth vector a = H*c, which must satisfy z_bad = z + a).
                    H[idx, :] *= -1.0
                elif el_type == 'bus' and m_type == 'q':
                    for j in range(n_bus):
                        t_ij = Theta[el] - Theta[j]
                        if j != 0: H[idx, get_idx(j)] = -V[el] * V[j] * (G[el, j] * np.cos(t_ij) + B[el, j] * np.sin(t_ij))
                        if el != 0: H[idx, get_idx(el)] += V[el] * V[j] * (G[el, j] * np.cos(t_ij) + B[el, j] * np.sin(t_ij))
                        H[idx, get_idx(j, is_v=True)] = V[el] * (G[el, j] * np.sin(t_ij) - B[el, j] * np.cos(t_ij))
                        if el == j: H[idx, get_idx(el, is_v=True)] += -V[el] * B[el, j]
                    # same consumption-positive negation as the p rows above.
                    H[idx, :] *= -1.0
                elif el_type == 'line' and m_type == 'p':
                    f_bus, t_bus = self.net.line.at[el, 'from_bus'], self.net.line.at[el, 'to_bus']
                    g_ij, b_ij = G[f_bus, t_bus], B[f_bus, t_bus]
                    t_ij = Theta[f_bus] - Theta[t_bus]
                    if f_bus != 0: H[idx, get_idx(f_bus)] = V[f_bus] * V[t_bus] * (g_ij * np.sin(t_ij) - b_ij * np.cos(t_ij))
                    if t_bus != 0: H[idx, get_idx(t_bus)] = -V[f_bus] * V[t_bus] * (g_ij * np.sin(t_ij) - b_ij * np.cos(t_ij))
                    H[idx, get_idx(f_bus, is_v=True)] = -V[t_bus] * (g_ij * np.cos(t_ij) + b_ij * np.sin(t_ij)) + 2 * V[f_bus] * g_ij
                    H[idx, get_idx(t_bus, is_v=True)] = -V[f_bus] * (g_ij * np.cos(t_ij) + b_ij * np.sin(t_ij))
                elif el_type == 'line' and m_type == 'q':
                    f_bus, t_bus = self.net.line.at[el, 'from_bus'], self.net.line.at[el, 'to_bus']
                    g_ij, b_ij = G[f_bus, t_bus], B[f_bus, t_bus]
                    t_ij = Theta[f_bus] - Theta[t_bus]
                    if f_bus != 0: H[idx, get_idx(f_bus)] = -V[f_bus] * V[t_bus] * (g_ij * np.cos(t_ij) + b_ij * np.sin(t_ij))
                    if t_bus != 0: H[idx, get_idx(t_bus)] = V[f_bus] * V[t_bus] * (g_ij * np.cos(t_ij) + b_ij * np.sin(t_ij))
                    H[idx, get_idx(f_bus, is_v=True)] = -V[t_bus] * (g_ij * np.sin(t_ij) - b_ij * np.cos(t_ij)) - 2 * V[f_bus] * b_ij
                    H[idx, get_idx(t_bus, is_v=True)] = -V[f_bus] * (g_ij * np.sin(t_ij) - b_ij * np.cos(t_ij))

            np.save("jacobian_matrix.npy", H)
            logging.info(f"SUCCESS: Baseline H-Matrix extracted and saved. Shape: {H.shape}")
        except Exception as e:
            logging.error(f"Mathematical extraction failed: {e}")

    def run_cyber_physical_simulation(self):
        """Run the per-step power-flow, state-estimation and detection loop.

        For each time step this method dispatches the PV, BESS (with Volt-VAR
        reactive control) and loads, solves the power flow to obtain the true
        state, forms noisy PMU measurements, solves the WLS state estimation,
        and evaluates the chi-squared detector. True state, estimated state,
        residuals and detector outputs are accumulated for export.

        Robustness
        ----------
        Steps at which the estimator or the power flow fail to converge are
        marked with ``State_Invalid_Flag = 1`` and ``Chi2_Statistic_J = NaN``
        so downstream consumers can mask them explicitly.
        """
        logging.info("Starting Spatial-Temporal Cyber-Physical Simulation Loop...")
        
        graph_data = {
            'BESS_Active_Power_kW': np.zeros(self.intervals),        # renamed
            'BESS_Reactive_Power_kVAR': np.zeros(self.intervals),    # renamed
            'BESS_SoC_percent': np.zeros(self.intervals),            # renamed
            'Chi2_Bad_Data_Flag': np.zeros(self.intervals),
            'Chi2_Statistic_J': np.zeros(self.intervals),      # continuous
            'Chi2_Threshold': np.zeros(self.intervals),        # critical value
            'State_Invalid_Flag': np.zeros(self.intervals)
        }
        
        for b in range(4):
            graph_data[f'V_true_pu_Bus{b}'] = np.zeros(self.intervals)
            graph_data[f'Theta_true_deg_Bus{b}'] = np.zeros(self.intervals)
            graph_data[f'V_est_pu_Bus{b}'] = np.zeros(self.intervals)
            graph_data[f'Theta_est_deg_Bus{b}'] = np.zeros(self.intervals)
            graph_data[f'P_est_MW_Bus{b}'] = np.zeros(self.intervals) 
            graph_data[f'Q_est_MVAR_Bus{b}'] = np.zeros(self.intervals) 
            
        for l in range(3):
            graph_data[f'I_true_kA_Line{l}'] = np.zeros(self.intervals)
            graph_data[f'P_from_MW_Line{l}'] = np.zeros(self.intervals) 
            graph_data[f'Q_from_MVAR_Line{l}'] = np.zeros(self.intervals)
            graph_data[f'P_to_MW_Line{l}'] = np.zeros(self.intervals) 
            graph_data[f'Q_to_MVAR_Line{l}'] = np.zeros(self.intervals) 
            graph_data[f'P_from_est_MW_Line{l}'] = np.zeros(self.intervals) 
            graph_data[f'Q_from_est_MVAR_Line{l}'] = np.zeros(self.intervals) 
        
        for idx in self.net.measurement.index:
            meas_type = self.net.measurement.at[idx, 'measurement_type']
            el_type = self.net.measurement.at[idx, 'element_type']
            el = int(self.net.measurement.at[idx, 'element'])
            graph_data[f'Residual_{meas_type}_{el_type}{el}'] = np.zeros(self.intervals)

        self._chi2_checked = 0   # cross-check counters (verification mode)
        self._chi2_agree = 0
        _t_start = time.time()
        _eta_reported = False
        current_soc = BESS_SOC_INIT
        batt_cap_kwh, max_p_kw, batt_eff = BESS_CAPACITY_KWH, BESS_MAX_P_KW, BESS_EFFICIENCY
        s_max_kva = BESS_S_MAX_KVA
        # Resolution-aware time step: energy[kWh] = power[kW] * step_h[h].
        # (Old code hard-coded 1 s via '/3600'; now correct for any resolution.)
        step_h = self.resolution_sec / 3600.0
        
        from pandapower.estimation import estimate, chi2_analysis
        
        for i in tqdm(range(self.intervals), desc="Graph Extraction Progress"):
            
            if i % 10000 == 0 and i > 0:
                gc.collect()

            # Project total runtime once the loop has warmed up, so a
            # multi-hour full-scale run can be planned (or aborted) early
            # instead of being discovered hours in.
            if not _eta_reported and i == 2000:
                _rate = (time.time() - _t_start) / i
                _total_h = _rate * self.intervals / 3600.0
                logging.info(f"Throughput: {_rate*1000:.1f} ms/row -> projected total "
                             f"{_total_h:.2f} h for {self.intervals:,} rows.")
                if _total_h > 3.0:
                    logging.warning("Long run: use tmux/screen/nohup so an SSH "
                                    "drop does not kill it.")
                _eta_reported = True

            # Independent high-frequency stochastic variation. v17.2 applied
            # ONE shared factor to PV and to every load, making irradiance
            # fluctuation and load switching perfectly correlated - physically
            # implausible (a passing cloud does not switch appliances). Each
            # quantity now carries its own draw.
            p_solar = self.df['Solar_Available_kW'].iloc[i] * (1.0 + np.random.normal(0, 0.05))
            p_critical = self.df['Critical_Load_kW'].iloc[i] * (1.0 + np.random.normal(0, 0.05))
            p_non_critical = self.df['Non_Critical_Load_kW'].iloc[i] * (1.0 + np.random.normal(0, 0.05))
            total_load = p_critical + p_non_critical
            q_demand = total_load * np.tan(np.arccos(POWER_FACTOR))
            
            net_demand = total_load - p_solar
            actual_batt_p = 0.0
            
            if net_demand > 0 and current_soc > BESS_SOC_MIN:
                # Discharge: cap by power rating and by energy left above the floor.
                max_energy_kwh_avail = (current_soc - BESS_SOC_MIN) / 100.0 * batt_cap_kwh
                max_p_discharge = max_energy_kwh_avail * batt_eff / step_h
                actual_batt_p = min(net_demand, max_p_kw, max_p_discharge)
                energy_drawn = (actual_batt_p * step_h) / batt_eff
                current_soc -= (energy_drawn / batt_cap_kwh) * 100
            elif net_demand < 0 and current_soc < BESS_SOC_MAX:
                # Charge: cap by power rating and by headroom below the ceiling.
                max_energy_kwh_room = (BESS_SOC_MAX - current_soc) / 100.0 * batt_cap_kwh
                max_p_charge = max_energy_kwh_room / (step_h * batt_eff)
                actual_batt_p = max(net_demand, -max_p_kw, -max_p_charge)
                energy_stored = (-actual_batt_p * step_h) * batt_eff
                current_soc += (energy_stored / batt_cap_kwh) * 100

            v_poi = graph_data['V_true_pu_Bus2'][i-1] if i > 0 else 1.0
            q_avail_kvar = np.sqrt(max(0, s_max_kva**2 - actual_batt_p**2))
            
            if 0.98 <= v_poi <= 1.02:
                actual_batt_q = 0.0
            elif v_poi < 0.92:
                actual_batt_q = q_avail_kvar
            elif 0.92 <= v_poi < 0.98:
                actual_batt_q = q_avail_kvar * (0.98 - v_poi) / (0.98 - 0.92)
            elif 1.02 < v_poi <= 1.08:
                actual_batt_q = -q_avail_kvar * (v_poi - 1.02) / (1.08 - 1.02)
            elif v_poi > 1.08:
                actual_batt_q = -q_avail_kvar

            self.net.sgen.at[0, 'p_mw'] = p_solar / 1000.0
            self.net.load.at[0, 'p_mw'] = p_critical / 1000.0
            self.net.load.at[1, 'p_mw'] = p_non_critical / 1000.0
            self.net.load.at[0, 'q_mvar'] = (p_critical / total_load) * q_demand / 1000.0 if total_load > 0 else 0
            self.net.load.at[1, 'q_mvar'] = (p_non_critical / total_load) * q_demand / 1000.0 if total_load > 0 else 0
            
            self.net.storage.at[0, 'p_mw'] = -actual_batt_p / 1000.0
            self.net.storage.at[0, 'q_mvar'] = -actual_batt_q / 1000.0 

            physics_success = False
            try:
                try:
                    pp.runpp(self.net, numba=True)
                except:
                    pp.runpp(self.net) 
                
                physics_success = True
                for b in range(4):
                    graph_data[f'V_true_pu_Bus{b}'][i] = self.net.res_bus.at[b, 'vm_pu']
                    graph_data[f'Theta_true_deg_Bus{b}'][i] = self.net.res_bus.at[b, 'va_degree']
                for l in range(3):
                    graph_data[f'I_true_kA_Line{l}'][i] = self.net.res_line.at[l, 'i_from_ka']
                    graph_data[f'P_from_MW_Line{l}'][i] = self.net.res_line.at[l, 'p_from_mw']
                    graph_data[f'Q_from_MVAR_Line{l}'][i] = self.net.res_line.at[l, 'q_from_mvar']
                    graph_data[f'P_to_MW_Line{l}'][i] = self.net.res_line.at[l, 'p_to_mw']
                    graph_data[f'Q_to_MVAR_Line{l}'][i] = self.net.res_line.at[l, 'q_to_mvar']
                    
            except Exception:
                for b in range(4):
                    graph_data[f'V_true_pu_Bus{b}'][i] = 0.0 
                    graph_data[f'Theta_true_deg_Bus{b}'][i] = 0.0
                for l in range(3):
                    graph_data[f'I_true_kA_Line{l}'][i] = 0.0
                    graph_data[f'P_from_MW_Line{l}'][i] = 0.0
                    graph_data[f'Q_from_MVAR_Line{l}'][i] = 0.0
                    graph_data[f'P_to_MW_Line{l}'][i] = 0.0
                    graph_data[f'Q_to_MVAR_Line{l}'][i] = 0.0

            if physics_success:
                v_true = self.net.res_bus['vm_pu'].values
                p_bus_meas = self.net.res_bus['p_mw'].values
                q_bus_meas = self.net.res_bus['q_mvar'].values
                va_true = self.net.res_bus['va_degree'].values
                p_line_true = self.net.res_line['p_from_mw'].values
                q_line_true = self.net.res_line['q_from_mvar'].values

                # Build measurement values in EXACTLY the order measurements were
                # created in _setup_measurements():
                #   per bus  -> [v, p, q]      (p/q consumption-positive)
                #   per line -> [p_from, q_from]
                #   per non-slack bus -> [va]  (PMU angle, in DEGREES)
                meas_vals = []
                for b_idx in range(len(self.net.bus)):
                    meas_vals.extend([v_true[b_idx], p_bus_meas[b_idx], q_bus_meas[b_idx]])
                for l_idx in range(len(self.net.line)):
                    meas_vals.extend([p_line_true[l_idx], q_line_true[l_idx]])
                for b_idx in range(len(self.net.bus)):
                    if b_idx != 0:
                        meas_vals.append(va_true[b_idx])

                # Noise uses the SAME canonical std vector that weights the
                # chi^2 statistic, so the two can never drift apart.
                noise = np.random.normal(0.0, self.meas_std_vector)
                meas_vals_noisy = np.array(meas_vals) + noise
                self.net.measurement['value'] = meas_vals_noisy

                wls_success = False
                try: 
                    wls_success = estimate(self.net)
                except: 
                    pass

                if wls_success:
                    for b in range(4):
                        graph_data[f'V_est_pu_Bus{b}'][i] = self.net.res_bus_est.at[b, 'vm_pu']
                        graph_data[f'Theta_est_deg_Bus{b}'][i] = self.net.res_bus_est.at[b, 'va_degree']
                        # Exported columns are INJECTION-positive (generation +),
                        # the natural feature convention for Phase 5/6. This is the
                        # negation of the consumption-positive measurement vector.
                        # Verified: this recovers the true injection exactly (option
                        # B of diagnose_se_convention.py gave |dInj| = 0.00 kW).
                        graph_data[f'P_est_MW_Bus{b}'][i] = -self.net.res_bus_est.at[b, 'p_mw']
                        graph_data[f'Q_est_MVAR_Bus{b}'][i] = -self.net.res_bus_est.at[b, 'q_mvar']
                    for l in range(3):
                        graph_data[f'P_from_est_MW_Line{l}'][i] = self.net.res_line_est.at[l, 'p_from_mw']
                        graph_data[f'Q_from_est_MVAR_Line{l}'][i] = self.net.res_line_est.at[l, 'q_from_mvar']
                        
                    chi2_J = 0.0  # accumulates SUM (r_i/sigma_i)^2
                    for idx in self.net.measurement.index:
                        meas_type = self.net.measurement.at[idx, 'measurement_type']
                        el_type = self.net.measurement.at[idx, 'element_type']
                        el = int(self.net.measurement.at[idx, 'element'])
                        measured_val = self.net.measurement.at[idx, 'value']
                        
                        est_val = 0.0
                        if el_type == 'bus':
                            if meas_type == 'v': est_val = self.net.res_bus_est.at[el, 'vm_pu']
                            elif meas_type == 'va': est_val = self.net.res_bus_est.at[el, 'va_degree']
                            # measurement z is consumption-positive -> compare
                            # against the raw res_bus_est sign (NOT negated).
                            elif meas_type == 'p': est_val = self.net.res_bus_est.at[el, 'p_mw']
                            elif meas_type == 'q': est_val = self.net.res_bus_est.at[el, 'q_mvar']
                        elif el_type == 'line':
                            if meas_type == 'p': est_val = self.net.res_line_est.at[el, 'p_from_mw']
                            elif meas_type == 'q': est_val = self.net.res_line_est.at[el, 'q_from_mvar']
                            
                        residual = measured_val - est_val
                        graph_data[f'Residual_{meas_type}_{el_type}{el}'][i] = residual
                        # weighted squared residual -> chi^2 statistic
                        chi2_J += (residual / self.meas_std_vector[idx]) ** 2

                    # CONVENTION: 1 = BAD DATA / anomaly, 0 = clean.
                    # (pandapower's chi2_analysis() likewise returns True when
                    # bad data is DETECTED. The report/dataset doc that calls 1
                    # "healthy" is inverted and must be corrected.)
                    # The flag now comes from the analytic statistic, which is
                    # both faster and transparent/reproducible for the paper.
                    graph_data['Chi2_Statistic_J'][i] = chi2_J
                    graph_data['Chi2_Threshold'][i] = self.chi2_threshold
                    graph_data['Chi2_Bad_Data_Flag'][i] = 1 if chi2_J > self.chi2_threshold else 0
                    graph_data['State_Invalid_Flag'][i] = 0

                    if VERIFY_AGAINST_PANDAPOWER_CHI2:
                        # Cross-check the analytic detector against pandapower's
                        # own implementation. Only for validation runs: this call
                        # re-solves the entire state estimation.
                        try:
                            pp_bad = bool(chi2_analysis(self.net))
                            self._chi2_checked += 1
                            if pp_bad == (chi2_J > self.chi2_threshold):
                                self._chi2_agree += 1
                        except Exception:
                            pass
                else:
                    for b in range(4):
                        if i > 0:
                            graph_data[f'V_est_pu_Bus{b}'][i] = graph_data[f'V_est_pu_Bus{b}'][i-1]
                            graph_data[f'Theta_est_deg_Bus{b}'][i] = graph_data[f'Theta_est_deg_Bus{b}'][i-1]
                            graph_data[f'P_est_MW_Bus{b}'][i] = graph_data[f'P_est_MW_Bus{b}'][i-1]
                            graph_data[f'Q_est_MVAR_Bus{b}'][i] = graph_data[f'Q_est_MVAR_Bus{b}'][i-1]
                        else:
                            graph_data[f'V_est_pu_Bus{b}'][i] = 1.0 
                            graph_data[f'Theta_est_deg_Bus{b}'][i] = 0.0
                    for l in range(3):
                         if i > 0:
                             graph_data[f'P_from_est_MW_Line{l}'][i] = graph_data[f'P_from_est_MW_Line{l}'][i-1]
                             graph_data[f'Q_from_est_MVAR_Line{l}'][i] = graph_data[f'Q_from_est_MVAR_Line{l}'][i-1]
                             
                    for idx in self.net.measurement.index:
                        meas_type = self.net.measurement.at[idx, 'measurement_type']
                        el_type = self.net.measurement.at[idx, 'element_type']
                        el = int(self.net.measurement.at[idx, 'element'])
                        
                        measured_val = self.net.measurement.at[idx, 'value']
                        
                        est_val = 0.0
                        if i > 0:
                            if el_type == 'bus':
                                if meas_type == 'v': est_val = graph_data[f'V_est_pu_Bus{el}'][i]
                                elif meas_type == 'va': est_val = graph_data[f'Theta_est_deg_Bus{el}'][i]
                                elif meas_type == 'p': est_val = -graph_data[f'P_est_MW_Bus{el}'][i]
                                elif meas_type == 'q': est_val = -graph_data[f'Q_est_MVAR_Bus{el}'][i]
                            elif el_type == 'line':
                                if meas_type == 'p': est_val = graph_data[f'P_from_est_MW_Line{el}'][i]
                                elif meas_type == 'q': est_val = graph_data[f'Q_from_est_MVAR_Line{el}'][i]
                        else:
                            if meas_type == 'v': est_val = 1.0
                            
                        graph_data[f'Residual_{meas_type}_{el_type}{el}'][i] = measured_val - est_val

                    # Estimator did not converge: J is undefined. Record NaN
                    # so downstream phases can mask these rows instead of
                    # mistaking a hard 0 for "perfectly clean".
                    graph_data['Chi2_Bad_Data_Flag'][i] = 0
                    graph_data['Chi2_Statistic_J'][i] = np.nan
                    graph_data['Chi2_Threshold'][i] = self.chi2_threshold
                    graph_data['State_Invalid_Flag'][i] = 1 
            else:
                for b in range(4):
                    if i > 0:
                        graph_data[f'V_est_pu_Bus{b}'][i] = graph_data[f'V_est_pu_Bus{b}'][i-1]
                        graph_data[f'Theta_est_deg_Bus{b}'][i] = graph_data[f'Theta_est_deg_Bus{b}'][i-1]
                        graph_data[f'P_est_MW_Bus{b}'][i] = graph_data[f'P_est_MW_Bus{b}'][i-1]
                        graph_data[f'Q_est_MVAR_Bus{b}'][i] = graph_data[f'Q_est_MVAR_Bus{b}'][i-1]
                    else:
                        graph_data[f'V_est_pu_Bus{b}'][i] = 1.0 
                        graph_data[f'Theta_est_deg_Bus{b}'][i] = 0.0
                for l in range(3):
                    if i > 0:
                        graph_data[f'P_from_est_MW_Line{l}'][i] = graph_data[f'P_from_est_MW_Line{l}'][i-1]
                        graph_data[f'Q_from_est_MVAR_Line{l}'][i] = graph_data[f'Q_from_est_MVAR_Line{l}'][i-1]
                        
                for idx in self.net.measurement.index:
                    meas_type = self.net.measurement.at[idx, 'measurement_type']
                    el_type = self.net.measurement.at[idx, 'element_type']
                    el = int(self.net.measurement.at[idx, 'element'])
                    
                    measured_val = np.random.normal(0, 0.001)
                    
                    est_val = 0.0
                    if i > 0:
                        if el_type == 'bus':
                            if meas_type == 'v': est_val = graph_data[f'V_est_pu_Bus{el}'][i]
                            elif meas_type == 'va': est_val = graph_data[f'Theta_est_deg_Bus{el}'][i]
                            elif meas_type == 'p': est_val = -graph_data[f'P_est_MW_Bus{el}'][i]
                            elif meas_type == 'q': est_val = -graph_data[f'Q_est_MVAR_Bus{el}'][i]
                        elif el_type == 'line':
                            if meas_type == 'p': est_val = graph_data[f'P_from_est_MW_Line{el}'][i]
                            elif meas_type == 'q': est_val = graph_data[f'Q_from_est_MVAR_Line{el}'][i]
                    else:
                        if meas_type == 'v': est_val = 1.0
                        
                    graph_data[f'Residual_{meas_type}_{el_type}{el}'][i] = measured_val - est_val
                    
                # Power flow itself failed: state and J are undefined.
                graph_data['Chi2_Bad_Data_Flag'][i] = 0
                graph_data['Chi2_Statistic_J'][i] = np.nan
                graph_data['Chi2_Threshold'][i] = self.chi2_threshold
                graph_data['State_Invalid_Flag'][i] = 1 
                
            graph_data['BESS_Active_Power_kW'][i] = actual_batt_p       # renamed
            graph_data['BESS_Reactive_Power_kVAR'][i] = actual_batt_q   # renamed
            graph_data['BESS_SoC_percent'][i] = current_soc             # renamed
            
        # Report how well the analytic detector matched pandapower's.
        if VERIFY_AGAINST_PANDAPOWER_CHI2 and self._chi2_checked > 0:
            pct = 100.0 * self._chi2_agree / self._chi2_checked
            logging.info(f"chi^2 cross-check: analytic vs pandapower agreed on "
                         f"{self._chi2_agree}/{self._chi2_checked} rows ({pct:.2f}%).")
            if pct < 99.0:
                logging.warning("chi^2 detectors DISAGREE on >1% of rows - "
                                "investigate before trusting the fast path.")
            else:
                logging.info("Agreement confirmed: safe to set "
                             "VERIFY_AGAINST_PANDAPOWER_CHI2 = False for the full run.")

        for key in list(graph_data.keys()):
            self.df[key] = graph_data.pop(key)

    def export_dataset(self, filename="Master_Microgrid_Spatial_Graph.csv"):
        """Write the accumulated dataset to a CSV file.

        Parameters
        ----------
        filename : str, optional
            Output path for the dataset. Defaults to
            ``"Master_Microgrid_Spatial_Graph.csv"``.
        """
        self.df['CB_Status'] = 1  
        self.df['Attack_Label'] = 0 
        
        self.df.reset_index(inplace=True)
        self.df.rename(columns={'index': 'Timestamp'}, inplace=True)
        
        logging.info("Writing massive dataset to disk. This may take a few minutes...")
        self.df.to_csv(filename, index=False)
        total_cols = len(self.df.columns)
        logging.info(f"Dataset successfully exported. Total Features: {total_cols}")

if __name__ == "__main__":
    print("==================================================================")
    print(" Cyber-Physical Testbed Generator (Version 17.3 - FINAL)")
    print("==================================================================")
    mode = "TEST (2 days @ 5-min preview)" if TEST_MODE else "FULL (14 days @ 1-second)"
    print(f" Mode: {mode}")
    print(f" Feeder: {sum(LINE_LENGTHS_KM.values())*1000:.0f} m | "
          f"PV peak ~{800*PV_AREA_M2*PV_EFFICIENCY/1000:.0f} kW | "
          f"Demand base ~{CRITICAL_BASE_KW+NONCRITICAL_BASE_KW:.0f} kW | "
          f"BESS {BESS_CAPACITY_KWH:.0f} kWh / {BESS_MAX_P_KW:.0f} kW")
    print("==================================================================")

    testbed = CyberPhysicalTestbed()
    testbed.generate_profiles()
    testbed.extract_measurement_jacobian()
    testbed.run_cyber_physical_simulation()

    out_name = ("Master_Microgrid_Spatial_GraphTestmode.csv" if TEST_MODE
                else "Master_Microgrid_Spatial_Graph.csv")
    testbed.export_dataset(out_name)