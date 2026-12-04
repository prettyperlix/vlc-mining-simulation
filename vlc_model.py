"""
vlc_model.py
============
Physical channel and receiver model for an industrial Visible Light Communication (VLC)
system deployed inside an indoor mining plant (10 m x 10 m x 5 m crushing/processing hall)
operating under harsh environmental conditions:
  1. Suspended mineral dust (Mie scattering/absorption + Beer-Lambert extinction law).
  2. Diesel combustion / smelting smoke (high optical extinction by sub-micron soot).
  3. Extreme ambient temperatures (LED semiconductor thermal droop, Johnson-Nyquist
     thermal noise, and exponential silicon photodiode dark current).
  4. 3D industrial machinery obstacles (deterministic ray-box Line-of-Sight blockage
     combined with first-order diffuse Non-Line-of-Sight wall reflections).

Also includes a reference 2.4 GHz industrial Radio-Frequency (RF) link model
(Wi-Fi / IEEE 802.15.4) subject to impulsive Electromagnetic Interference (EMI)
from crushers, variable-frequency drives (VFDs), and arc-welding equipment.

Key scientific references:
  [1] P. Palacios Játiva et al., "A VLC Channel Model for Underground Mining
      Environments With Scattering and Shadowing," IEEE Access, vol. 8,
      pp. 185445-185464, 2020. DOI: 10.1109/ACCESS.2020.3030615
  [2] P. Palacios Játiva et al., "An Enhanced VLC Channel Model for Underground
      Mining Environments Considering a 3D Dust Particle Distribution Model,"
      Sensors (MDPI), vol. 22, no. 7, art. 2483, 2022. DOI: 10.3390/s22072483
  [3] Y. Almadani et al., "Visible Light Communications for Industrial
      Applications—Challenges and Potentials," Electronics (MDPI), vol. 9,
      no. 12, art. 2157, 2020. DOI: 10.3390/electronics9122157
  [4] Y. Almadani et al., "An Experimental Evaluation of a 3D Visible Light
      Positioning System in an Industrial Environment with Receiver Tilt and
      Multipath Reflections," Optics Communications (ScienceDirect), vol. 483,
      art. 126654, 2021. DOI: 10.1016/j.optcom.2020.126654
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Dict, List, Tuple
import numpy as np


# Universal physical constants
BOLTZMANN_K = 1.380649e-23   # Boltzmann constant [J/K]
ELECTRON_CHARGE = 1.60217663e-19  # Elementary charge [C]

# Vectorized complementary error function (avoids requiring scipy)
_erfc_vec = np.vectorize(math.erfc, otypes=[float])


def q_function(x: np.ndarray | float) -> np.ndarray:
    """Standard Gaussian tail function: Q(x) = 0.5 * erfc(x / sqrt(2))."""
    arr = np.asarray(x, dtype=float)
    arr_clipped = np.clip(arr, 0.0, 38.0)
    return 0.5 * _erfc_vec(arr_clipped / math.sqrt(2.0))


@dataclass
class Obstacle3D:
    """Axis-aligned 3D bounding box (AABB) representing heavy mining machinery or pillars."""
    label: str
    x_min: float
    x_max: float
    y_min: float
    y_max: float
    z_min: float
    z_max: float

    def contains_xy_point(self, x: np.ndarray, y: np.ndarray, z_rx: float) -> np.ndarray:
        """Return boolean mask indicating whether receiver coordinates lie inside this obstacle."""
        if not (self.z_min <= z_rx <= self.z_max):
            return np.zeros_like(x, dtype=bool)
        return (x >= self.x_min) & (x <= self.x_max) & (y >= self.y_min) & (y <= self.y_max)


@dataclass
class VLCPlantConfig:
    """Geometric, optoelectronic, and environmental parameters of the indoor mining plant."""
    # Indoor mining hall dimensions [m]
    length_x: float = 10.0
    width_y: float = 10.0
    height_z: float = 5.0
    rx_height: float = 1.0  # Optical sensor height mounted on LHD vehicle / equipment [m]

    # (x, y, z) ceiling coordinates of the 4 industrial LED luminaires [m]
    led_positions: List[Tuple[float, float, float]] = field(
        default_factory=lambda: [
            (2.5, 2.5, 5.0),
            (7.5, 2.5, 5.0),
            (2.5, 7.5, 5.0),
            (7.5, 7.5, 5.0),
        ]
    )

    # Industrial LED transmitter parameters
    nominal_led_power_w: float = 2.5      # Radiated optical power per luminaire at 25 °C [W]
    led_half_angle_deg: float = 60.0      # Semi-angle at half illuminance Phi_1/2 [deg]
    led_thermal_droop_coeff: float = 0.0045  # Relative optical power drop per °C above 25 °C

    # Optical receiver parameters (Silicon PIN photodiode + hemispherical concentrator)
    pd_area_m2: float = 1.0e-4            # Active photodiode area: 1.0 cm^2 [m^2]
    responsivity_a_w: float = 0.55        # Photodiode responsivity R_pd [A/W]
    fov_deg: float = 70.0                 # Receiver field-of-view semi-angle Psi_c [deg]
    optical_filter_gain: float = 1.0      # Optical bandpass filter transmittance T_s
    lens_refractive_index: float = 1.5    # Non-imaging concentrator refractive index n

    # Receiver front-end electronics and noise parameters
    bandwidth_hz: float = 50.0e6          # Electrical noise bandwidth for 50 Mbps OOK-NRZ [Hz]
    load_resistance_ohm: float = 50.0     # Equivalent front-end input load impedance [Ohm]
    amp_noise_figure: float = 2.0         # Preamplifier noise figure (3 dB -> linear 2.0)
    background_current_ua: float = 5100.0 # Ambient industrial stray-light photocurrent [uA]
    dark_current_25c_na: float = 10.0     # Photodiode dark current at 25 °C [nA]

    # First-order diffuse wall reflections (shotcrete / rough rock walls)
    wall_reflectivity: float = 0.35       # Mean diffuse reflectance rho
    enable_nlos: bool = True

    # Harsh mining environmental variables
    dust_mg_m3: float = 80.0              # Suspended mineral dust concentration [mg/m^3]
    smoke_mg_m3: float = 15.0             # Diesel / smelting smoke concentration [mg/m^3]
    temperature_c: float = 45.0           # Ambient operating temperature [°C]
    enable_obstacles: bool = True

    # Mass-specific visible extinction cross-sections [m^2/mg]
    # Mineral dust (2-10 um particles): ~0.0012 m^2/mg (1.2 m^2/g)
    # Diesel soot smoke (0.1-1 um sub-micron carbon): ~0.0080 m^2/mg (8.0 m^2/g)
    dust_mass_extinction: float = 0.0012
    smoke_mass_extinction: float = 0.0080

    # 3D machinery and structural obstacles inside the mining hall
    obstacles: List[Obstacle3D] = field(
        default_factory=lambda: [
            Obstacle3D(
                label="Chancador Secundario",
                x_min=4.2, x_max=5.8,
                y_min=4.2, y_max=5.8,
                z_min=0.0, z_max=3.6,
            ),
            Obstacle3D(
                label="Cargador LHD / Pilar",
                x_min=1.8, x_max=3.1,
                y_min=5.8, y_max=7.2,
                z_min=0.0, z_max=3.9,
            ),
        ]
    )


def lambertian_order(half_angle_deg: float) -> float:
    """Compute Lambertian emission order m = -ln(2) / ln(cos(Phi_1/2))."""
    rad = math.radians(half_angle_deg)
    return -math.log(2.0) / math.log(math.cos(rad))


def concentrator_gain(psi_rad: np.ndarray, fov_deg: float, refractive_index: float) -> np.ndarray:
    """Optical gain g(psi) of an ideal non-imaging hemispherical concentrator."""
    fov_rad = math.radians(fov_deg)
    gain_val = (refractive_index ** 2) / (math.sin(fov_rad) ** 2)
    return np.where(psi_rad <= fov_rad, gain_val, 0.0)


def total_extinction_coefficient(cfg: VLCPlantConfig) -> float:
    """Total optical extinction coefficient gamma [m^-1] due to mineral dust and smoke."""
    gamma_dust = cfg.dust_mass_extinction * max(0.0, cfg.dust_mg_m3)
    gamma_smoke = cfg.smoke_mass_extinction * max(0.0, cfg.smoke_mg_m3)
    return gamma_dust + gamma_smoke


def temperature_adjusted_led_power(cfg: VLCPlantConfig) -> float:
    """Optical power per LED luminaire adjusted for semiconductor thermal droop."""
    delta_t = cfg.temperature_c - 25.0
    scale = 1.0 - cfg.led_thermal_droop_coeff * delta_t
    scale = min(1.10, max(0.20, scale))
    return cfg.nominal_led_power_w * scale


def ray_intersects_box(
    tx_pos: Tuple[float, float, float],
    rx_x: np.ndarray,
    rx_y: np.ndarray,
    rx_z: float,
    box: Obstacle3D,
) -> np.ndarray:
    """
    Vectorized 3D Slab ray-box intersection test checking whether the segment from
    `tx_pos` to `(rx_x, rx_y, rx_z)` intersects `box`.
    Returns True wherever the Line-of-Sight (LoS) ray is blocked.
    """
    ox, oy, oz = tx_pos
    dx = rx_x - ox
    dy = rx_y - oy
    dz = np.full_like(rx_x, rx_z - oz, dtype=float)

    eps = 1e-12
    t_min = np.zeros_like(rx_x, dtype=float)
    t_max = np.ones_like(rx_x, dtype=float)

    for origin, direction, b_min, b_max in (
        (ox, dx, box.x_min, box.x_max),
        (oy, dy, box.y_min, box.y_max),
        (oz, dz, box.z_min, box.z_max),
    ):
        parallel = np.abs(direction) < eps
        inv_d = np.where(parallel, 0.0, 1.0 / np.where(parallel, 1.0, direction))
        t1 = (b_min - origin) * inv_d
        t2 = (b_max - origin) * inv_d
        t_near = np.minimum(t1, t2)
        t_far = np.maximum(t1, t2)

        outside_parallel = parallel & ((origin < b_min) | (origin > b_max))
        t_min = np.where(parallel, t_min, np.maximum(t_min, t_near))
        t_max = np.where(parallel, t_max, np.minimum(t_max, t_far))
        t_max = np.where(outside_parallel, -1.0, t_max)

    return t_max >= np.maximum(t_min, 0.0)


def generate_wall_patches(
    length_x: float,
    width_y: float,
    height_z: float,
    rx_height: float,
    n_horiz: int = 12,
    n_vert: int = 5,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Discretize the 4 vertical hall walls (above the receiver plane) into reflective
    surface elements for first-order diffuse NLoS channel computation.
    Returns (patch_centers [M, 3], patch_normals [M, 3], patch_areas [M]).
    """
    z_vals = np.linspace(rx_height + 0.2, height_z - 0.2, n_vert)
    dz = (height_z - rx_height) / n_vert

    centers = []
    normals = []
    areas = []

    # South wall (y = 0, normal +y) and North wall (y = width_y, normal -y)
    xs = np.linspace(0.5 * length_x / n_horiz, length_x - 0.5 * length_x / n_horiz, n_horiz)
    dx = length_x / n_horiz
    for z in z_vals:
        for x in xs:
            centers.append([x, 0.0, z])
            normals.append([0.0, 1.0, 0.0])
            areas.append(dx * dz)

            centers.append([x, width_y, z])
            normals.append([0.0, -1.0, 0.0])
            areas.append(dx * dz)

    # West wall (x = 0, normal +x) and East wall (x = length_x, normal -x)
    ys = np.linspace(0.5 * width_y / n_horiz, width_y - 0.5 * width_y / n_horiz, n_horiz)
    dy = width_y / n_horiz
    for z in z_vals:
        for y in ys:
            centers.append([0.0, y, z])
            normals.append([1.0, 0.0, 0.0])
            areas.append(dy * dz)

            centers.append([length_x, y, z])
            normals.append([-1.0, 0.0, 0.0])
            areas.append(dy * dz)

    return np.array(centers), np.array(normals), np.array(areas)


def compute_vlc_channel(
    rx_x: np.ndarray,
    rx_y: np.ndarray,
    cfg: VLCPlantConfig,
) -> Dict[str, np.ndarray]:
    """
    Evaluate the full VLC link over a grid or array of receiver coordinates (rx_x, rx_y)
    at height `cfg.rx_height`.
    Returns dictionary containing:
      - h_los: direct LoS DC channel gain
      - h_nlos: first-order wall reflection DC channel gain
      - h_total: combined optical DC gain
      - rx_power_w: received optical power [W]
      - snr_linear: linear electrical SNR
      - snr_db: electrical SNR [dB]
      - ber: Bit Error Rate for equiprobable OOK-NRZ modulation
      - obstacle_mask: boolean mask marking physical machinery footprints
      - visible_led_fraction: fraction of LED luminaires with unobstructed LoS
    """
    rx_x = np.asarray(rx_x, dtype=float)
    rx_y = np.asarray(rx_y, dtype=float)
    orig_shape = rx_x.shape
    x_flat = rx_x.ravel()
    y_flat = rx_y.ravel()
    z_rx = cfg.rx_height

    m_order = lambertian_order(cfg.led_half_angle_deg)
    gamma_ext = total_extinction_coefficient(cfg)
    led_power_w = temperature_adjusted_led_power(cfg)

    h_los = np.zeros_like(x_flat, dtype=float)
    visible_leds = np.zeros_like(x_flat, dtype=float)
    n_leds = max(1, len(cfg.led_positions))

    # 1. Direct Line-of-Sight (LoS) contribution from each ceiling LED luminaire
    for led_pos in cfg.led_positions:
        lx, ly, lz = led_pos
        dx = x_flat - lx
        dy = y_flat - ly
        dz = z_rx - lz
        dist = np.sqrt(dx * dx + dy * dy + dz * dz)

        # Downward-facing LED (0, 0, -1) and upward-facing horizontal receiver (0, 0, +1)
        cos_phi = np.clip(-dz / dist, 0.0, 1.0)
        cos_psi = cos_phi
        psi_rad = np.arccos(cos_psi)

        g_conc = concentrator_gain(psi_rad, cfg.fov_deg, cfg.lens_refractive_index)
        beer_lambert = np.exp(-gamma_ext * dist)

        visibility = np.ones_like(x_flat, dtype=float)
        if cfg.enable_obstacles:
            for obs in cfg.obstacles:
                blocked = ray_intersects_box(led_pos, x_flat, y_flat, z_rx, obs)
                visibility = np.where(blocked, 0.0, visibility)

        visible_leds += visibility

        h_led = (
            ((m_order + 1.0) * cfg.pd_area_m2 / (2.0 * math.pi * (dist ** 2)))
            * (cos_phi ** m_order)
            * cfg.optical_filter_gain
            * g_conc
            * cos_psi
            * visibility
            * beer_lambert
        )
        h_los += h_led

    # 2. First-order diffuse Non-Line-of-Sight (NLoS) reflections off mining hall walls
    h_nlos = np.zeros_like(x_flat, dtype=float)
    if cfg.enable_nlos and cfg.wall_reflectivity > 0.0:
        w_centers, w_normals, w_areas = generate_wall_patches(
            cfg.length_x, cfg.width_y, cfg.height_z, z_rx
        )
        wall_irradiance = np.zeros(len(w_centers), dtype=float)
        for led_pos in cfg.led_positions:
            vec_lw = w_centers - np.array(led_pos)
            d1 = np.linalg.norm(vec_lw, axis=1)
            cos_phi1 = np.clip(-vec_lw[:, 2] / d1, 0.0, 1.0)
            cos_alpha1 = np.clip(np.sum((-vec_lw) * w_normals, axis=1) / d1, 0.0, 1.0)
            atten_d1 = np.exp(-gamma_ext * d1)
            wall_irradiance += (
                ((m_order + 1.0) / (2.0 * math.pi * (d1 ** 2)))
                * (cos_phi1 ** m_order)
                * cos_alpha1
                * atten_d1
            )

        wx = w_centers[:, 0:1]
        wy = w_centers[:, 1:2]
        wz = w_centers[:, 2:3]
        nx = w_normals[:, 0:1]
        ny = w_normals[:, 1:2]
        nz = w_normals[:, 2:3]

        vx = x_flat[None, :] - wx
        vy = y_flat[None, :] - wy
        vz = z_rx - wz
        d2 = np.maximum(np.sqrt(vx * vx + vy * vy + vz * vz), 0.15)

        cos_alpha2 = np.clip((vx * nx + vy * ny + vz * nz) / d2, 0.0, 1.0)
        cos_psi2 = np.clip((-vz) / d2, 0.0, 1.0)
        psi2_rad = np.arccos(cos_psi2)
        g_conc2 = concentrator_gain(psi2_rad, cfg.fov_deg, cfg.lens_refractive_index)
        atten_d2 = np.exp(-gamma_ext * d2)

        patch_contributions = (
            (wall_irradiance[:, None] * cfg.wall_reflectivity * w_areas[:, None] / math.pi)
            * (cfg.pd_area_m2 / (d2 ** 2))
            * cos_alpha2
            * cfg.optical_filter_gain
            * g_conc2
            * cos_psi2
            * atten_d2
        )
        h_nlos = np.sum(patch_contributions, axis=0)

    # Mark coordinates physically occupied by opaque machinery
    obstacle_mask = np.zeros_like(x_flat, dtype=bool)
    if cfg.enable_obstacles:
        for obs in cfg.obstacles:
            obstacle_mask |= obs.contains_xy_point(x_flat, y_flat, z_rx)

    h_total = h_los + h_nlos
    rx_power_w = led_power_w * h_total

    # 3. Temperature-dependent receiver noise model (shot noise + thermal noise)
    temp_k = cfg.temperature_c + 273.15
    bw = cfg.bandwidth_hz

    # Silicon PIN dark current approximately doubles every ~8.5 °C
    i_dark = (cfg.dark_current_25c_na * 1e-9) * (2.0 ** ((cfg.temperature_c - 25.0) / 8.5))
    i_bg = cfg.background_current_ua * 1e-6
    i_sig = cfg.responsivity_a_w * rx_power_w

    # Personick noise-bandwidth integral for rectangular NRZ pulses (I2 = 0.562)
    i2_factor = 0.562
    sigma2_shot = (
        2.0 * ELECTRON_CHARGE * i_sig * bw
        + 2.0 * ELECTRON_CHARGE * i_bg * i2_factor * bw
        + 2.0 * ELECTRON_CHARGE * i_dark * bw
    )
    sigma2_thermal = (
        4.0 * BOLTZMANN_K * temp_k * cfg.amp_noise_figure * bw / cfg.load_resistance_ohm
    )
    sigma2_total = sigma2_shot + sigma2_thermal

    snr_linear = (i_sig ** 2) / np.maximum(sigma2_total, 1e-30)
    snr_db = 10.0 * np.log10(np.maximum(snr_linear, 1e-12))

    # Bit Error Rate (BER) for equiprobable OOK-NRZ intensity modulation
    ber = q_function(np.sqrt(snr_linear))

    return {
        "h_los": h_los.reshape(orig_shape),
        "h_nlos": h_nlos.reshape(orig_shape),
        "h_total": h_total.reshape(orig_shape),
        "rx_power_w": rx_power_w.reshape(orig_shape),
        "snr_linear": snr_linear.reshape(orig_shape),
        "snr_db": snr_db.reshape(orig_shape),
        "ber": ber.reshape(orig_shape),
        "obstacle_mask": obstacle_mask.reshape(orig_shape),
        "visible_led_fraction": (visible_leds / n_leds).reshape(orig_shape),
    }


def evaluate_industrial_rf_link(
    distance_m: np.ndarray | float,
    emi_level_db: np.ndarray | float = 15.0,
    dust_mg_m3: np.ndarray | float = 80.0,
    temperature_c: np.ndarray | float = 45.0,
    obstacle_blocked: bool = False,
) -> Dict[str, np.ndarray]:
    """
    Reference 2.4 GHz industrial RF link model (Wi-Fi / IEEE 802.15.4) inside the mining hall:
      - Practically immune to micron-sized mineral dust and smoke (lambda = 12.5 cm >> particle size).
      - Experiences partial diffraction/shadowing loss (~9 dB) behind metallic machinery.
      - Highly susceptible to impulsive Electromagnetic Interference (EMI) from crushers,
        VFDs, and arc welding (modeled via a two-state Gaussian-impulsive Middleton Class-A mixture).
    """
    dist = np.maximum(np.asarray(distance_m, dtype=float), 1.0)
    emi_db = np.asarray(emi_level_db, dtype=float)
    dust = np.asarray(dust_mg_m3, dtype=float)
    temp_k = np.asarray(temperature_c, dtype=float) + 273.15

    # RF transmit power: +15 dBm over 20 MHz channel
    p_tx_dbm = 15.0
    pl_1m_db = 40.05       # Free-space path loss at 1 m for 2.4 GHz
    path_loss_exp = 2.85   # Log-distance path-loss exponent in metallic/rock industrial hall
    obstacle_loss_db = 9.0 if obstacle_blocked else 0.0
    dust_loss_db = 1.0e-4 * dust * dist
    multipath_margin_db = 6.0

    p_rx_dbm = p_tx_dbm - (
        pl_1m_db + 10.0 * path_loss_exp * np.log10(dist) + obstacle_loss_db + dust_loss_db + multipath_margin_db
    )

    bw_rf = 20.0e6
    thermal_noise_w = BOLTZMANN_K * temp_k * bw_rf * (10.0 ** (6.0 / 10.0))
    base_noise_dbm = 10.0 * np.log10(thermal_noise_w * 1e3)

    # Quiet industrial ISM floor at emi_db = 0; rising continuous + impulsive bursts with heavy machinery
    continuous_noise_dbm = base_noise_dbm + 18.0 + 0.55 * emi_db
    impulsive_noise_dbm = base_noise_dbm + 24.0 + 1.15 * emi_db

    snr_cont_db = p_rx_dbm - continuous_noise_dbm
    snr_imp_db = p_rx_dbm - impulsive_noise_dbm

    snr_cont_lin = 10.0 ** (snr_cont_db / 10.0)
    snr_imp_lin = 10.0 ** (snr_imp_db / 10.0)

    p_imp = np.where(emi_db > 1.0, 0.18, 0.01)
    effective_noise_mw = (
        (1.0 - p_imp) * (10.0 ** (continuous_noise_dbm / 10.0))
        + p_imp * (10.0 ** (impulsive_noise_dbm / 10.0))
    )
    effective_snr_lin = (10.0 ** (p_rx_dbm / 10.0)) / effective_noise_mw
    effective_snr_db = 10.0 * np.log10(np.maximum(effective_snr_lin, 1e-12))

    ber_rf = (1.0 - p_imp) * q_function(np.sqrt(snr_cont_lin)) + p_imp * q_function(np.sqrt(snr_imp_lin))

    return {
        "snr_db": effective_snr_db,
        "ber": ber_rf,
    }
