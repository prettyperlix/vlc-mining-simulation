"""
run_simulations.py
==================
Runs the complete suite of VLC simulations for the indoor mining plant
(10 m x 10 m x 5 m), exporting numerical CSV datasets to `data/` and
high-resolution figures to `figures/`.

Note: Code, identifiers, and CSV columns are standardized in English, while
visual plot titles, axes, and legends remain in Spanish for presentation use.
"""

from __future__ import annotations

import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from vlc_model import (
    VLCPlantConfig,
    compute_vlc_channel,
    evaluate_industrial_rf_link,
    ray_intersects_box,
)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
FIGURES_DIR = BASE_DIR / "figures"


def configure_plot_style() -> None:
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 8.5,
        "figure.titlesize": 13,
        "figure.titleweight": "bold",
        "axes.grid": True,
        "grid.alpha": 0.28,
        "grid.linestyle": "--",
    })


def write_csv(filepath: Path, headers: list[str], rows: list[list]) -> None:
    filepath.parent.mkdir(parents=True, exist_ok=True)
    with filepath.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(headers)
        writer.writerows(rows)


def run_spatial_coverage_experiment() -> list[list]:
    """Generate Figure 1: 2D SNR spatial distribution across 3 operating regimes."""
    n_pts = 75
    xs = np.linspace(0.15, 9.85, n_pts)
    ys = np.linspace(0.15, 9.85, n_pts)
    grid_x, grid_y = np.meshgrid(xs, ys)

    scenarios = [
        (
            "A) Ideal limpio\n(0 mg/m³ polvo, 25 °C, sin obstáculos)",
            VLCPlantConfig(
                dust_mg_m3=0.0, smoke_mg_m3=0.0, temperature_c=25.0, enable_obstacles=False
            ),
        ),
        (
            "B) Operación minera normal\n(80 mg/m³ polvo, 15 mg/m³ humo, 45 °C + obst.)",
            VLCPlantConfig(
                dust_mg_m3=80.0, smoke_mg_m3=15.0, temperature_c=45.0, enable_obstacles=True
            ),
        ),
        (
            "C) Condición hostil crítica\n(165 mg/m³ polvo, 30 mg/m³ humo, 70 °C + obst.)",
            VLCPlantConfig(
                dust_mg_m3=165.0, smoke_mg_m3=30.0, temperature_c=70.0, enable_obstacles=True
            ),
        ),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.9), constrained_layout=True)
    fig.suptitle("Distribución Espacial de SNR (dB) en Planta Minera Bajo Techo (Plano z = 1.0 m)")

    summary_rows = []
    vmin, vmax = -5.0, 32.0

    for ax, (title_es, cfg) in zip(axes, scenarios):
        result = compute_vlc_channel(grid_x, grid_y, cfg)
        snr_map = result["snr_db"].copy()
        obs_mask = result["obstacle_mask"]
        free_area = ~obs_mask

        snr_free = snr_map[free_area]
        ber_free = result["ber"][free_area]
        coverage_1e6 = float(np.mean(ber_free <= 1e-6) * 100.0)
        coverage_1e3 = float(np.mean(ber_free <= 1e-3) * 100.0)

        summary_rows.append([
            title_es.replace("\n", " "),
            cfg.dust_mg_m3,
            cfg.smoke_mg_m3,
            cfg.temperature_c,
            "Yes" if cfg.enable_obstacles else "No",
            round(float(np.mean(snr_free)), 2),
            round(float(np.min(snr_free)), 2),
            round(float(np.max(snr_free)), 2),
            f"{float(np.median(ber_free)):.2e}",
            round(coverage_1e6, 1),
            round(coverage_1e3, 1),
        ])

        snr_masked = np.ma.masked_where(obs_mask, snr_map)
        cmap = plt.cm.plasma.copy()
        cmap.set_bad(color="#2b2b2b")

        mesh = ax.pcolormesh(grid_x, grid_y, snr_masked, cmap=cmap, vmin=vmin, vmax=vmax, shading="auto")
        if np.min(snr_free) < 13.6 < np.max(snr_free):
            contours = ax.contour(
                grid_x, grid_y, np.where(obs_mask, np.nan, snr_map),
                levels=[13.6], colors="cyan", linewidths=1.6, linestyles="--"
            )
            ax.clabel(contours, fmt="13.6 dB (BER=10⁻⁶)", fontsize=7.5)

        for idx, (lx, ly, _) in enumerate(cfg.led_positions):
            ax.scatter(
                lx, ly, marker="*", s=150, c="#ffffff", edgecolors="#111111", linewidths=0.9,
                zorder=5, label="Luminaria LED" if idx == 0 else None
            )

        if cfg.enable_obstacles:
            for obs in cfg.obstacles:
                rect = Rectangle(
                    (obs.x_min, obs.y_min),
                    obs.x_max - obs.x_min,
                    obs.y_max - obs.y_min,
                    facecolor="#262626",
                    edgecolor="white",
                    linewidth=1.3,
                    hatch="//",
                    zorder=6,
                )
                ax.add_patch(rect)
                ax.text(
                    0.5 * (obs.x_min + obs.x_max),
                    0.5 * (obs.y_min + obs.y_max),
                    obs.label.split()[0],
                    color="white",
                    fontsize=7.5,
                    ha="center",
                    va="center",
                    weight="bold",
                    zorder=7,
                )

        ax.set_title(
            f"{title_es}\nSNR medio: {np.mean(snr_free):.1f} dB | Cob. BER≤10⁻⁶: {coverage_1e6:.1f}%"
        )
        ax.set_xlabel("Posición X [m]")
        ax.set_ylabel("Posición Y [m]")
        ax.set_aspect("equal")
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)
        ax.grid(False)

    cbar = fig.colorbar(mesh, ax=axes, orientation="vertical", fraction=0.022, pad=0.02)
    cbar.set_label("SNR Eléctrica [dB]")
    axes[0].legend(loc="upper right", framealpha=0.9)

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / "fig1_snr_coverage_map.png", dpi=220)
    plt.close(fig)
    return summary_rows


def run_dust_smoke_temperature_experiment() -> None:
    """Generate Figure 2: Parametric sensitivity of SNR and BER to dust, smoke, and temperature."""
    rx_x = np.array([3.4])
    rx_y = np.array([3.4])

    dust_values = np.linspace(0.0, 250.0, 60)
    smoke_levels = [
        (0.0, "Sin humo (0 mg/m³)", "#1b9e77", "-"),
        (15.0, "Humo diésel moderado (15 mg/m³)", "#d95f02", "--"),
        (35.0, "Humo denso / fundición (35 mg/m³)", "#7570b3", "-."),
    ]

    dust_rows = []
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.7), constrained_layout=True)
    fig.suptitle("Impacto de Polvo Mineral, Humo y Temperatura Extrema sobre SNR y BER (Pasillo Operativo)")

    ax_snr, ax_ber, ax_temp = axes

    for smoke_val, label_es, color, line_style in smoke_levels:
        snr_curve = []
        ber_curve = []
        for dust_val in dust_values:
            cfg = VLCPlantConfig(
                dust_mg_m3=float(dust_val),
                smoke_mg_m3=smoke_val,
                temperature_c=45.0,
                enable_obstacles=True,
            )
            res = compute_vlc_channel(rx_x, rx_y, cfg)
            snr_val = float(res["snr_db"][0])
            ber_val = max(float(res["ber"][0]), 1e-15)
            snr_curve.append(snr_val)
            ber_curve.append(ber_val)
            dust_rows.append([round(float(dust_val), 1), smoke_val, 45.0, round(snr_val, 3), f"{ber_val:.3e}"])

        ax_snr.plot(dust_values, snr_curve, label=label_es, color=color, linestyle=line_style, linewidth=2.1)
        ax_ber.semilogy(dust_values, ber_curve, label=label_es, color=color, linestyle=line_style, linewidth=2.1)

    ax_snr.axhline(13.6, color="#c0392b", linestyle=":", linewidth=1.5, label="Umbral URLLC (13.6 dB)")
    ax_snr.set_title("A) Degradación de SNR vs. Polvo y Humo")
    ax_snr.set_xlabel("Concentración de polvo mineral [mg/m³]")
    ax_snr.set_ylabel("SNR [dB]")
    ax_snr.legend(loc="upper right")

    ax_ber.axhline(1e-6, color="#c0392b", linestyle=":", linewidth=1.5, label="Límite URLLC (BER = 10⁻⁶)")
    ax_ber.axhline(1e-3, color="#7f8c8d", linestyle=":", linewidth=1.4, label="Límite con FEC (BER = 10⁻³)")
    ax_ber.set_ylim(1e-12, 1.0)
    ax_ber.set_title("B) Confiabilidad (BER) vs. Polvo y Humo")
    ax_ber.set_xlabel("Concentración de polvo mineral [mg/m³]")
    ax_ber.set_ylabel("Tasa de Error de Bits (BER)")
    ax_ber.legend(loc="lower right")

    temp_values = np.linspace(-10.0, 85.0, 50)
    snr_temp = []
    ber_temp = []
    temp_rows = []
    for temp_val in temp_values:
        cfg_temp = VLCPlantConfig(
            dust_mg_m3=125.0,
            smoke_mg_m3=20.0,
            temperature_c=float(temp_val),
            enable_obstacles=True,
        )
        res_temp = compute_vlc_channel(rx_x, rx_y, cfg_temp)
        s_val = float(res_temp["snr_db"][0])
        b_val = max(float(res_temp["ber"][0]), 1e-15)
        snr_temp.append(s_val)
        ber_temp.append(b_val)
        temp_rows.append([round(float(temp_val), 1), 125.0, 20.0, round(s_val, 3), f"{b_val:.3e}"])

    color_snr = "#1f78b4"
    color_ber = "#e31a1c"
    ax_temp_ber = ax_temp.twinx()

    line_1 = ax_temp.plot(temp_values, snr_temp, color=color_snr, linewidth=2.2, label="SNR [dB]")
    line_2 = ax_temp_ber.semilogy(
        temp_values, ber_temp, color=color_ber, linestyle="--", linewidth=2.1, label="BER (OOK-NRZ)"
    )
    ax_temp_ber.axhline(1e-6, color="#e31a1c", linestyle=":", alpha=0.6, linewidth=1.3)

    ax_temp.set_title("C) Efecto Térmico (-10 a 85 °C)\n(Polvo=125 mg/m³, Humo=20 mg/m³)")
    ax_temp.set_xlabel("Temperatura en la nave minera [°C]")
    ax_temp.set_ylabel("SNR [dB]", color=color_snr)
    ax_temp_ber.set_ylabel("Tasa de Error de Bits (BER)", color=color_ber)
    ax_temp_ber.set_ylim(1e-9, 1e-1)
    ax_temp_ber.grid(False)

    combined_lines = line_1 + line_2
    ax_temp.legend(combined_lines, [ln.get_label() for ln in combined_lines], loc="center left")

    write_csv(
        DATA_DIR / "dust_smoke_sweep.csv",
        ["dust_mg_m3", "smoke_mg_m3", "temperature_c", "snr_db", "ber"],
        dust_rows,
    )
    write_csv(
        DATA_DIR / "temperature_sweep.csv",
        ["temperature_c", "dust_mg_m3", "smoke_mg_m3", "snr_db", "ber"],
        temp_rows,
    )

    fig.savefig(FIGURES_DIR / "fig2_dust_smoke_temperature_impact.png", dpi=220)
    plt.close(fig)


def run_vlc_vs_rf_comparison() -> None:
    """Generate Figure 3: Technology comparison between industrial VLC and 2.4 GHz RF."""
    rx_x = np.array([3.4])
    rx_y = np.array([3.4])
    rf_distance = float(np.sqrt((3.4 - 5.0) ** 2 + (3.4 - 5.0) ** 2 + (1.0 - 5.0) ** 2))

    fig, (ax_dust, ax_emi) = plt.subplots(1, 2, figsize=(13.2, 4.8), constrained_layout=True)
    fig.suptitle("Comparación de Rendimiento: VLC Industrial vs. RF 2.4 GHz (Wi-Fi / IEEE 802.15.4)")

    comparison_rows = []

    # Sweep 1: Mineral dust concentration (0 to 280 mg/m^3) under low-moderate EMI (6 dB)
    dust_values = np.linspace(0.0, 280.0, 55)
    ber_vlc_dust = []
    ber_rf_dust = []

    for dust_val in dust_values:
        cfg_vlc = VLCPlantConfig(
            dust_mg_m3=float(dust_val), smoke_mg_m3=15.0, temperature_c=45.0, enable_obstacles=True
        )
        res_vlc = compute_vlc_channel(rx_x, rx_y, cfg_vlc)
        res_rf = evaluate_industrial_rf_link(
            rf_distance, emi_level_db=6.0, dust_mg_m3=float(dust_val), temperature_c=45.0
        )
        bv = max(float(res_vlc["ber"][0]), 1e-12)
        br = max(float(res_rf["ber"]), 1e-12)
        sv = float(res_vlc["snr_db"][0])
        sr = float(res_rf["snr_db"])
        ber_vlc_dust.append(bv)
        ber_rf_dust.append(br)
        comparison_rows.append([
            "Dust_Sweep", round(float(dust_val), 1), 6.0, round(sv, 2), f"{bv:.2e}", round(sr, 2), f"{br:.2e}"
        ])

    ax_dust.semilogy(dust_values, ber_vlc_dust, color="#2b83ba", linewidth=2.4, label="VLC (OOK, 4 LEDs)")
    ax_dust.semilogy(dust_values, ber_rf_dust, color="#d7191c", linestyle="--", linewidth=2.4, label="RF 2.4 GHz (EMI baja = 6 dB)")
    ax_dust.axhline(1e-6, color="#444444", linestyle=":", linewidth=1.4, label="Objetivo Industrial (BER = 10⁻⁶)")
    ax_dust.set_ylim(1e-12, 1.0)
    ax_dust.set_title("A) Sensibilidad al Polvo Mineral\n(Humo = 15 mg/m³, EMI baja = 6 dB)")
    ax_dust.set_xlabel("Concentración de polvo mineral [mg/m³]")
    ax_dust.set_ylabel("Tasa de Error de Bits (BER)")
    ax_dust.legend(loc="lower right")

    # Sweep 2: Electromagnetic Interference severity (0 to 30 dB) from crushers/VFDs
    emi_values = np.linspace(0.0, 30.0, 55)
    ber_vlc_emi = []
    ber_rf_emi = []
    for emi_val in emi_values:
        cfg_vlc = VLCPlantConfig(
            dust_mg_m3=70.0, smoke_mg_m3=12.0, temperature_c=45.0, enable_obstacles=True
        )
        res_vlc = compute_vlc_channel(rx_x, rx_y, cfg_vlc)
        res_rf = evaluate_industrial_rf_link(
            rf_distance, emi_level_db=float(emi_val), dust_mg_m3=70.0, temperature_c=45.0
        )
        bv = max(float(res_vlc["ber"][0]), 1e-12)
        br = max(float(res_rf["ber"]), 1e-12)
        sv = float(res_vlc["snr_db"][0])
        sr = float(res_rf["snr_db"])
        ber_vlc_emi.append(bv)
        ber_rf_emi.append(br)
        comparison_rows.append([
            "EMI_Sweep", 70.0, round(float(emi_val), 1), round(sv, 2), f"{bv:.2e}", round(sr, 2), f"{br:.2e}"
        ])

    ax_emi.semilogy(emi_values, ber_vlc_emi, color="#2b83ba", linewidth=2.4, label="VLC (Inmune a EMI electromagnética)")
    ax_emi.semilogy(emi_values, ber_rf_emi, color="#d7191c", linestyle="--", linewidth=2.4, label="RF 2.4 GHz (Vulnerable a VFD/motores)")
    ax_emi.axhline(1e-6, color="#444444", linestyle=":", linewidth=1.4, label="Objetivo Industrial (BER = 10⁻⁶)")
    ax_emi.set_ylim(1e-12, 1.0)
    ax_emi.set_title("B) Sensibilidad a Interferencia Electromagnética (EMI)\n(Polvo = 70 mg/m³, Chancadores y Soldadura)")
    ax_emi.set_xlabel("Severidad de Interferencia Electromagnética EMI [dB]")
    ax_emi.set_ylabel("Tasa de Error de Bits (BER)")
    ax_emi.legend(loc="center right")

    write_csv(
        DATA_DIR / "vlc_vs_rf_comparison.csv",
        ["experiment", "dust_mg_m3", "emi_db", "snr_vlc_db", "ber_vlc", "snr_rf_db", "ber_rf"],
        comparison_rows,
    )

    fig.savefig(FIGURES_DIR / "fig3_vlc_vs_rf_comparison.png", dpi=220)
    plt.close(fig)


def run_mitigation_evaluation() -> None:
    """Generate Figure 4: Quantitative evaluation of proposed industrial improvements."""
    n_pts = 65
    xs = np.linspace(0.2, 9.8, n_pts)
    ys = np.linspace(0.2, 9.8, n_pts)
    grid_x, grid_y = np.meshgrid(xs, ys)

    harsh_dust, harsh_smoke, harsh_temp = 130.0, 22.0, 60.0

    # Configuration 1: Single central 10 W LED luminaire (same 10 W total optical power)
    cfg_single_led = VLCPlantConfig(
        led_positions=[(5.0, 5.0, 5.0)],
        nominal_led_power_w=10.0,
        dust_mg_m3=harsh_dust, smoke_mg_m3=harsh_smoke, temperature_c=harsh_temp,
        enable_obstacles=True,
    )

    # Configuration 2: Spatial diversity (4 distributed LEDs x 2.5 W = 10 W total)
    cfg_four_leds = VLCPlantConfig(
        nominal_led_power_w=2.5,
        dust_mg_m3=harsh_dust, smoke_mg_m3=harsh_smoke, temperature_c=harsh_temp,
        enable_obstacles=True,
    )

    # Configuration 3: 4 LEDs + Optical bandpass filter + High-index concentrator lens (n=1.72)
    cfg_optimized = VLCPlantConfig(
        nominal_led_power_w=2.5,
        background_current_ua=600.0,
        lens_refractive_index=1.72,
        optical_filter_gain=0.92,
        dust_mg_m3=harsh_dust, smoke_mg_m3=harsh_smoke, temperature_c=harsh_temp,
        enable_obstacles=True,
    )

    labels_es = [
        "1) Base: 1 LED\ncentral (10 W)",
        "2) Diversidad:\n4 LEDs (4×2.5 W)",
        "3) 4 LEDs + Filtro\nóptico + Lente n=1.72",
        "4) Arquitectura\nHíbrida VLC + RF",
    ]

    coverage_1e6_list = []
    snr_p10_list = []

    for cfg in (cfg_single_led, cfg_four_leds, cfg_optimized):
        res = compute_vlc_channel(grid_x, grid_y, cfg)
        free_area = ~res["obstacle_mask"]
        ber_free = res["ber"][free_area]
        snr_free = res["snr_db"][free_area]
        coverage_1e6_list.append(float(np.mean(ber_free <= 1e-6) * 100.0))
        snr_p10_list.append(float(np.percentile(snr_free, 10)))

    # Configuration 4: Hybrid optimized VLC + automatic failover to West-wall RF access point
    res_opt = compute_vlc_channel(grid_x, grid_y, cfg_optimized)
    free_area = ~res_opt["obstacle_mask"]
    rf_ap_pos = (0.5, 5.0, 4.2)
    dist_ap = np.sqrt((grid_x - rf_ap_pos[0]) ** 2 + (grid_y - rf_ap_pos[1]) ** 2 + (1.0 - rf_ap_pos[2]) ** 2)

    rf_blocked = np.zeros_like(grid_x, dtype=bool)
    for obs in cfg_optimized.obstacles:
        rf_blocked |= ray_intersects_box(rf_ap_pos, grid_x, grid_y, 1.0, obs)

    rf_clear = evaluate_industrial_rf_link(
        dist_ap[free_area & ~rf_blocked],
        emi_level_db=4.0, dust_mg_m3=harsh_dust, temperature_c=harsh_temp, obstacle_blocked=False,
    )
    rf_shadowed = evaluate_industrial_rf_link(
        dist_ap[free_area & rf_blocked],
        emi_level_db=4.0, dust_mg_m3=harsh_dust, temperature_c=harsh_temp, obstacle_blocked=True,
    )

    ber_rf_full = np.zeros_like(grid_x, dtype=float)
    snr_rf_full = np.zeros_like(grid_x, dtype=float)
    ber_rf_full[free_area & ~rf_blocked] = rf_clear["ber"]
    snr_rf_full[free_area & ~rf_blocked] = rf_clear["snr_db"]
    ber_rf_full[free_area & rf_blocked] = rf_shadowed["ber"]
    snr_rf_full[free_area & rf_blocked] = rf_shadowed["snr_db"]

    ber_hybrid = np.minimum(res_opt["ber"][free_area], ber_rf_full[free_area])
    snr_hybrid = np.maximum(res_opt["snr_db"][free_area], snr_rf_full[free_area])
    coverage_1e6_list.append(float(np.mean(ber_hybrid <= 1e-6) * 100.0))
    snr_p10_list.append(float(np.percentile(snr_hybrid, 10)))

    fig, (ax_cov, ax_p10) = plt.subplots(1, 2, figsize=(13.0, 4.7), constrained_layout=True)
    fig.suptitle(
        f"Efectividad de Recomendaciones de Ingeniería en Entorno Severo\n"
        f"(Polvo = {harsh_dust:.0f} mg/m³, Humo = {harsh_smoke:.0f} mg/m³, T = {harsh_temp:.0f} °C, Con Obstáculos)"
    )

    bar_colors = ["#95a5a6", "#3498db", "#2ecc71", "#9b59b6"]
    x_idx = np.arange(len(labels_es))

    bars_1 = ax_cov.bar(x_idx, coverage_1e6_list, color=bar_colors, width=0.58, edgecolor="#222222")
    ax_cov.set_xticks(x_idx, labels_es)
    ax_cov.set_ylim(0, 108)
    ax_cov.set_ylabel("Área útil con BER ≤ 10⁻⁶ [%]")
    ax_cov.set_title("A) Cobertura Confiable en Planta Minera")
    for bar in bars_1:
        val = bar.get_height()
        ax_cov.text(bar.get_x() + bar.get_width() / 2, val + 1.8, f"{val:.1f}%", ha="center", weight="bold")

    bars_2 = ax_p10.bar(x_idx, snr_p10_list, color=bar_colors, width=0.58, edgecolor="#222222")
    ax_p10.axhline(13.6, color="#c0392b", linestyle="--", linewidth=1.5, label="Mínimo para BER = 10⁻⁶ (13.6 dB)")
    ax_p10.set_xticks(x_idx, labels_es)
    ax_p10.set_ylim(-42, 23)
    ax_p10.set_ylabel("SNR en zonas desfavorables (Percentil 10) [dB]")
    ax_p10.set_title("B) Robustez en Zonas de Sombra / Bordes")
    ax_p10.legend(loc="lower right")
    for bar in bars_2:
        val = bar.get_height()
        offset = 1.0 if val >= 0 else -3.2
        ax_p10.text(bar.get_x() + bar.get_width() / 2, val + offset, f"{val:.1f} dB", ha="center", weight="bold")

    mitigation_rows = [
        [lbl.replace("\n", " "), round(cov, 2), round(p10, 2)]
        for lbl, cov, p10 in zip(labels_es, coverage_1e6_list, snr_p10_list)
    ]
    write_csv(
        DATA_DIR / "mitigation_evaluation.csv",
        ["configuration", "coverage_ber_1e6_pct", "snr_p10_db"],
        mitigation_rows,
    )

    fig.savefig(FIGURES_DIR / "fig4_engineering_recommendations.png", dpi=220)
    plt.close(fig)


def generate_3d_plant_schematic() -> None:
    """Generate the dark-themed 3D isometric schematic of the mining plant."""
    fig = plt.figure(figsize=(6, 6), facecolor="#161616")
    ax = fig.add_subplot(111, projection="3d", facecolor="#161616")
    ax.computed_zorder = False

    def draw_box(x0: float, x1: float, y0: float, y1: float, z0: float, z1: float, zord: int) -> None:
        v = np.array([
            [x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
            [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1],
        ])
        faces = [
            [v[0], v[1], v[2], v[3]], [v[4], v[5], v[6], v[7]],
            [v[0], v[1], v[5], v[4]], [v[2], v[3], v[7], v[6]],
            [v[1], v[2], v[6], v[5]], [v[4], v[7], v[3], v[0]],
        ]
        poly = Poly3DCollection(
            faces, facecolors="#2a2a2a", edgecolors="#f97316", linewidths=1.3, alpha=0.92, zorder=zord
        )
        ax.add_collection3d(poly)

    ax.plot([0, 10, 10, 0, 0], [0, 0, 10, 10, 0], [0, 0, 0, 0, 0], color="#525252", lw=1.4, zorder=1)
    ax.plot([0, 10, 10, 0, 0], [0, 0, 10, 10, 0], [5, 5, 5, 5, 5], color="#737373", lw=1.3, ls="--", zorder=1)

    draw_box(1.8, 3.1, 5.8, 7.2, 0.0, 3.9, zord=3)
    draw_box(4.2, 5.8, 4.2, 5.8, 0.0, 3.6, zord=4)

    rx_pt = (3.2, 2.6, 1.0)
    leds = [(2.5, 2.5, 5.0), (7.5, 2.5, 5.0), (2.5, 7.5, 5.0), (7.5, 7.5, 5.0)]
    for lx, ly, lz in leds:
        ax.plot([lx, rx_pt[0]], [ly, rx_pt[1]], [lz, rx_pt[2]], color="#fb923c", lw=1.5, ls=":", alpha=0.85, zorder=5)
        ax.scatter([lx], [ly], [lz], s=140, c="#facc15", edgecolors="#f97316", linewidths=1.8, zorder=8)

    ax.scatter([rx_pt[0]], [rx_pt[1]], [rx_pt[2]], s=110, c="#38bdf8", edgecolors="white", linewidths=1.6, zorder=9)

    bbox_cfg = dict(boxstyle="round,pad=0.2", facecolor="#161616", edgecolor="none", alpha=0.75)
    ax.text(2.45, 6.5, 4.15, "Cargador LHD", color="white", fontsize=9, fontweight="bold", ha="center", zorder=15, bbox=bbox_cfg)
    ax.text(5.3, 5.0, 3.85, "Chancador", color="white", fontsize=9, fontweight="bold", ha="center", zorder=15, bbox=bbox_cfg)
    ax.text(rx_pt[0] - 0.4, rx_pt[1] - 1.3, rx_pt[2] - 0.1, "Receptor (z=1 m)", color="#38bdf8", fontsize=9, fontweight="bold", ha="center", zorder=15, bbox=bbox_cfg)
    ax.text(6.8, 7.8, 5.35, "4 LEDs (z=5 m)", color="#facc15", fontsize=9.5, fontweight="bold", ha="center", zorder=15, bbox=bbox_cfg)

    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.set_zlim(0, 5.6)
    ax.set_xlabel("X [m]", color="#b5b5b5", labelpad=1)
    ax.set_ylabel("Y [m]", color="#b5b5b5", labelpad=1)
    ax.set_zlabel("Z [m]", color="#b5b5b5", labelpad=1)
    ax.tick_params(colors="#8a8a8a", labelsize=8)
    ax.xaxis.pane.fill = False
    ax.yaxis.pane.fill = False
    ax.zaxis.pane.fill = False
    ax.xaxis.pane.set_edgecolor("#303030")
    ax.yaxis.pane.set_edgecolor("#303030")
    ax.zaxis.pane.set_edgecolor("#303030")
    ax.grid(True, color="#2b2b2b", linestyle=":")
    ax.view_init(elev=23, azim=-58)

    plt.subplots_adjust(left=0.02, right=0.89, bottom=0.05, top=0.96)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / "plant_3d_schematic.png", dpi=220, facecolor="#161616")
    plt.close(fig)


def main() -> None:
    configure_plot_style()
    print("[1/5] Generating spatial SNR coverage maps...")
    summary_rows = run_spatial_coverage_experiment()
    write_csv(
        DATA_DIR / "scenario_summary.csv",
        [
            "scenario", "dust_mg_m3", "smoke_mg_m3", "temperature_c", "obstacles",
            "mean_snr_db", "min_snr_db", "max_snr_db", "median_ber",
            "coverage_ber_1e6_pct", "coverage_ber_1e3_pct",
        ],
        summary_rows,
    )

    print("[2/5] Running dust, smoke, and extreme temperature sensitivity sweeps...")
    run_dust_smoke_temperature_experiment()

    print("[3/5] Running industrial VLC vs. 2.4 GHz RF comparison...")
    run_vlc_vs_rf_comparison()

    print("[4/5] Evaluating practical engineering mitigation strategies...")
    run_mitigation_evaluation()

    print("[5/5] Generating 3D plant schematic...")
    generate_3d_plant_schematic()

    print("\nAll simulations finished successfully.")
    print(f" - CSV datasets saved in: {DATA_DIR}")
    print(f" - PNG figures saved in:  {FIGURES_DIR}")


if __name__ == "__main__":
    main()
