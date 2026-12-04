# Simulación de un Sistema VLC en Planta Minera Bajo Techo

![Portada del Proyecto](figures/vlc_mining_cover.jpg)

Simulación física y demostración interactiva en tiempo real de un sistema de **Comunicaciones por Luz Visible (VLC)** desplegado en una **nave minera techada (`10 m × 10 m × 5 m`)** en el marco de la **Industria 4.0**, evaluando su eficiencia (`SNR`) y confiabilidad (`BER`) bajo condiciones industriales hostiles y comparándolo frente a **radiofrecuencia industrial (`RF 2.4 GHz`)**.

---

## Características Principales

* **Modelado óptico 3D realista (`LoS + NLoS`):** Emisión Lambertiana desde múltiples luminarias LED en el techo combinada con reflexiones difusas de primer orden en las 4 paredes de roca/hormigón proyectado.
* **4 Condiciones hostiles simultáneas:**
  1. **Polvo mineral en suspensión (`0–250 mg/m³`):** Extinción óptica mediante Ley de Beer-Lambert y dispersión de partículas.
  2. **Humo diésel / fundición (`0–50 mg/m³`):** Alta absorción óptica por hollín submicrónico.
  3. **Temperaturas extremas (`-10 a 85 °C`):** Pérdida de potencia óptica en los LEDs (*thermal droop*), aumento del ruido térmico de Johnson-Nyquist y crecimiento exponencial de la corriente oscura en el fotodiodo `PIN`.
  4. **Obstáculos industriales 3D (*Shadowing*):** Intersección geométrica rayo-caja (*algoritmo Slab*) con maquinaria pesada (*Chancador Secundario* y *Cargador LHD*).
* **Comparación VLC vs. RF (`2.4 GHz`):** Contraste directo frente a un enlace tipo Wi-Fi / IEEE 802.15.4 sometido a **interferencia electromagnética (`EMI`)** impulsiva de motores, variadores de frecuencia (`VFD`) y soldadura.
* **Simulador web interactivo sin dependencias externas:** Servidor local ligero construido únicamente con la librería estándar de Python y `NumPy`.

---

## Estructura del Repositorio

El código fuente, la API y los conjuntos de datos están estandarizados en **inglés**, mientras que la interfaz visual y los gráficos se presentan en **español**:

```text
vlc-mineria/
├── vlc_model.py           # Motor físico-matemático del canal VLC minero y enlace RF 2.4 GHz
├── run_simulations.py     # Ejecuta los experimentos y exporta tablas CSV + figuras PNG
├── interactive_demo.py    # Servidor interactivo en tiempo real (http://localhost:8765)
├── data/                  # Resultados numéricos generados (.csv)
└── figures/               # Gráficas de cobertura, sensibilidad, comparación y mejoras (.png)
```

---

## Requisitos e Instalación

Requiere **Python 3.10+** junto con `numpy` y `matplotlib`:

```bash
git clone https://github.com/<tu-usuario>/vlc-mining-simulation.git
cd vlc-mining-simulation

python3 -m venv .venv
source .venv/bin/activate
pip install numpy matplotlib
```

*(En distribuciones como Arch Linux / CachyOS donde `python-numpy` y `python-matplotlib` ya estén instalados globalmente, puedes ejecutar los scripts directamente sin entorno virtual).*

---

## Uso

### 1. Generar todos los datos CSV y figuras de resultados
```bash
python3 run_simulations.py
```
Los resultados numéricos se guardarán en `data/` y las gráficas de alta resolución en `figures/`.

### 2. Iniciar el simulador interactivo en tiempo real
```bash
python3 interactive_demo.py
```
Abre `http://localhost:8765` en tu navegador para ajustar en vivo el nivel de polvo, humo, temperatura, interferencia `EMI`, obstáculos 3D, diversidad multi-LED y filtrado óptico, e inspeccionar el `SNR` y `BER` pasando el cursor por cualquier coordenada de la planta.

---

## Resultados Destacados

### Distribución Espacial de SNR y Sombras 3D
![Mapa de Cobertura SNR](figures/fig1_snr_coverage_map.png)

### Sensibilidad a Polvo Mineral, Humo y Temperatura Extrema
![Impacto de Polvo, Humo y Temperatura](figures/fig2_dust_smoke_temperature_impact.png)

### Comparación Tecnológica: VLC vs. RF 2.4 GHz
![Comparación VLC vs RF](figures/fig3_vlc_vs_rf_comparison.png)

### Efectividad de Recomendaciones de Ingeniería
![Mejoras Propuestas](figures/fig4_engineering_recommendations.png)

---

## Referencias Científicas

1. P. Palacios Játiva *et al.*, *"A VLC Channel Model for Underground Mining Environments With Scattering and Shadowing"*, **IEEE Access**, vol. 8, pp. 185445–185464, 2020. DOI: `10.1109/ACCESS.2020.3030615`
2. P. Palacios Játiva *et al.*, *"An Enhanced VLC Channel Model for Underground Mining Environments Considering a 3D Dust Particle Distribution Model"*, **Sensors (MDPI)**, vol. 22, no. 7, art. 2483, 2022. DOI: `10.3390/s22072483`
3. Y. Almadani *et al.*, *"Visible Light Communications for Industrial Applications—Challenges and Potentials"*, **Electronics (MDPI)**, vol. 9, no. 12, art. 2157, 2020. DOI: `10.3390/electronics9122157`
4. Y. Almadani *et al.*, *"An Experimental Evaluation of a 3D Visible Light Positioning System in an Industrial Environment with Receiver Tilt and Multipath Reflections"*, **Optics Communications**, vol. 483, art. 126654, 2021. DOI: `10.1016/j.optcom.2020.126654`

---

## Autores

* **Benjamín Tejo**
* **Paolo Agenta**

*Asignatura: Comunicaciones por Luz Visible — Profesor: Pablo Palacios Játiva*
