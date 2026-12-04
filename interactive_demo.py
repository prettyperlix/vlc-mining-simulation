"""
interactive_demo.py
===================
Real-time interactive web simulator powered exclusively by Python's standard
library (`http.server`, `json`) coupled to `vlc_model.py` (`NumPy`).

All backend code, API endpoints, JSON fields, and JavaScript identifiers are
standardized in English, while the user-facing visual frontend remains in
Spanish for live academic presentation.

Usage:
    python3 interactive_demo.py
Then open:
    http://localhost:8765
"""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import sys
from urllib.parse import parse_qs, urlparse
import webbrowser
import numpy as np

from vlc_model import (
    VLCPlantConfig,
    compute_vlc_channel,
    evaluate_industrial_rf_link,
)

PORT = 8765

HTML_UI = """<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Simulador VLC en Planta Minera Bajo Techo</title>
<style>
  :root {
    --bg: #0f172a;
    --panel: #1e293b;
    --border: #334155;
    --text: #f1f5f9;
    --muted: #94a3b8;
    --accent: #38bdf8;
    --ok: #22c55e;
    --warn: #f59e0b;
    --bad: #ef4444;
  }
  * { box-sizing: border-box; font-family: system-ui, -apple-system, sans-serif; }
  body { margin: 0; background: var(--bg); color: var(--text); padding: 18px 24px; }
  header { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 12px; margin-bottom: 16px; border-bottom: 1px solid var(--border); padding-bottom: 12px; }
  h1 { margin: 0; font-size: 1.3rem; color: var(--accent); }
  .sub { color: var(--muted); font-size: 0.88rem; margin-top: 3px; }
  .presets { display: flex; gap: 8px; flex-wrap: wrap; }
  button {
    background: #2563eb; color: white; border: none; border-radius: 6px;
    padding: 7px 12px; font-size: 0.83rem; font-weight: 600; cursor: pointer;
  }
  button:hover { background: #1d4ed8; }
  button.secondary { background: #334155; }
  button.secondary:hover { background: #475569; }
  .layout { display: grid; grid-template-columns: 330px 1fr; gap: 18px; }
  @media (max-width: 960px) { .layout { grid-template-columns: 1fr; } }
  .card { background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 15px; }
  .card h2 { margin: 0 0 12px 0; font-size: 0.98rem; color: #e2e8f0; border-bottom: 1px solid var(--border); padding-bottom: 7px; }
  .ctrl { margin-bottom: 13px; }
  .ctrl label { display: flex; justify-content: space-between; font-size: 0.85rem; margin-bottom: 4px; color: #cbd5e1; }
  .ctrl span.val { font-weight: 700; color: var(--accent); }
  input[type=range] { width: 100%; accent-color: var(--accent); cursor: pointer; }
  .chk { display: flex; align-items: center; gap: 8px; margin-bottom: 9px; font-size: 0.86rem; cursor: pointer; }
  .kpis { display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin-bottom: 14px; }
  @media (max-width: 800px) { .kpis { grid-template-columns: repeat(2, 1fr); } }
  .kpi { background: #0b1220; border: 1px solid var(--border); border-radius: 8px; padding: 11px 13px; }
  .kpi .lbl { font-size: 0.76rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }
  .kpi .num { font-size: 1.35rem; font-weight: 700; margin-top: 4px; }
  .viz-grid { display: grid; grid-template-columns: 1fr 300px; gap: 16px; align-items: start; }
  @media (max-width: 1100px) { .viz-grid { grid-template-columns: 1fr; } }
  canvas { width: 100%; max-width: 520px; aspect-ratio: 1 / 1; border-radius: 8px; border: 1px solid var(--border); display: block; margin: 0 auto; cursor: crosshair; }
  .probe { font-size: 0.85rem; color: #cbd5e1; background: #0b1220; padding: 10px 12px; border-radius: 8px; border: 1px solid var(--border); margin-top: 10px; }
  .bar-wrap { margin-top: 10px; }
  .bar-label { display: flex; justify-content: space-between; font-size: 0.82rem; margin-bottom: 4px; }
  .bar-bg { height: 12px; background: #0b1220; border-radius: 6px; overflow: hidden; border: 1px solid var(--border); }
  .bar-fill { height: 100%; transition: width 0.2s ease; }
  .legend-scale { display: flex; align-items: center; justify-content: space-between; font-size: 0.78rem; color: var(--muted); margin-top: 6px; max-width: 520px; margin-left: auto; margin-right: auto; }
  .grad { flex: 1; height: 10px; margin: 0 8px; border-radius: 4px; background: linear-gradient(90deg, #1e1b4b, #6d28d9, #db2777, #f97316, #facc15); }
</style>
</head>
<body>
<header>
  <div>
    <h1>Simulador VLC — Planta Minera Bajo Techo (10 m × 10 m × 5 m)</h1>
    <div class="sub">Proyecto 2: Evaluación de Polvo Mineral, Humo, Temperatura Extrema, Obstáculos 3D y Comparación RF</div>
  </div>
  <div class="presets">
    <button class="secondary" onclick="applyPreset(0, 0, 25, 4, false, true, true, false)">1. Ideal Limpio</button>
    <button onclick="applyPreset(80, 15, 45, 10, true, true, true, false)">2. Operación Minera</button>
    <button class="secondary" onclick="applyPreset(170, 32, 72, 8, true, true, true, false)">3. Tormenta Polvo + Calor</button>
    <button class="secondary" onclick="applyPreset(75, 12, 45, 24, true, true, true, false)">4. Alta EMI Motores</button>
    <button onclick="applyPreset(130, 22, 60, 12, true, true, true, true)">5. Con Mejoras Ópticas</button>
  </div>
</header>

<div class="layout">
  <div class="card">
    <h2>Condiciones del Entorno Hostil</h2>
    <div class="ctrl">
      <label>Polvo mineral [mg/m³] <span class="val" id="val_dust">80</span></label>
      <input type="range" id="dust" min="0" max="260" step="5" value="80" oninput="updateSimulation()">
    </div>
    <div class="ctrl">
      <label>Humo diésel / fundición [mg/m³] <span class="val" id="val_smoke">15</span></label>
      <input type="range" id="smoke" min="0" max="50" step="1" value="15" oninput="updateSimulation()">
    </div>
    <div class="ctrl">
      <label>Temperatura ambiente [°C] <span class="val" id="val_temp">45 °C</span></label>
      <input type="range" id="temp" min="-10" max="85" step="1" value="45" oninput="updateSimulation()">
    </div>
    <div class="ctrl">
      <label>Interferencia EMI sobre RF [dB] <span class="val" id="val_emi">10 dB</span></label>
      <input type="range" id="emi" min="0" max="30" step="1" value="10" oninput="updateSimulation()">
    </div>

    <h2 style="margin-top:16px;">Arquitectura y Mejoras</h2>
    <label class="chk"><input type="checkbox" id="obstacles" checked onchange="updateSimulation()"> Incluir obstáculos 3D (Chancador + LHD)</label>
    <label class="chk"><input type="checkbox" id="nlos" checked onchange="updateSimulation()"> Reflexiones difusas en paredes (NLoS)</label>
    <label class="chk"><input type="checkbox" id="multi_led" checked onchange="updateSimulation()"> Diversidad espacial (4 LEDs vs. 1 LED central)</label>
    <label class="chk"><input type="checkbox" id="optical_filter" onchange="updateSimulation()"> Filtro óptico pasa-banda + Lente (n = 1.72)</label>
  </div>

  <div>
    <div class="kpis">
      <div class="kpi">
        <div class="lbl">SNR Medio VLC</div>
        <div class="num" id="kpi_snr">-- dB</div>
      </div>
      <div class="kpi">
        <div class="lbl">Cobertura BER ≤ 10⁻⁶</div>
        <div class="num" id="kpi_coverage">-- %</div>
      </div>
      <div class="kpi">
        <div class="lbl">BER Pasillo VLC (3.4, 3.4)</div>
        <div class="num" id="kpi_ber_vlc">--</div>
      </div>
      <div class="kpi">
        <div class="lbl">BER Enlace RF 2.4 GHz</div>
        <div class="num" id="kpi_ber_rf">--</div>
      </div>
    </div>

    <div class="card viz-grid">
      <div>
        <h2>Mapa de Calor SNR [dB] en Plano Receptor (z = 1.0 m)</h2>
        <canvas id="heatmap" width="480" height="480"></canvas>
        <div class="legend-scale">
          <span>-5 dB (Sombra/Corte)</span>
          <div class="grad"></div>
          <span>+32 dB (Óptimo)</span>
        </div>
      </div>

      <div>
        <h2>Diagnóstico en Tiempo Real</h2>
        <div class="bar-wrap">
          <div class="bar-label"><span>Calidad VLC (Pasillo)</span><span id="bar_txt_vlc">--</span></div>
          <div class="bar-bg"><div class="bar-fill" id="bar_vlc" style="width:50%; background:#38bdf8;"></div></div>
        </div>
        <div class="bar-wrap" style="margin-top:14px;">
          <div class="bar-label"><span>Calidad RF 2.4 GHz</span><span id="bar_txt_rf">--</span></div>
          <div class="bar-bg"><div class="bar-fill" id="bar_rf" style="width:50%; background:#f97316;"></div></div>
        </div>

        <div class="probe" id="probe_box">
          <strong>Inspección puntual:</strong><br>
          Pasa el cursor sobre el mapa para leer el SNR y BER exactos en cualquier coordenada de la nave minera.
        </div>

        <div class="probe" id="diagnosis_box" style="margin-top:10px; line-height:1.45;">
          Cargando simulación física...
        </div>
      </div>
    </div>
  </div>
</div>

<script>
let latestResult = null;
let debounceTimer = null;

function applyPreset(dust, smoke, temp, emi, obstacles, nlos, multiLed, opticalFilter) {
  document.getElementById('dust').value = dust;
  document.getElementById('smoke').value = smoke;
  document.getElementById('temp').value = temp;
  document.getElementById('emi').value = emi;
  document.getElementById('obstacles').checked = obstacles;
  document.getElementById('nlos').checked = nlos;
  document.getElementById('multi_led').checked = multiLed;
  document.getElementById('optical_filter').checked = opticalFilter;
  updateSimulation();
}

function colorScale(t) {
  const stops = [
    [0.00, [20, 18, 68]],
    [0.30, [109, 40, 217]],
    [0.55, [219, 39, 119]],
    [0.78, [249, 115, 22]],
    [1.00, [250, 204, 21]]
  ];
  t = Math.max(0, Math.min(1, t));
  for (let i = 0; i < stops.length - 1; i++) {
    const [t0, c0] = stops[i];
    const [t1, c1] = stops[i + 1];
    if (t <= t1) {
      const u = (t - t0) / (t1 - t0);
      return [
        Math.round(c0[0] + u * (c1[0] - c0[0])),
        Math.round(c0[1] + u * (c1[1] - c0[1])),
        Math.round(c0[2] + u * (c1[2] - c0[2]))
      ];
    }
  }
  return [250, 204, 21];
}

function drawHeatmap(data) {
  const canvas = document.getElementById('heatmap');
  const ctx = canvas.getContext('2d');
  const width = canvas.width;
  const height = canvas.height;
  const gridSize = data.grid_size;
  const cellW = width / gridSize;
  const cellH = height / gridSize;

  ctx.clearRect(0, 0, width, height);
  for (let iy = 0; iy < gridSize; iy++) {
    for (let ix = 0; ix < gridSize; ix++) {
      const isObstacle = data.obstacle_mask[iy][ix];
      const py = height - (iy + 1) * cellH;
      const px = ix * cellW;
      if (isObstacle) {
        ctx.fillStyle = '#1e293b';
      } else {
        const snr = data.snr_grid[iy][ix];
        const normalized = (snr - (-5.0)) / (32.0 - (-5.0));
        const [r, g, b] = colorScale(normalized);
        ctx.fillStyle = `rgb(${r},${g},${b})`;
      }
      ctx.fillRect(px, py, Math.ceil(cellW), Math.ceil(cellH));
    }
  }

  if (data.obstacles && data.obstacles.length > 0) {
    ctx.strokeStyle = '#ffffff';
    ctx.lineWidth = 2;
    ctx.fillStyle = '#e2e8f0';
    ctx.font = 'bold 11px sans-serif';
    ctx.textAlign = 'center';
    for (const obs of data.obstacles) {
      const rx = (obs.x_min / 10.0) * width;
      const ry = height - (obs.y_max / 10.0) * height;
      const rw = ((obs.x_max - obs.x_min) / 10.0) * width;
      const rh = ((obs.y_max - obs.y_min) / 10.0) * height;
      ctx.strokeRect(rx, ry, rw, rh);
      ctx.fillText(obs.label, rx + rw / 2, ry + rh / 2 + 4);
    }
  }

  for (const [lx, ly] of data.leds) {
    const cx = (lx / 10.0) * width;
    const cy = height - (ly / 10.0) * height;
    ctx.beginPath();
    ctx.arc(cx, cy, 7, 0, 2 * Math.PI);
    ctx.fillStyle = '#ffffff';
    ctx.fill();
    ctx.lineWidth = 2;
    ctx.strokeStyle = '#0f172a';
    ctx.stroke();
  }
}

function updateSimulation() {
  const dust = document.getElementById('dust').value;
  const smoke = document.getElementById('smoke').value;
  const temp = document.getElementById('temp').value;
  const emi = document.getElementById('emi').value;
  const obstacles = document.getElementById('obstacles').checked ? 1 : 0;
  const nlos = document.getElementById('nlos').checked ? 1 : 0;
  const multiLed = document.getElementById('multi_led').checked ? 1 : 0;
  const opticalFilter = document.getElementById('optical_filter').checked ? 1 : 0;

  document.getElementById('val_dust').textContent = dust;
  document.getElementById('val_smoke').textContent = smoke;
  document.getElementById('val_temp').textContent = temp + ' °C';
  document.getElementById('val_emi').textContent = emi + ' dB';

  clearTimeout(debounceTimer);
  debounceTimer = setTimeout(async () => {
    const query = `dust=${dust}&smoke=${smoke}&temp=${temp}&emi=${emi}&obstacles=${obstacles}&nlos=${nlos}&multi_led=${multiLed}&optical_filter=${opticalFilter}`;
    const response = await fetch('/api/simulate?' + query);
    const data = await response.json();
    latestResult = data;

    document.getElementById('kpi_snr').textContent = data.mean_snr.toFixed(1) + ' dB';
    const covEl = document.getElementById('kpi_coverage');
    covEl.textContent = data.coverage_1e6.toFixed(1) + ' %';
    covEl.style.color = data.coverage_1e6 >= 85 ? '#22c55e' : (data.coverage_1e6 >= 50 ? '#f59e0b' : '#ef4444');

    const berVlcEl = document.getElementById('kpi_ber_vlc');
    berVlcEl.textContent = data.corridor_ber_vlc_str;
    berVlcEl.style.color = data.corridor_ber_vlc <= 1e-6 ? '#22c55e' : '#ef4444';

    const berRfEl = document.getElementById('kpi_ber_rf');
    berRfEl.textContent = data.corridor_ber_rf_str;
    berRfEl.style.color = data.corridor_ber_rf <= 1e-6 ? '#22c55e' : '#ef4444';

    const pctVlc = Math.max(4, Math.min(100, ((data.corridor_snr_vlc + 5) / 35) * 100));
    const pctRf = Math.max(4, Math.min(100, ((data.corridor_snr_rf + 5) / 35) * 100));
    document.getElementById('bar_vlc').style.width = pctVlc + '%';
    document.getElementById('bar_rf').style.width = pctRf + '%';
    document.getElementById('bar_txt_vlc').textContent = `SNR: ${data.corridor_snr_vlc.toFixed(1)} dB`;
    document.getElementById('bar_txt_rf').textContent = `SNR: ${data.corridor_snr_rf.toFixed(1)} dB`;

    document.getElementById('diagnosis_box').innerHTML = data.diagnosis_html;
    drawHeatmap(data);
  }, 40);
}

document.getElementById('heatmap').addEventListener('mousemove', (event) => {
  if (!latestResult) return;
  const rect = event.target.getBoundingClientRect();
  const ux = Math.max(0, Math.min(0.999, (event.clientX - rect.left) / rect.width));
  const uy = Math.max(0, Math.min(0.999, 1.0 - (event.clientY - rect.top) / rect.height));
  const gridSize = latestResult.grid_size;
  const ix = Math.floor(ux * gridSize);
  const iy = Math.floor(uy * gridSize);
  const xMeters = (ux * 10.0).toFixed(2);
  const yMeters = (uy * 10.0).toFixed(2);

  if (latestResult.obstacle_mask[iy][ix]) {
    document.getElementById('probe_box').innerHTML =
      `<strong>Posición (${xMeters} m, ${yMeters} m):</strong> Volumen ocupado por maquinaria pesada (obstáculo opaco).`;
  } else {
    const snr = latestResult.snr_grid[iy][ix].toFixed(2);
    const ber = latestResult.ber_grid[iy][ix].toExponential(2);
    document.getElementById('probe_box').innerHTML =
      `<strong>Posición (${xMeters} m, ${yMeters} m):</strong><br>SNR VLC = <b>${snr} dB</b> &nbsp;|&nbsp; BER = <b>${ber}</b>`;
  }
});

updateSimulation();
</script>
</body>
</html>
"""


class SimulatorRequestHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args) -> None:
        pass  # Suppress per-request console noise during live demos

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/":
            body = HTML_UI.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        if parsed.path == "/api/simulate":
            params = parse_qs(parsed.query)
            dust = float(params.get("dust", ["80"])[0])
            smoke = float(params.get("smoke", ["15"])[0])
            temp = float(params.get("temp", ["45"])[0])
            emi = float(params.get("emi", ["10"])[0])
            enable_obstacles = params.get("obstacles", ["1"])[0] == "1"
            enable_nlos = params.get("nlos", ["1"])[0] == "1"
            multi_led = params.get("multi_led", ["1"])[0] == "1"
            use_filter = params.get("optical_filter", ["0"])[0] == "1"

            led_coords = (
                [(2.5, 2.5, 5.0), (7.5, 2.5, 5.0), (2.5, 7.5, 5.0), (7.5, 7.5, 5.0)]
                if multi_led
                else [(5.0, 5.0, 5.0)]
            )
            led_power_w = 2.5 if multi_led else 10.0

            cfg = VLCPlantConfig(
                led_positions=led_coords,
                nominal_led_power_w=led_power_w,
                dust_mg_m3=dust,
                smoke_mg_m3=smoke,
                temperature_c=temp,
                enable_obstacles=enable_obstacles,
                enable_nlos=enable_nlos,
                background_current_ua=600.0 if use_filter else 5100.0,
                lens_refractive_index=1.72 if use_filter else 1.50,
                optical_filter_gain=0.92 if use_filter else 1.0,
            )

            grid_size = 46
            xs = np.linspace(0.15, 9.85, grid_size)
            ys = np.linspace(0.15, 9.85, grid_size)
            grid_x, grid_y = np.meshgrid(xs, ys)
            res = compute_vlc_channel(grid_x, grid_y, cfg)

            free_area = ~res["obstacle_mask"]
            snr_free = res["snr_db"][free_area]
            ber_free = res["ber"][free_area]
            coverage_1e6 = float(np.mean(ber_free <= 1e-6) * 100.0)

            # Reference receiver position in the operating corridor (3.4 m, 3.4 m)
            corridor_res = compute_vlc_channel(np.array([3.4]), np.array([3.4]), cfg)
            corridor_snr_vlc = float(corridor_res["snr_db"][0])
            corridor_ber_vlc = float(corridor_res["ber"][0])

            rf_dist = float(np.sqrt((3.4 - 5.0) ** 2 + (3.4 - 5.0) ** 2 + (1.0 - 5.0) ** 2))
            rf_res = evaluate_industrial_rf_link(
                rf_dist, emi_level_db=emi, dust_mg_m3=dust, temperature_c=temp
            )
            corridor_snr_rf = float(rf_res["snr_db"])
            corridor_ber_rf = float(rf_res["ber"])

            if corridor_ber_vlc <= 1e-6 and corridor_ber_rf > 1e-6:
                diagnosis_html = (
                    "<b>Conclusión activa:</b> VLC supera claramente a RF porque es inmune "
                    "a la interferencia electromagnética (EMI) de los motores/chancadores."
                )
            elif corridor_ber_vlc > 1e-6 and corridor_ber_rf <= 1e-6:
                diagnosis_html = (
                    "<b>Conclusión activa:</b> La alta turbidez óptica (polvo/humo) degrada VLC; "
                    "se recomienda activar el filtro óptico o conmutar al respaldo híbrido RF."
                )
            elif corridor_ber_vlc <= 1e-6 and corridor_ber_rf <= 1e-6:
                diagnosis_html = (
                    "<b>Conclusión activa:</b> Ambos enlaces operan dentro del estándar industrial "
                    "URLLC (BER ≤ 10⁻⁶). VLC ofrece mayor ancho de banda libre de espectro."
                )
            else:
                diagnosis_html = (
                    "<b>Alerta crítica:</b> Tanto VLC (por turbidez/calor) como RF (por EMI severa) "
                    "superan BER = 10⁻⁶. Activa 'Filtro óptico + Lente' y 'Diversidad 4 LEDs'."
                )

            payload = {
                "grid_size": grid_size,
                "snr_grid": np.round(res["snr_db"], 2).tolist(),
                "ber_grid": res["ber"].tolist(),
                "obstacle_mask": res["obstacle_mask"].tolist(),
                "leds": [[lx, ly] for (lx, ly, _) in led_coords],
                "obstacles": [
                    {
                        "label": obs.label.split()[0],
                        "x_min": obs.x_min,
                        "x_max": obs.x_max,
                        "y_min": obs.y_min,
                        "y_max": obs.y_max,
                    }
                    for obs in (cfg.obstacles if enable_obstacles else [])
                ],
                "mean_snr": float(np.mean(snr_free)),
                "coverage_1e6": coverage_1e6,
                "corridor_snr_vlc": corridor_snr_vlc,
                "corridor_ber_vlc": corridor_ber_vlc,
                "corridor_ber_vlc_str": "< 1e-12" if corridor_ber_vlc < 1e-12 else f"{corridor_ber_vlc:.2e}",
                "corridor_snr_rf": corridor_snr_rf,
                "corridor_ber_rf": corridor_ber_rf,
                "corridor_ber_rf_str": "< 1e-12" if corridor_ber_rf < 1e-12 else f"{corridor_ber_rf:.2e}",
                "diagnosis_html": diagnosis_html,
            }

            raw_json = json.dumps(payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw_json)))
            self.end_headers()
            self.wfile.write(raw_json)
            return

        self.send_error(404)


def main() -> None:
    url = f"http://localhost:{PORT}"
    server = HTTPServer(("127.0.0.1", PORT), SimulatorRequestHandler)
    print(f"Interactive VLC simulator running at: {url}")
    print("Press Ctrl+C to stop the server.")
    if "--no-browser" not in sys.argv:
        try:
            webbrowser.open(url)
        except Exception:
            pass
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nServer stopped.")
        server.server_close()


if __name__ == "__main__":
    main()
