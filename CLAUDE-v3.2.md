---
tags: [pignn, flunex, claude-code, prompt, demo]
created: 2026-11-02
version: 3.2 (addendum: wow demo on a real map)
---

# Addendum v3.2 สำหรับ Claude Code: Demo แผนที่จริง + ให้กรรมการทำท่อรั่วเอง

**วิธีใช้:** บันทึกเนื้อหาใต้เส้นขีดเป็น `CLAUDE-v3.2.md` ข้างไฟล์ v2, v3, v3.1 แล้วสั่ง: `อ่าน CLAUDE.md, CLAUDE-v3.md, CLAUDE-v3.1.md, CLAUDE-v3.2.md ถ้าขัดกันให้ยึดไฟล์ที่ใหม่กว่า ทำ demo ตาม v3.2 หลังจากงาน P0 ใน v3.1 เสร็จ`

**ก่อนเริ่ม เตรียมคำตอบให้ Claude Code 3 ข้อ:**
1. ย่านที่จะใช้ทำแผนที่ (ชื่อสถานที่ หรือพิกัดกลาง ขนาดประมาณ 1×1 กม.) เช่น ย่านโรงเรียน
2. อนุญาตให้ดาวน์โหลดข้อมูลถนน/อาคารจาก OpenStreetMap ของย่านนั้นไหม (ขนาดเล็ก)
3. จะแสดงชื่อโรงเรียน/ชื่อย่านบนจอหรือไม่

---

# Addendum v3.2 for Claude Code: the Flunex demo

This addendum overrides earlier files where they disagree, and replaces "Stage 6 dashboard" in v3 and the dashboard section of v3.1 as the **final demo** (11 Dec 2026). Keep the simple Streamlit dashboard as an internal tool if it already exists. All ground rules from `CLAUDE.md` section 2 still hold: never invent numbers, verify library behaviour, ask before downloads, stage by stage. Talk to me in Thai, code in English.

**Do not start this before the P0 work in v3.1 (10-node generator, pipe-level model, baselines, results table) is done**, except the map and network preparation in Stage D1, which you may do in parallel.

## 0. The idea in one sentence

A judge taps any pipe on a glowing 3D map of a real neighbourhood to cause a hidden leak; the screen shows the AI "thinking" along the pipes, then drops a pin, then reveals the judge's leak and the error in meters; a stress test runs 100 random leaks live to prove it was not luck.

## 1. Non-negotiable honesty rules for the demo

1. Every number on screen comes from the model or the simulator **at that moment**, or from `outputs/results.json`. No typed-in numbers anywhere in the frontend. Add a test that greps the frontend for hard-coded metric values.
2. Permanent on-screen labels:
   - "Illustrative pipe network laid on real streets. Not the water utility's pipes. Simulated data (EPANET/WNTR)."
   - "© OpenStreetMap contributors" (required by the OSM licence).
3. No logos or names of any real water utility.
4. Visualisations of the AI's internals must show real model quantities (section 5, scene 3). If something is only decorative, do not present it as the AI.
5. The stress test uses held-out test scenarios or freshly generated ones, never training scenarios, and its numbers must agree with `results.json` within the seed spread; show both.

## 2. Architecture

- **Backend:** local FastAPI server (`app/server.py`), no external calls at runtime. It loads the trained model, the scenario bank and the network, and exposes:
  - `GET /network` → nodes, pipes (with street geometry), sensors, buildings, metadata.
  - `POST /leak` `{pipe_id, hole_mm, mode: "burst"|"gradual", time_of_day}` → simulated sensor readings (from the precomputed bank, or a live WNTR run if fast enough; measure and report latency).
  - `POST /predict` `{readings, sensor_mask, noise_level}` → probabilities per pipe, top-k, per-layer quantities for the "thinking" animation (section 5), physics residuals, predicted leak size.
  - `POST /stress` `{n, seed, sensor_mask, noise_level}` → per-trial predictions and aggregate metrics (top-1, top-3, mean and median error in meters, within 100 m / 250 m share).
  - `GET /replay` → the 10-node month from the friend's file (v3.1) with model alarms and rankings precomputed.
- **Frontend:** a static web app (Vite + TypeScript, or plain JavaScript if simpler) using **deck.gl** for the map. All libraries are bundled locally at build time; **no CDN or tile server at runtime**.
- **Basemap without tiles (default):** draw streets (thin grey lines) and buildings (extruded polygons, height from OSM `building:levels` x 3 m, else a default) from OSM data saved as GeoJSON. This gives a dark 3D city with no internet. Map tiles (PMTiles) are optional, only if I approve the download.
- One command starts everything: `scripts/demo.sh` (or `.bat` on Windows), opens the browser in full screen.

## 3. Stage D1: map and the "Flunex City" network

- Ask me for the area first (see the header). Do not guess a location.
- With my approval, download the street graph and building footprints of that area once with `osmnx` and save them to `data/map/` (GeoJSON). Record the date and the OSM attribution in `docs/sources.yaml`.
- Build an illustrative pipe network along the streets: simplify the street graph to about 30–60 junctions (merge short segments, keep a connected graph with some loops), pipes follow street geometry, pipe length = real street length. Diameters by street class (main roads larger), Hazen-Williams C = 130 by default. One reservoir or tank at the network edge. Base demand per junction proportional to the number of buildings closest to it (state that this is a proxy). Elevation: flat unless I approve a DEM download; say which.
- Write it as an EPANET `.inp` via WNTR, check it solves for a normal day with sensible pressures (report the range), and place sensors (k-center on the pipe graph; configurable count, default 6 pressure + 1 inflow flow sensor at the source).
- Then run the **same** scenario generator and training pipeline from v3.1 on this network (pipe-level labels, 3 seeds, baselines, PIGNN) and add the results to `results.json` with `network: "city"`. The demo uses this model. Report its results honestly before building the visuals around it.

## 4. Visual design

- Dark theme, deep navy background, streets in faint grey, buildings in dark slate extruded in 3D with a slow camera orbit on idle.
- Pipes as glowing cyan lines; **animated water particles** along each pipe (deck.gl TripsLayer), speed and density proportional to the simulated flow, direction from the sign of the flow.
- Sensors as small pulsing rings; a sensor whose reading moves beyond its noise band turns amber.
- Leak probability: pipe colour and width ramp (cyan → amber → red), plus a soft glow.
- Top bar: system inflow, average pressure, status, model name and version, data label.
- Typography large enough to read from the back of a room (minimum 24 px at 1080p). Works at 1920×1080 and on a laptop screen.

## 5. The demo scenes (presenter keys 1–6, also clickable)

1. **Normal city.** Flowing water, live inflow and pressure from the normal simulation at the chosen time of day.
2. **Judge makes a leak.** A tablet or the same screen in "judge mode": the judge taps a pipe and sets the hole size. The choice is **hidden** on the main view (store it server-side). Only sensor colours change. Optional "human guess": the audience or judge taps where they think the leak is, saved for the reveal.
3. **Watch the AI think.** Animate the real message passing, one step per layer:
   - Show the **reach of information**: after layer k, highlight the nodes and pipes within k hops of any sensor that has a signal (this is exactly the receptive field, so it is true).
   - Show the **evolving belief**: train auxiliary leak heads on intermediate layers (deep supervision, small extra loss, logged and reported) and display their probabilities layer by layer, so the heatmap narrows as layers progress. If auxiliary heads hurt the final accuracy, report it and fall back to showing reach only.
   - A small "Physics check" meter: the mass-balance and head-loss residuals of the model's predicted state, normalised, turning green when consistent. It is a real number from `/predict`.
4. **Reveal.** Drop the AI pin on the top-1 pipe with the top-3 list and probabilities, then reveal the judge's pipe. Show the error in meters along the pipes, the human guess error if one was made, and a **search-area comparison**: total pipe length of the network versus the total length of the top-3 pipes ("from X km to check, to Y m"), both computed from the network. Optionally draw the walking route along streets from a depot to the top-1 pipe.
5. **Not luck: stress test.** One button runs `/stress` with n = 100 (configurable): pins rain across the map (green = top-3 hit, red = miss), counters climb live (top-1, top-3, median error), and the final numbers sit next to the `results.json` numbers for comparison. Toggles: switch a sensor off, add noise; the stress test re-runs and shows how accuracy changes.
6. **Honest failures.** A gallery of the worst cases from the test set with one-line reasons computed from data (for example distance to the nearest sensor, leak size), so we can talk about limits openly.

**Extra tab: one month in 60 seconds (replay).** Using the 10-node file from v3.1, drawn in the same visual style (schematic, not on the city map): day and night shading, the demand rhythm in the inflow chart, gradual leaks creeping in, the model's first alarm marked, a counter of water lost (from `Leak_Flow_cmh`, about 667 m3 total; recompute it), and "if detected 6 / 12 / 24 hours earlier, X m3 less lost", computed from the file. Label: "Simulated replay, 3 events."

**People impact overlay (optional, labelled estimate):** when a leak is active, buildings near junctions whose pressure drops more than the configured threshold glow; show "about N buildings affected (estimate from simulation and OSM footprints)". The threshold is a placeholder in `configs/impact.yaml` and must be shown as such until I give a source. Never show people counts or money.

## 6. Robustness for the live event

- Everything offline; test with Wi-Fi turned off.
- Precompute the scenario bank for every pipe x several hole sizes x a few times of day so a judge's tap responds in under 1 second; measure and report.
- A "safe mode" key that loads a known good scenario if something goes wrong.
- Record fallback videos with Playwright (headless) of scenes 2→5 and of the replay tab, 1080p, MP4 and a short GIF, saved to `docs/figures/demo/`. Also a 20–30 second clip of scenes 2→4 for the 14 Nov pitch; if the city model is not trained by then, record it on the 10-node model and label the clip "prototype UI".
- `docs/demo_script.md` in Thai: who clicks what, what to say in each scene, timing for a 2-minute demo, and answers to likely judge questions (Is the network real? Is the data real? How do you know it is not luck? What happens with a sensor failure?).

## 7. Tests and acceptance

- API tests for every endpoint (schema, latency budget, deterministic with a seed).
- Frontend smoke test with Playwright headless: loads, runs scenes 1–5 automatically, saves screenshots to `docs/figures/demo/`, no console errors.
- Grep test: no hard-coded metric numbers in the frontend.
- Stress-test numbers within the seed spread of `results.json` for the same network and sensor set.
- The offline check passes (no network requests during a full run; log them with Playwright).
- Acceptance: one command starts the demo on a laptop; the full scene sequence runs without a click failing; fallback videos exist.

## 8. Order of work and timing

1. D1 map and city network (can run in parallel with v3.1 P0).
2. Train and evaluate on the city network; report results to me before building visuals.
3. Backend endpoints, then the map with flowing water, then scenes 2 → 4, then 5 → 6, then the replay tab.
4. Fallback videos and the Thai demo script.
5. Target: scenes 1–5 working by about 5 Dec, leaving time to rehearse before 11 Dec.

## 9. Report to me (Thai)

After each step: what works, screenshots, latency, the city-network results from `results.json`, anything faked or approximate (there should be none on screen; list approximations such as demand proxy and flat elevation), and what you need from me.
