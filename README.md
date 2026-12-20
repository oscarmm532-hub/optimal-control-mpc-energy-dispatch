# Model Predictive Control (MPC) Microgrid Energy Dispatch

A receding-horizon optimal control console built with **Python**, **NumPy**, **SciPy**, **Pandas**, **Matplotlib**, and **Streamlit** that optimizes battery charge/discharge schedules for a solar-equipped microgrid under **dynamic Time-of-Use tariffs**, **forecast uncertainty**, and **peak-shaving penalties**, benchmarked against a reactive greedy baseline.

🚀 **Live Demo:** [Try the MPC Microgrid Dispatch Console Here](https://oscar-mpc-dispatch.streamlit.app/)

## Modular Receding-Horizon MPC Architecture
```mermaid
flowchart LR
    A["Microgrid Profiles<br/>Load, Solar PV & ToU Tariffs"] --> B["Forecast Window (H)<br/>Growing Uncertainty Noise"]
    B --> C["SLSQP Optimizer<br/>Cost, Peak Penalty & Terminal Value"]
    C --> D["SoC & Power Constraints<br/>Execute First Action Only"]
    D --> E["Closed-Loop Benchmarking<br/>MPC vs. Greedy & No-Battery"]
```

## Project Structure
* `src/microgrid_simulator.py` — Generates multi-day hourly industrial/commercial demand curves, solar PV generation with daily cloud attenuation, and dynamic Time-of-Use (off-peak, mid-peak, peak) electricity tariffs.
* `src/mpc_controller.py` — Implements a receding-horizon **Model Predictive Control (MPC)** optimizer via `scipy.optimize.minimize` (SLSQP) with separated charge/discharge variables, linear State of Charge (SoC) inequality constraints, peak-import quadratic penalty, terminal SoC valuation, and a reactive greedy baseline.
* `app.py` — Interactive Streamlit workstation with controls for battery capacity, inverter power, prediction horizon, round-trip efficiency, and peak tariff, visualizing grid imports, SoC trajectories, cumulative cost savings, and hourly dispatch schedules.
* `requirements.txt` — Project dependencies.

## Key Technical Highlights
* **Receding-Horizon Optimal Control:** Solves a constrained finite-horizon optimization at every hour, applies only the first control action against actual realized load, and re-plans with updated forecasts.
* **Tariff Arbitrage & Peak Shaving:** Pre-charges the battery during low-tariff or solar-surplus windows and discharges strategically during peak pricing to cut both total electricity cost and maximum grid draw.
* **Strict Physical Feasibility:** Enforces inverter power caps, charge/discharge efficiency losses, and SoC bounds (`10%–95%`) on both the planner and real-time plant update.

<img width="935" height="335" alt="image" src="https://github.com/user-attachments/assets/fe35e18f-91ae-4a83-8a1c-7d81c95e0240" />
