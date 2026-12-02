# 2-D Ising Model Simulation (Metropolis Monte Carlo)

A Python simulation of the 2-D Ising model on a square lattice with periodic boundary conditions, using the Metropolis Monte Carlo algorithm. The core loops are compiled with Numba, which makes the simulation far faster than pure Python. The program computes the magnetization as a function of temperature near the Curie temperature, then fits a power law to estimate the critical exponent β.

## Background

The Ising model describes a grid of spins (±1) where neighboring spins interact. Below the critical (Curie) temperature the system is magnetized; above it, the magnetization vanishes. Close to the transition, the magnetization follows a power law:

```
M ∝ (1 − T/T_c)^β
```

For the 2-D Ising model the exact values are β = 1/8 = 0.125 and T_c ≈ 2.269 (in units of J/k_B). This project estimates β from simulated data and compares it with that value.

## How it works

1. **Lattice:** an N × N grid of spins with periodic boundary conditions (the edges wrap around). The simulation starts with all spins up ("cold start") at the first temperature.
2. **Energy:** the local energy of a spin is computed from its four nearest neighbors. Corners, edges and interior sites are handled explicitly so that the boundaries wrap correctly.
3. **Metropolis algorithm:** at each step a random spin is chosen and flipped. The flip is always accepted if it lowers the energy; otherwise it is accepted with probability `exp(-ΔE / T)`.
4. **Temperature sweep:** the temperature is stepped over a range near T_c. The final spin configuration at each temperature is used as the starting point for the next one.
5. **Magnetization:** the absolute magnetization per spin, |Σs| / N², is measured after the iterations at each temperature.
6. **Curve fitting:** the points below T_c are fitted to `M = a · t^b`, where `t = (T_c − T) / T_c`, in two ways:
   - SciPy's `curve_fit` (built-in nonlinear least squares)
   - a custom random-search least-squares fit written from scratch, for comparison

## Default parameters

| Parameter | Value |
|---|---|
| Lattice size N | 100 × 100 |
| Iterations per temperature | 10⁷ single-spin updates |
| Magnetic field B | 0 |
| Temperature range | 2.2 to 2.269 |
| Temperature points | 40 |
| T_c used for the fit | 2.265 |

Units are chosen so that J = k_B = 1. All parameters can be changed at the bottom of the script.

## Requirements

- Python 3
- NumPy
- Numba
- SciPy
- Matplotlib

```bash
pip install numpy numba scipy matplotlib
```

## Usage

```bash
python ising_model.py
```

The first run includes Numba compilation time. Progress is printed as the index of the current temperature point, and the total runtime is printed at the end.

## Output

The script prints the fitted exponent and amplitude from both methods:

```
My regression exponent coefficient - ...
My regression amplitude coefficient - ...
Built in regression exponent coefficient - ...
Built in regression amplitude coefficient - ...
```

It also saves and displays a plot of the simulated magnetization (blue points) with the fitted curve (red line):

![Magnetization with fitted curve](magnetization_fit.png)

## Code structure

| Function | Purpose |
|---|---|
| `magnetization_and_temperature_values` | Runs the full temperature sweep |
| `temperature_run` / `monte_carlo_run` | Run the Metropolis iterations at one temperature |
| `monte_carlo_it` | One Metropolis step (propose, accept or reject) |
| `energy`, `corners`, `sides`, `corners_energy`, `sides_energy` | Local energy of a spin with periodic boundaries |
| `energy_diff` | Boltzmann factor used in the acceptance rule |
| `mag` | Absolute magnetization per spin |
| `power_law` | Fit function `a · x^b` |
| `nonlinear_ls_fitting` / `error` | Custom random-search least-squares fit |

Two helper functions (`random_grid` and `plotter`) are kept in the file but are not used in the main run.

## Limitations

- Each temperature is simulated once, so there are no error bars.
- A finite lattice (N = 100) and a finite number of steps affect the estimate, especially close to T_c, where the single-spin Metropolis algorithm converges slowly (critical slowing down).
- The power law is only valid near the Curie temperature, so the result depends on the temperature window chosen for the fit.
- The custom fitting routine is a simple random search and is meant as a learning exercise, not a replacement for `curve_fit`.

## Possible improvements

- Average over several independent runs and add error bars
- Try a cluster algorithm (Wolff) to reduce critical slowing down
- Study finite-size effects by varying N
- Measure other quantities, such as energy, susceptibility and heat capacity

## Context

Written as part of my physics studies at Free University of Tbilisi, and the starting point for my ongoing project on modeling magnetic materials.
