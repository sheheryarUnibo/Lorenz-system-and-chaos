# Numerical Analysis of the Lorenz System and the Emergence of Chaos

$$\dot x=\sigma(y-x),\qquad \dot y=x(\rho-z)-y,\qquad \dot z=xy-\beta z$$

Classic parameters: σ = 10, β = 8/3, ρ = 28 (ρ is varied in the bifurcation study).

## Run it

```bash
pip install numpy matplotlib        # ffmpeg is needed only for the animation
python make_figures.py              # ~1–2 min, writes everything to ./figures
python make_figures.py --no-anim    # skip the mp4
```

| File | Contents |
|---|---|
| `lorenz.py` | Vector field, Jacobian, fixed points, vectorised RK4, Lyapunov spectrum (QR), Kaplan–Yorke dimension, separation test, z-maxima |
| `make_figures.py` | Generates all figures and the animation |

Everything is vectorised over a leading axis. One `integrate` call evolves 1500 values of ρ at once, or a cloud of 3000 initial conditions.

## Results (from this code)

| Quantity | Value | Reference |
|---|---|---|
| λ₁ | **+0.904** | 0.9056 |
| λ₂ | **+0.001** (→ 0, the flow direction) | 0 |
| λ₃ | **−14.571** | −14.572 |
| Σλ | **−13.667** = −(σ+1+β) exactly | volume contraction |
| Kaplan–Yorke dimension | **2.062** | 2.06 |
| λ from separation fit (Fig. 2) | 0.92 | — |
| Predictability horizon for δ₀ = 10⁻⁸ | ln(1/δ₀)/λ₁ ≈ 20 time units | — |
| Hopf point ρ_H = σ(σ+β+3)/(σ−β−1) | 24.74 | analytic |

## Figures and what they show

1. **`01_attractor.png`: strange attractor.** This is the 3-D trajectory, coloured by phase-space speed, with its three 2-D projections. The orange dots are the fixed points O and C±. The trajectory orbits C± but never settles on them, because at ρ = 28 they are unstable.
2. **`02_butterfly_effect.png`: sensitivity to initial conditions.** Two trajectories start 10⁻⁸ apart on the attractor. They stay identical to the eye until t ≈ 20 and then decorrelate completely. On a log scale |δ(t)| grows exponentially, and the fitted slope ≈ λ₁. It saturates at the size of the attractor.
3. **`03_lyapunov_spectrum.png`: Lyapunov exponents.** These are the running estimates from the Benettin/Shimada–Nagashima method: integrate the variational equation δẋ = J δx and re-orthonormalise with QR every 0.1 time units. The sign pattern (+, 0, −) is the signature of a chaotic flow. The sum check confirms the numerics.
4. **`04_fixed_point_stability.png`: linear stability.** Max Re(eigenvalue) of the Jacobian against ρ, with these events:
   - ρ = 1: pitchfork bifurcation. O becomes unstable and C± are born.
   - ρ ≈ 13.93: homoclinic explosion, which produces transient chaos.
   - ρ ≈ 24.06: a chaotic attractor exists.
   - ρ_H ≈ 24.74: subcritical Hopf bifurcation, where C± lose stability.
   - 24.06 < ρ < 24.74: bistability (the stable fixed points coexist with chaos).
5. **`05_bifurcation_diagram.png`: route to chaos.** The top panel plots the local maxima of z(t) against ρ ∈ [1, 250]. The bottom panel plots λ₁(ρ), so chaos (λ₁ > 0) and periodic windows (λ₁ = 0) can be read off directly. The figure shows periodic windows near ρ ≈ 99.5 and 145–166 (a period-doubling cascade back into chaos), and a single stable periodic orbit for ρ > 214.
6. **`06_lorenz_map.png`: Lorenz return map.** This is Lorenz's own 1963 construction: plot z_{n+1} against z_n for successive maxima. The flow collapses to a 1-D cusp-shaped map with |slope| > 1. So every periodic orbit is unstable, and the dynamics is effectively a 1-D chaotic map.
7. **`07_ensemble_spreading.mp4`: the butterfly effect in phase space.** 3000 initial conditions start inside a ball of radius 10⁻⁵. The ball is stretched into a filament and folded, and by t ≈ 25 it covers the whole attractor. This stretching and folding is the mechanism behind chaos, and the attractor's natural measure emerges from it. That last point ties back to the ergodic theme: time averages equal ensemble averages over the attractor.

## Numerical notes

- **Integrator.** Fixed-step RK4 with dt = 0.005–0.01. Errors grow at rate λ₁, so any single long trajectory is only "shadowed" by a true one. Statistical quantities (λᵢ, D_KY, the map) are robust to dt, but individual trajectories past t ≈ 30 are not.
- **Starting point for the separation test.** Fig. 2 starts on the attractor, after a transient of 30. If you start from (1,1,1), there is an initial phase spiralling near C− where δ barely grows, and that biases the fitted slope.
- **Bifurcation diagram.** Each ρ has 60 time units of transient and then 60 of sampling. Points very near window edges may still be transient.

## Possible extensions

- Compute the correlation dimension (Grassberger–Procaccia) and compare it with D_KY ≈ 2.06.
- Find the finite-time Lyapunov exponent (FTLE) distribution: how λ fluctuates along the attractor.
- Test ergodicity numerically: compare ⟨z⟩ as a time average with ⟨z⟩ as an ensemble average over the Fig. 7 cloud.
- Vary σ and β, or compare with the Rössler system.
- Check the integrator against `scipy.integrate.solve_ivp(method="DOP853")` with a strict tolerance.
