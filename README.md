# spectra-to-temperature

**Retrieving atmospheric temperature profiles and surface temperature from hyperspectral infrared satellite spectra (IASI-like): neural networks vs. optimal estimation, and where each one breaks.**

Infrared sounders such as IASI measure thousands of channels. Turning them into temperature profiles is an inverse problem. Operational centres use **optimal estimation** (physically based and with error bars, but slow) or **neural networks** (fast once trained, but trusted only as far as their training data reach). This project builds a small infrared radiative-transfer model, simulates realistic spectra, and compares the two approaches on accuracy, calibration of their uncertainties and speed, including conditions they were not designed for.

## Forward model (`satret/physics.py`)
- 40 pressure levels (1000 → 5 hPa) and 340 channels from 650 to 1500 cm⁻¹.
- Absorbers: a well-mixed CO₂-like gas (15 µm sounding band peaking at 667 cm⁻¹), water vapour (band above 1250 cm⁻¹ plus a continuum in the 800–1000 cm⁻¹ window) and an ozone-like band at 1040 cm⁻¹.
- Clear-sky radiance = surface emission × transmittance + Σ layer emission × (transmittance difference), converted to brightness temperature. Optional opaque clouds with a given cover fraction and top pressure.
- States: temperature profiles with vertically correlated perturbations around a mid-latitude profile, an air-mass shift near the surface, surface temperature, and water-vapour and ozone amounts.

It reproduces the essential physics (window channels see the surface, the centre of the CO₂ band sees the upper atmosphere, clouds cool the window). It is **not** RTTOV or 4A/OP.

## Retrievals (`satret/retrieval.py`)
- **Optimal estimation** (Rodgers): Gauss–Newton with a climatological prior, finite-difference Jacobians and a posterior covariance.
- **Neural network**: spectra compressed to 60 principal components (as is done for IASI), then an MLP predicting a Gaussian **mean and variance** for every output (heteroscedastic regression). Trained on 60,000 simulations, either clear-sky only or with 50% cloudy scenes.

## Results (`python run_all.py`, ~2 min on CPU, 300 test spectra per condition)

| condition | method | T RMSE troposphere (K) | Ts RMSE (K) | 90% intervals cover (T / Ts) |
|---|---|---|---|---|
| nominal noise 0.3 K | optimal estimation | **0.67** | **0.12** | 0.89 / 0.92 |
| | NN, clear-sky training | 0.68 | **0.12** | 0.89 / 0.97 |
| | NN, trained with clouds | 0.90 | 1.46 | 0.89 / 0.98 |
| degraded noise 1.0 K | optimal estimation | 1.53 | 0.35 | **0.62 / 0.45** |
| | NN, clear-sky training | 1.55 | 0.38 | **0.62 / 0.52** |
| unseen clouds (20–80% cover) | optimal estimation | 5.86 | **11.85** | 0.80 / **0.00** |
| | NN, clear-sky training | 5.86 | **11.84** | 0.79 / **0.00** |
| | **NN, trained with clouds** | **1.62** | **3.70** | 0.88 / 0.82 |

The prior alone (climatology) gives 4.44 K. **Speed:** optimal estimation takes 38 ms per spectrum; the neural network takes **0.006 ms**, about 6,000 times faster.

![RMSE profiles](results/rmse_profiles.png)

**Take-aways**
1. In the conditions it was trained for, the neural network **matches optimal estimation** (0.68 vs 0.67 K in the troposphere, 0.12 K for surface temperature), and its predicted uncertainties are calibrated. It runs thousands of times faster, which is what makes it usable on a full day of IASI data.
2. **Both methods' error bars become wrong when the noise is not what they assume**: with noise three times higher, 90% intervals cover only 45–62% of the truth. Uncertainty has to be re-validated whenever the instrument or its noise model changes.
3. **Unseen clouds are catastrophic for both** (surface temperature off by 12 K, with 0% interval coverage: confidently wrong). Training the network with cloudy scenes cuts the surface-temperature error to 3.7 K and restores coverage, but costs accuracy in clear sky (1.46 K instead of 0.12 K). The practical design is cloud detection first, then a specialised retrieval.
4. The stratosphere stays hard for both (about 2.2 K) because few channels are sensitive there. That is a property of the measurement, not of the method.

## Limitations / next steps
- Simplified radiative transfer and synthetic atmospheres. Next: real IASI L1C spectra with ERA5 or radiosonde collocations, and RTTOV as the forward model.
- Add a cloud-detection classifier, a mixture-of-experts retrieval (clear / cloudy), averaging kernels for the network, and comparison with operational products.

## Run
```bash
pip install -e .
pytest -q          # 5 tests
python run_all.py  # writes results/
```
