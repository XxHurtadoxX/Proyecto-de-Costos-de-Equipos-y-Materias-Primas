# Literatura consultada

Trabajos revisados para contrastar y buscar mejoras a los modelos de pronóstico
de las materias primas. Los PDF no se versionan por derechos de autor; abajo
quedan las referencias para consultarlos en sus fuentes.

De estos trabajos se implementaron y evaluaron dos líneas (análisis espectral
singular y volatilidad condicional GARCH) bajo el mismo backtest del proyecto;
los resultados están en `notebooks/experiments/run_literatura.py` y en la sección
correspondiente del cuaderno `02_seleccion_modelo_pronostico.ipynb`.

1. Ahmar, A. S., Alfairus, M. Q., & Nursyabani, N. (2025). *Sustainable energy
   risk management: An integrated exponential smoothing and ARCH-GARCH framework
   for probabilistic forecasting.* (Brent crude, mensual). — volatilidad condicional.
2. Orge Pinheiro, C. A., & de Senna, V. (2016). *Price Forecasting Through
   Multivariate Spectral Analysis: Evidence for Commodities of BM&FBovespa.*
   Brazilian Business Review, 13(5), 129–157. — análisis espectral multivariado.
3. *Hybrid forecasting with Singular Spectrum Analysis for corn, soybean and
   sugar spot prices in Brazil.* Production, 33, e20220025 (2023). — SSA híbrido.
4. Bantsi, K., & Makatjane, K. (2026). *Extreme energy prices forecasting:
   alpha-recurrent neural network with generalised Pareto distribution.*
   S. Afr. J. Sci., 122(3/4). — colas extremas (EVT).
5. *Electricity price forecasting in the Iberian market* (MIBEL): causal
   forecasting con cuantificación de incertidumbre. — intervalos y no estacionariedad.
6. *Monte Carlo simulation with a mean-reverting process for electricity price
   forecasting.* — reversión a la media y picos de precio.
7. Bank of Canada (2006). *Forecasting Commodity Prices: GARCH, Jumps, and Mean
   Reversion.* Working Paper 06-14. — comparación de modelos competidores.
