# CSPC - Computer Science for Physics and Chemistry
My coursework repository. Each practical is under PW<n>/Lab <X>/.
## Setup
Create the environment for a given lab:
conda env create -f PW<n>/Lab\ <X>/environment.yml
conda activate cspc
---
## PW1 - Lab A: Reproducible Foundations
**What I built:**
- Added pytests to the negative decay rate, checked the agreement with the analytical decay law, provided a speed test to compare the NumPy to pure python.
**Speed comparison (loop vs NumPy):**
- loop : 3.4312 s
- numpy : 0.0003 s
- speed-up: 12047.46x faster
**Tests:** all passing? yes
**Conclusion:**
- The lesson learned out of testing the simulation - the average of any random process will eventually follow the predictable pattern, as for the technical part, I learned that the vectorization makes the calculations much faster and how the simulations can be tested by averaging different seed's (random) values.
## PW1 - Lab B: Data, Plotting, and Automation
**What I built:**
- Completed `plot.py`: it reads `decay_observed.csv` with `np.loadtxt` into `t` and `observed`, takes `N0` as the first observed count (5000), builds the analytical law `N0*exp(-0.3*t)`, and draws a 1x2 subplot with shared x and y axes (observed points on the left, analytical curve on the right), saved as `figure.png`.
- Wrote a `Snakefile` with a single `plot` rule (input `decay_observed.csv`, output `figure.png`, shell `python plot.py`).

**What the data showed:**
- 40 measurements from t = 0 to t = 19.5 s, the count falling from 5000 down to 17 - a fast drop at the start that flattens into a long tail, exactly the shape of exponential decay. With lambda = 0.3 the half-life is ln(2)/0.3 = 2.31 s, and the data does roughly halve over each such interval.

**Observed vs analytical:**
- The two panels match. On the same scale the scattered points sit on top of the smooth curve; the average relative deviation is about 6%, with the biggest relative gaps in the tail where the counts are small (e.g. 21 observed vs 16.7 predicted at t = 19) - that is counting noise, not a different law.

**Snakemake:**
- The pipeline rebuilds `figure.png` from `decay_observed.csv` by running `plot.py`, and because it compares timestamps it reruns only when the input (or the script) is newer than the figure - deleting `figure.png` made it rebuild, running it again with nothing changed did no work at all.

**Conclusion:**
- The observed decay follows the analytical law `N0*exp(-lambda*t)` well, with the only visible disagreement coming from the random noise in the low counts at late times. Automating the figure with Snakemake means the result can never silently go stale behind the data.

## PW2 - Lab A: Motion from Tracking Data
**What I built:**
- Completed `analysis.py`: it reads `freefall.csv` (81 samples, t = 0 to 7.9 s, height falling 500.0 m -> 194.6 m), differentiates the position once with `np.gradient` for velocity and again for acceleration, prints the mean and standard deviation of the acceleration, then integrates the noisy acceleration back with `cumulative_trapezoid` to recover velocity and position.
- Produced `motion.png`: three stacked panels sharing the time axis (position, velocity, acceleration) with a dashed reference line at -9.81 on the acceleration panel.
- Bonus: read `trajectory.csv`, plotted x(t), y(t) and the path, and computed the speed `sqrt(vx^2 + vy^2)` and the acceleration magnitude from `np.gradient` on each coordinate (`trajectory.png`, `velAcc.png`).

**Measured acceleration:**
- Mean acceleration: -8.580 m/s^2
- Standard deviation: 28.716 m/s^2 (individual values swing between about -73 and +55)
- The mean is in the right place for free fall - with a spread that large the uncertainty on the mean is about +/-3.2 m/s^2, so -8.58 and the true -9.81 are the same number as far as this data can tell.

**Why the acceleration is so noisy:**
- A derivative is a difference between nearby measurements divided by a small time step, so the sub-metre measurement noise in the position gets divided by 0.1 s twice over - two derivatives amplify it by roughly 1/dt^2, which is why the smooth-looking position (noise ~0.4 m) turns into a velocity that is already visibly rough and an acceleration whose scatter is several times larger than the signal itself.

**What integrating back showed:**
- Integrating the very noisy acceleration twice gave a position within **0.785 m** of the original measurements (largest difference over the whole 7.9 s), i.e. about 0.3% of the 306 m fallen. Because integration is a running sum, the random ups and downs cancel against each other instead of piling up.

**Bonus (2D trajectory):**
- The tracked path is a clean figure-eight (x completes one period in 20 s, y two), and the speed computed from the noisy coordinates stays in a bounded band - the first derivative is rough but still clearly readable, unlike the second.

**Conclusion:**
- Differentiation amplifies noise and integration suppresses it: the same dataset gave an acceleration too noisy to read point by point, yet integrating that same noisy acceleration reproduced the original trajectory to under a metre. The practical lesson is to trust averaged or integrated quantities from measured data, and to be sceptical of anything obtained by differentiating twice.

## PW2 - Lab B: Optimization in Chemistry
**What I built:**
- `warmup.py`: the same minimum found three ways - gradient descent written by hand, `scipy.optimize.newton` on the derivative, and `minimize(..., method="SLSQP")` - first on the easy `f(x) = (x-3)^2 + 1`, then on the bumpy `g(x) = x^4 - 3x^2 + x + 5`.
- `kinetics.py`: fits the rate constant of a first-order reaction by minimising the squared error between the data and `C0*exp(-k*t)` (`kinetics.png`).
- `equilibrium.py`: finds the equilibrium extent of H2 + I2 <-> 2HI two ways, by root-finding and by minimising the squared imbalance (`equilibrium.png`).
- `titration.py` (bonus): finds the equivalence point of a titration as the volume where the pH curve is steepest (`titration.png`).

**Part 2 - comparing the three methods:**
- Easy function: all three land on x = 3.000000. Nothing to separate them.
- Hard function, starting from x0 = 0: gradient descent -> x = -1.301, SLSQP -> x = -1.301, but Newton -> x = 0.170 with g'' = -5.65, so it found a **maximum**, not a minimum.
- Hard function, starting from x0 = 2: gradient descent and Newton both -> x = 1.131 (g'' = 9.35, a real minimum, but only a local one, g = 3.93), while SLSQP wandered off to x = -1.301, the global minimum (g = 1.49).
- So: the methods agree when the function is simple, and disagree as soon as it is not. The starting point decides which valley you end up in, and Newton only knows how to find a flat spot - it cannot tell a minimum from a maximum, which is why checking the sign of g'' matters.

**Part 3 - fitted rate constant:**
- k = 0.262 (expected ~0.25), with C0 = 104.08 taken from the first measurement. The fitted curve runs right through the 40 data points.

**Part 4 - equilibrium (K = 15.6):**
- Newton: x = 0.663848; SLSQP: x = 0.663847. The two agree to six decimals, so the answer is not an artefact of one method.
- Equilibrium amounts: H2 = 0.34 mol, I2 = 0.34 mol, HI = 1.33 mol - most of the starting material has reacted, as a large K says it should.

**Part 5 (bonus) - titration:**
- Equivalence point at **50.00 mL**, where the pH jumps through 7 and the slope spikes to about 4 pH units per mL. Away from that point the slope is almost flat, so the peak is easy to pick out.

**Conclusion:**
- Optimisation turned out to be the same tool for three different chemistry questions: fitting a curve, solving an equilibrium, and locating a feature on a curve. The real lesson was from Part 2 - an optimiser always returns *an* answer, and it is up to me to check that the answer is a minimum, and that it is the one I wanted.

## PW3 - Session 1: Data and Distributions
*(Session 2 not done yet.)*

**What I built:**
- `kidney.py`: loads `heart.csv` with pandas, pulls out the four continuous columns (`age`, `chol`, `trestbps`, `thalach`), draws a 2x2 histogram figure (`distrib.png`) and a 2x2 Q-Q plot figure (`Q-Qplot.png`), and runs a Shapiro-Wilk test on each variable.
- Data: the Cleveland heart-disease dataset (Kaggle / UCI), 303 patients, 14 columns.

**The shape of each variable (`distrib.png`):**
- **Age** - spread from 29 to 77, piled up in the mid-50s, roughly symmetric with a slight lean toward older patients. The most normal-looking of the four.
- **Cholesterol** - centred around 247 mg/dl but with a clear tail to the right: a handful of patients above 400 and one extreme value at 564 mg/dl that sits far away from everyone else.
- **Resting blood pressure** - centred around 132 mm Hg, spiky rather than smooth because readings get written down as round numbers (120, 130, 140), with a thinner tail up to 200.
- **Max heart rate** - centred around 150 bpm, slightly stretched to the *left*: most patients reach a high rate, a few only get to 70-100.

**Are they normal? (Shapiro-Wilk + `Q-Qplot.png`):**

| Variable | W | p | Q-Q fit (r) | Verdict |
|---|---|---|---|---|
| Age | 0.9865 | 6.1e-03 | 0.9938 | normality rejected |
| Cholesterol | 0.9473 | 5.9e-09 | 0.9709 | normality rejected |
| Resting BP | 0.9665 | 1.8e-06 | 0.9829 | normality rejected |
| Max heart rate | 0.9765 | 7.0e-05 | 0.9884 | normality rejected |

**What I actually take from this:**
- By the strict rule (`if p < 0.05: not normal`) all four fail, so for Session 2 I will use the non-parametric **Mann-Whitney U** test (`stats.mannwhitneyu`) when comparing groups such as healthy vs heart-disease patients. That choice is valid, safe, and consistent across all four variables.
- But the nuance matters: Shapiro-Wilk rejects normality for all four partly because the sample is large (N = 303), and with that many points even a tiny departure becomes "significant". The Q-Q plots tell a more useful story - **Age** is practically normal (W = 0.9865, r = 0.9938; its points sit on the line almost end to end), whereas **Cholesterol** is genuinely right-skewed with an extreme outlier above 550 mg/dl pulling the top of the plot off the line. Blood pressure and max heart rate sit in between, bending only at the ends.
- Reading the p-value alone would have put those four variables in the same box. Looking at the plots as well is what separates good data analysis from blindly reading p-values.

**Conclusion:**
- pandas made loading and slicing the data trivial; the work was in the judgement, not the code. The main thing I learned is that a normality test answers a narrower question than "is this variable normal enough to use" - the test says no for all four, but only cholesterol really looks non-normal when you plot it.

## PW4 - Session A: Concrete Strength (Supervised Learning)
**What I built:**
- `fetch_concrete.py` saves `data/concrete.csv` (UCI Concrete Compressive Strength, Yeh 1998) so `sessionA.py` never needs the internet. Inputs: seven ingredients in kg/m^3 (`cement`, `slag`, `ash`, `water`, `superplastic`, `coarse_agg`, `fine_agg`) plus `age` in days; target `strength` in MPa.
- **Cleaning:** 25 duplicates, 0 missing, 1030 -> 1005 rows. A duplicate hurts once you split: the shuffle can send the two copies to opposite sides, so the model trains on a row and is then scored on it. `coarse_agg` (974) dwarfs `superplastic` (6.0), hence a scaler in every distance-based step.

**Regression (804 train / 201 test):**
`strength = -23.389 + 0.1167*cement + 0.0981*slag + 0.0846*ash - 0.1314*water + 0.3315*superplastic + 0.0155*coarse_agg + 0.0207*fine_agg + 0.1106*age` (MPa per kg/m^3, age in MPa/day).

| degree | p | train RMSE | test RMSE | train R2 | train adj R2 | test R2 |
|---|---|---|---|---|---|---|
| 1 | 8 | 10.00 | 11.19 | 0.610 | 0.606 | 0.580 |
| 2 | 44 | 6.99 | 8.31 | 0.810 | 0.798 | 0.769 |
| 3 | 164 | 4.40 | 5.95 | 0.925 | 0.905 | **0.881** |
| 4 | 494 | 2.33 | 39.41 | 0.979 | 0.945 | **-4.206** |

- **Degree 3.** Degree 4 sets 494 features against 804 rows and scores worse than predicting the mean, yet its adjusted R2 is still 0.945 - so adjusted R2 alone would have recommended the worst model here. Only held-out data caught it.
- The linear residuals against `age` are not noise: -14 MPa below 3 days, +11 at 28-56, -7 past 100 - a straight line fighting a logarithmic curve, so the fix is a better feature, not a better fit.

**Classification at the 40 MPa grade** (35.8% positive, stratified):

| model | TP | FP | FN | TN | accuracy | precision | recall | F1 |
|---|---|---|---|---|---|---|---|---|
| KNN K=15 | 48 | 11 | 24 | 118 | 0.826 | 0.814 | 0.667 | 0.733 |
| tree depth=5 | 58 | 17 | 14 | 112 | 0.846 | 0.773 | 0.806 | 0.789 |

- **K = 15:** accuracy peaks at K=7 (0.836), but K=15 gives 0.826 with a train/test gap of 0.022 instead of 0.057. Five splits gave 0.802 +/- 0.021, so any difference under ~0.04 means nothing here - including scaled vs unscaled KNN (0.826 vs 0.821).
- **depth = 5:** the gap grows from 0.05 at depth 1 to 0.117 unlimited (80 leaves, 0.998 train accuracy). Depth 5 costs a little accuracy and buys a tree I can read. Its root question, `age <= 42 days`, is right: hydration is slow, so an uncured mix cannot reach its grade whatever the recipe.
- **FP is the dangerous error** (certifying a weak mix) and precision controls it. Threshold **0.9** cuts FP from 17 to 4 (precision 0.886), paying recall 0.806 -> 0.431 and accuracy 0.846 -> 0.776.
- **Importance:** `cement` and `age` are top-three in standardised coefficients, tree importances and permutation importances alike. Raw coefficients rank `superplastic` first only because they are MPa per kilogram and it is dosed in tiny amounts; per standard deviation present it is seventh. High importance still does not prove causation (PW3).
- **Bonus:** `log(age)` lifts test R2 from 0.580 to 0.804 on the same 8 features, beating the 44-feature quadratic; adding w/b gives 0.806.

**Conclusion:**
- Degree 4 had the best training R2 *and* adjusted R2 and was the worst model I built. Held-out data and the 0.021 split-to-split spread were what protected me - the spread alone deleted half the differences I thought I had found.

## PW4 - Session B: Wine Chemistry (Unsupervised Learning)
**What I built:**
- `sessionB.py`: PCA before and after scaling, a K-Means elbow study, the clusters in real units, and the comparison against the cultivars kept hidden until the end. Data: 178 wines from one Italian region, 13 measurements each (UCI Wine, Forina et al., via `load_wine`).

**Raw vs scaled PCA:** raw, PC1 explains **99.81%** of the variance and loads 0.9998 on `proline`, everything else below 0.02. That is units, not chemistry - proline's standard deviation (315) is ~2500x that of nonflavanoid phenols (0.12), and reporting it in g/L would change the component entirely. Scaled, PC1 falls to 36.2% and PC2 to 19.2%; **8 components are needed for 90%**, and the PC1-PC2 plane keeps 55.4%.

| | pushes positive | pushes negative |
|---|---|---|
| PC1 (36.2%) | flavanoids 0.42, total_phenols 0.39, od280/od315 0.38 | nonflavanoid_phenols -0.30, malic_acid -0.25, alcalinity -0.24 |
| PC2 (19.2%) | color_intensity 0.53, alcohol 0.48, proline 0.36 | hue -0.28, od280/od315 -0.16 |

- PC1 is a **phenolic axis** (polyphenol-rich and structured against sharp, acidic, phenol-poor), PC2 a **body axis** (dark, strong, concentrated against pale and light). Flavanoids load -0.003 on PC2, so the two are genuinely independent. By eye the plane shows three groups, two of them clean.
- **K-Means:** with `n_init=1`, eight starts gave inertias 1277.93 to 1282.46 - the algorithm only goes downhill, so the random starting centres decide which local minimum it stops in; `n_init=10` repeats the run and keeps the lowest. Inertia for k=1..10 goes 2314, 1659, **1278**, 1181, 1110...: it drops 381 from k=2 to 3 and only 97 after, so **k = 3**. Inertia cannot pick k alone - it falls monotonically and hits 0 at k=178, one cluster per wine.
- **The clusters** (65 / 51 / 62 wines): 0 light (alcohol 12.3%, colour 2.97, proline 510), 1 dark but phenol-poor (colour 7.23, malic acid 3.31, flavanoids 0.82), 2 rich (alcohol 13.7%, proline 1100, flavanoids 3.00).

| K-Means version | agreement with cultivar |
|---|---|
| scaled data | **0.966** |
| raw, unscaled data | 0.702 |
| first two PCs of the scaled data | **0.966** |

- Scaled, only 6 of 178 wines are misplaced. Raw drops to 0.702 for the same reason as the raw PCA: Euclidean distance is dominated by proline, so it just slices the wines into proline bands. The PC1-PC2 version matches the full 13-D result from 2 numbers per wine, so the cultivar signal lives entirely in those two components. K-Means never saw a label and still recovered the three grape varieties.
- **Bonus:** supervised KNN scores 0.933, KNN after PCA(2) also 0.933. Not a fair comparison: the 0.966 is scored on the same wines K-Means was fitted on, and each cluster is matched to its commonest cultivar after the fact.

**Snakemake** (`conda activate cspc && cd PW4 && snakemake --cores 1` reproduces all of PW4):
- `-n` plans 4 jobs and works backwards from the files `all` wants, deducing that `fetch` runs first because `session_a` needs `data/concrete.csv`. After deleting `data/` and `results/` it ran all four and made the folders itself; run again it says `Nothing to be done`, both targets existing with no newer input. Changing `KBEST` in `sessionA.py` reruns only `session_a` - not `session_b`, whose input did not change, and not `fetch`, which has no inputs at all and whose output still exists. That is why the download is its own script.

**Conclusion:**
- Raw PCA explained 99.8% of the variance and had found nothing but a unit of measurement. The same 13 columns, scaled, let an algorithm that never saw a label recover three grape varieties with 96.6% agreement. Scaling was not a formality here, it was the whole result.

## PW5 - Seismology: Where Was the Earthquake, and How Strong?
**What I built:**
- `explore.py` walks steps 1-8 on `seismogram_A.csv` and saves eight figures (`S1_channels`, `S1_quiet`, `S2_spectrum`, `S2_loglog`, `S3_removed`, `S4_windows`, `S5_arrivals`, `S7_spectrogram`). `analyse.py` holds `analyse(csv_file)`, which runs steps 3-8 **unchanged** on both records into `results/events.csv`; `report.py` turns that table into `results/report.txt`. Data: 30000 samples per channel, fs = **100 Hz**, 300 s of Z/N/E ground velocity.

**The record and its spectrum (1-2):** the first weak shaking shows up on **Z**, the later strong shaking on **N and E** (peak |N| 14.0 mm/s, |E| 14.8 against |Z| 5.7). The station is **not still** beforehand: the first 60 s are a clean ~6.5 s swell of +/-0.006 mm/s.
- `fftfreq` turns an array index into a physical frequency - index 15 means nothing until you know N and fs, as a frequency it is 0.05 Hz. The spectrum is mirrored because Z is real, so `X[-k] = conj(X[k])` and the negative half carries no new information. That is exactly why the filter masks on `np.abs(f)`.
- Quiet-part mean amplitude by band: 0.1-0.5 Hz **5.2e-7**, 0.5-2 Hz 1.6e-8, 2-10 Hz 7.0e-9 m/s. **97.8%** of the background power sits in 0.1-0.5 Hz and peaks at **0.15 Hz** - the microseism. The earthquake adds energy across the whole band, but the quake-to-noise ratio is best at 0.5-2 Hz (x1085) and 2-10 Hz (x749), against x86 at 0.1-0.5 and x83 above 10.

**The filter (3):** `np.allclose(ifft(fft(Z)).real, Z)` is **True**. Filtering means editing X and transforming back, so if the round trip were lossy every "filtered" trace would be corrupted by the transform itself rather than by the band I chose. The cut-offs follow from the spectra: **0.5 Hz** sits just above the microseism, **10 Hz** just above where the earthquake stops contributing.
- `S3_removed.png` is mostly the large, long-period **surface waves** (3 mm/s near 160 s), with the microseism visible before 108 s. So the filter throws away real earthquake signal - acceptable here, because only the onsets are wanted, not the full waveform.

**Envelope and arrivals (4-5):** 0.05 s leaves the envelope spiky (max 3.25e-3 against 1.86e-3 at 0.5 s), so one lucky sample can trip the threshold; 5 s is smooth but a centred window smears the onset **backwards**, pulling tP from 108.42 s to 106.49 s. 0.5 s keeps the onset sharp and the noise flat.
- **tP = 108.42 s** (5% of the Z envelope), **tS = 144.08 s** (10% of the horizontal envelope, searched after tP + 2 s). `find_peaks` puts the horizontal maximum at **152.03 s, 7.95 s after tS**: the maximum is where the wave train is strongest, not where it starts. Using it would give S-P = 43.6 s and **R = 374 km instead of 306, 22% too far** - and always too far, since the bias only goes one way.

**Distance and magnitude (6, 8):** one second of S-P buys `1/(1/vS - 1/vP)` = **8.58 km**, so the ~1 s uncertainty on tS is +/-8.6 km on R, or 2.8%. Origin time `tP - R/vP` = **59.04 s**, and record B independently gives 59.08 s.
- `log10 R` is there because the same earthquake recorded twice as far away arrives weaker; drop it and that second station reports the quake **0.55 magnitude units smaller** (`log10 2 / 0.55`). One magnitude unit more means PGV x 10^0.55 = **x3.55** at the same distance - the "about 10 times" of the scale is x10 in a formula whose slope is 1, not 0.55.

**Spectrogram (7):** the P arrives with the **highest** frequencies (broadband up to 10 Hz at 108 s), the S is stronger but lower, and the surface waves after ~160 s are the **lowest** and longest-lasting. The microseism runs as an unbroken bright stripe at 0.2 Hz across all 300 s. A single spectrum of the whole record shows which frequencies are present but averages over time, so it cannot say that 5 Hz energy exists only after 108 s - which is the entire basis of picking an arrival.

| record | tP (s) | tS (s) | S-P (s) | R (km) | origin (s) | PGV (cm/s) | M |
|---|---|---|---|---|---|---|---|
| A | 108.42 | 144.08 | 35.66 | **306.1** | 59.04 | 1.5105 | **6.66** |
| B | 84.25 | 102.43 | 18.18 | **156.1** | 59.08 | 0.5711 | **5.36** |

- **B is closer** (156 vs 306 km), **A is stronger** (6.66 vs 5.36). B is nearer and still shakes the station less (PGV 0.57 vs 1.51 cm/s), which is the whole point of the distance correction: raw amplitude measures how close an earthquake was as much as how big it was.

**Snakemake** (`conda activate cspc && cd PW5 && snakemake --cores 1`):
- After deleting `results/` it ran all 3 jobs; run again it says `Nothing to be done`, both targets existing with no newer input. Rewording the summary in `report.py` reruns **only `report`**; changing the cut-off in `analyse.py` reruns **`analyse` then `report`**, because `results/events.csv` is `report`'s input and its numbers really did change. That is the difference worth having: cosmetic edits cost one cheap rule, a change to the physics re-derives everything downstream, and neither decision is mine to remember.

**Conclusion:**
- Every number here came out of one 300 s recording and two wave speeds. The step that mattered was refusing the obvious pick: the maximum of the shaking is easy to find and wrong by 22%, while the onset is faint, needs a filter and an envelope to see at all, and is the only thing that measures distance.
