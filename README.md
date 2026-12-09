# Bespoke Ultrasound: designing an artificial "gravity" for cells

Gravity pulls on every cell in a culture dish, and cells respond to that load. You can't easily turn gravity up, down or sideways in a lab, though. This project asks whether **ultrasound can stand in for it**. Low-intensity pulsed ultrasound (LIPUS, 1 MHz) pushes on whatever it passes through, through a force called acoustic radiation force. With the right arrangement of transducers, could that push act like gravity, pressing cells in one direction with a steady, even force that you can tune?

The repo is a simulation-and-inference pipeline that tests this idea in two common culture setups:

- a single well of a 12-well plate
- a flat microscope slide

It then asks a second question: **if you only watched the cells move, could you work out the force acting on them?** That's the step real experiments would need, because the force inside a dish can't be measured directly. Cell movement under a microscope can.

<p align="center">
  <img src="figures/cell_trajectories.png" width="720" alt="Synthetic cell paths sinking downward under the acoustic radiation force, in the well and the slide, with 1 and 4 transducers">
</p>

*Synthetic cells in the well (top) and on the slide (bottom), each starting at a dot. They all drift downward under the ultrasound force, the way they would settle under gravity. With four transducers the push is stronger and more even than with one.*

This was my undergraduate capstone project at Johnson & Wales University (January–April 2026), presented as a poster at the university's Student Research, Design & Innovation Symposium: *From transducer to force field: A validated simulation-inference pipeline for LIPUS mechanobiology* (D. Bone, A. Hartman, N. Urban). I wrote the code in Python with [Claude Code](https://claude.com/claude-code).

---

## How it works

The pipeline runs in four steps, numbered by run order:

| Step | File | What it does |
|---|---|---|
| 1. Simulate the sound field | `01kwaveTrainingDataGenerator.py` | Runs 2D acoustic simulations in [k-Wave](https://github.com/waltsims/k-wave-python): 132 transducer layouts, 66 per geometry. Each run saves the RMS pressure and intensity fields to HDF5. |
| 2. Inspect the fields | `02visualizeTrainingData.py` | Plots each field, plus a depth profile at the centre. A flatter profile means a more uniform, gravity-like push. |
| 3. Let cells feel the force | `03simulateTrajectories.py` | Places about 50 cells on a grid in each field and simulates how they move: the ultrasound force, viscous drag and random jostling (underdamped Langevin dynamics). Each cell is recorded for 5,000 steps (50 s). |
| 4. Recover the force from motion alone | `04underdampedSFI.ipynb`, `05overdampedSFI.ipynb` | Infers the force field from the cell paths alone using **stochastic force inference**, then checks it against the true k-Wave field. |

### Step 1: Searching for a gravity-like layout

Transducers sit along the top wall and fire downward toward the cells. For 1, 2, 4 and 8 transducers, the generator tries layouts designed to make a uniform downward push:

- evenly spaced transducers all firing in phase
- a Gaussian amplitude taper, to soften the edges of the field
- phase gradients that tilt the beam by 5°, 10° and 15°
- 50 random layouts per geometry (random positions and strengths), so the search isn't limited to the obvious designs

The medium is modelled as culture medium (close to water at 37 °C): sound speed 1540 m/s, 8 grid points per wavelength.

<p align="center">
  <img src="figures/acoustic_intensity.png" width="720" alt="Acoustic intensity maps for the well and slide with 1 and 4 transducers">
</p>

*Acoustic intensity in each geometry with 1 vs. 4 transducers. Each geometry and transducer count has its own banded pattern. That pattern sets the "terrain" of the gravity-like force the cells feel.*

### Step 3: From sound to force on a cell

The radiation force on each cell is worked out from the simulated intensity, using the lossless-medium relation F = 2I/c. It is then scaled to a typical LIPUS pressure (about 160 kPa) and converted to an acceleration for a 10 µm cell. The force points straight down (+y), which is what makes it gravity-like.

### Step 4: Working backward from the motion

Using [StochasticForceInference](https://github.com/ronceray/StochasticForceInference) (Ronceray et al.), I fit the force as a combination of basis functions:

- an order-5 polynomial in position
- Fourier terms at the acoustic fringe spacing (λ/2 ≈ 0.77 mm)
- a velocity term, which captures drag

I used two models:

- **Underdamped Langevin inference** (Brückner, Ronceray & Broedersz, *PRL* 2020) tracks both position and velocity, so it can also recover the drag coefficient γ.
- **Overdamped inference** uses position only, which is simpler. It's suited to cases where inertia doesn't matter.

**Validation:** I compare each recovered force map with the true k-Wave field using the Pearson correlation. Both maps are smoothed at 2 mm first, which tests whether the overall shape of the force was recovered rather than every fine fringe.

<p align="center">
  <img src="figures/force_recovery.png" width="900" alt="True vs. inferred force maps and residuals for 1 and 4 transducers in the well">
</p>

*The true force, the recovered force and the difference between them for one transducer (left three panels) and the best four-transducer layout (right three panels). With four transducers, the recovered map captures the overall downward push (r = 0.95 after smoothing). With one transducer, the cells' paths don't contain enough information to recover it (r = 0.02).*

---

## What I found

- **In the well, the overall shape of the force can be recovered from cell motion.** Layouts with 2–4 transducers gave the best recovery, up to r = 0.95 after smoothing. A few random 4-transducer layouts beat their structured counterparts, which is why I widened the search to include random layouts.
- **Drag recovery gets worse in a predictable way as the force grows.** The inferred drag coefficient γ came out about 15% low with one transducer and about 44% low with eight.
- **Fine detail is out of reach for now.** The basis captures the overall beam shape but not the sub-millimetre standing-wave fringes.
- **The slide test doesn't work as designed yet.** The slide's fluid layer is only 3 mm deep, so the 2 mm smoothing blurs both maps to near-constants before they're compared. A smoothing width matched to the domain size (about 1 mm) is the fix.
- **Overdamped inference** was run on a 20-simulation subset and recovered the force less reliably than the underdamped model.

## Limitations

This is a proof of concept on simulated data, and I've tried to be upfront about where it simplifies:

- **2D, not 3D.** The well is really a cylinder. An axisymmetric k-Wave model would be the next step.
- **The force is "gravity-like" in direction, not in strength.** The acoustic force here is far weaker than Earth's gravity. For the inference test, I multiplied its strength by 200 so the push would stand out from the random motion. That changes how strong the force is but not its spatial pattern.
- **Some values are chosen for tractability.** The drag and noise values give a workable signal-to-noise ratio rather than real Stokes drag on a cell. The simulated cells are also not confined by the walls of the dish.
- **Synthetic cells.** Every trajectory is simulated. The real test is tracking living cells under ultrasound.

## Next steps

- Run the inference on real microscopy tracks of MG-63 or A375 cells exposed to LIPUS.
- Use sparse model selection (Gerardos & Ronceray, 2025) to find the smallest set of basis functions that explains the data, instead of a fixed order-5 basis.
- Cross-check against mean-squared-displacement analysis and cytoskeletal staining (phalloidin, vinculin).
- Move the well geometry to 3D axisymmetric simulation.

---

## Running it

Tested with Python 3.9, k-wave-python 0.3.5, JAX 0.4.30, NumPy 1.26, SciPy 1.13, h5py 3.12, pandas 2.3 and matplotlib 3.9.

```bash
python -m venv .venv && source .venv/bin/activate
pip install k-wave-python "jax[cpu]" numpy scipy h5py pandas matplotlib tqdm jupyter

# The inference library is cloned next to the scripts (not vendored in this repo)
git clone https://github.com/ronceray/StochasticForceInference.git stochasticForceInference

python 01kwaveTrainingDataGenerator.py        # 132 acoustic simulations -> trainingData/
python 02visualizeTrainingData.py             # field plots
python 03simulateTrajectories.py --max 5      # synthetic cell tracks -> trajectoryData/ (drop --max for all)
jupyter notebook 04underdampedSFI.ipynb       # force recovery and validation
```

The simulation and trajectory outputs (about 1 GB) aren't committed. The scripts regenerate them.

## Acknowledgments

I did this project with A. Hartman and Prof. Nicole Urban at Johnson & Wales University. The force inference relies on Pierre Ronceray's StochasticForceInference library (MIT license).
