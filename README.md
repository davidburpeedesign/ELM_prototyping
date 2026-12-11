# ELM Lattice Lab (prototype)

One interface that runs a team of agents to design **stochastic, graded beam-and-node lattices** for
3D-printed engineered living materials (BSA-PEGDA hydrogel with embedded microbes). Every candidate lattice is
voxelized and simulated for **water uptake**, **swelling** and **microbe livability**, checked for
**printability**, and the agents iterate toward the best printable balance.

All material, hydration, livability and printer numbers are provisional defaults from the project research
(`config/defaults.yaml`, each tagged PUB / DERIVED / GUESS). Replace them with prototype measurements as they
come in.

## Run it (Windows, macOS or Linux)

```bash
# once: install uv  (https://docs.astral.sh/uv/)
uv venv -p 3.13
uv pip install -e .[dev]
uv run streamlit run app.py          # opens the interface in your browser
```

Command line, no interface:

```bash
uv run python -m elm_proto.cli --generations 6 --out runs/demo
uv run pytest                        # physics and generator tests
```

A default run (5 mm cube, 125 um voxels, 6 generations) evaluates about 108 lattices and takes a few
minutes on a laptop CPU.

## The agents

| Agent | Knows | Proposes |
| --- | --- | --- |
| Material | BSA-PEGDA swelling, sorption isotherm, diffusivity | Briefs the team; flags when strain leaves the tier-1 model's range |
| Hydration | Rewetting speed, penetration front, water taken up | Thinner struts and finer spacing when uptake is slow |
| Swelling | Uneven swelling between thick and thin regions | Smoother thickness grading |
| Livability | Time each voxel stays above the growth water activity; optional oxygen limit | Thicker, water-holding cores (or thin aerobic skins when oxygen-limited) |
| Printability | Min strut and gap (206 um), sealed resin pockets, max wicking pore (1 mm), connectivity | Repairs every proposal before it is simulated |
| Explorer | Nothing in particular | Random jumps and fresh random seeds, to keep the search stochastic |
| Coordinator | Your objective weights | Keeps the designs with the best weighted, printable balance; records the trade-off front |

Each lattice comes from a genome: node spacing and its vertical grading, strut radius and its vertical and
core-to-skin grading, connectivity, irregularity, and a random seed. Nodes are placed by variable-density
Poisson-disc sampling, struts come from a pruned Delaunay graph, and the result is voxelized for simulation.

## Model, in brief (tier 1, prototype)

- Rewetting: the part starts dried to a set water activity and is immersed; open pores flood instantly and
  water diffuses into the struts (explicit finite differences, checked against Crank's solution in the tests).
- Swelling: volumetric strain from polymer fraction, relative to the as-printed state; the score penalises
  uneven swelling (stress proxy).
- Drying and livability: gel surfaces evaporate to room humidity, shaded with depth inside the lattice; each
  voxel's livability is the time it stays above the growth water activity, over a target time.
- Printability: checks on the voxel grid against the printer profile.

## Layout

```
app.py                  the interface (Streamlit), MORPHXGEN light-mode visual language
config/defaults.yaml    provisional parameters
src/elm_proto/          lattice.py, physics.py, agents.py, optimizer.py, export.py, cli.py, params.py
tests/                  physics and generator tests
docs/design/            MORPHXGEN visual language
```

Not yet included, by design: Houdini integration, GPU solvers, the poroelastic tier-2 model, LLM agents.
