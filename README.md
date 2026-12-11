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
| Hydration | Rewetting speed, penetration front, water taken up, per region | Thins struts only in the regions that rewet slowest; grows a Physarum-style water network; adds vertical wicking bias |
| Swelling | Uneven swelling between thick and thin regions | Smooths the regional grading fields and gradients |
| Livability | Time each voxel stays above the growth water activity, per region; optional oxygen limit | Thickens the regions that dry first; adds a denser skin (longer vapour path), node reservoirs, or flow growth |
| Printability | Min strut and gap (206 um), sealed resin pockets, max wicking pore (1 mm), connectivity | Repairs every proposal before it is simulated |
| Explorer | Nothing in particular | Random jumps, random regional grading and fresh seeds, to keep the search stochastic |
| Breeder | Two lead designs | Crossover, gene by gene and region by region |
| Coordinator | Your objective weights | Keeps the designs with the best weighted, printable balance; widens the mutation size when the search stalls; records the trade-off front |

Each lattice comes from a genome:

- node spacing and strut radius, with vertical and core-to-skin gradients
- per-region grading: one radius and one spacing coefficient for each of the 8 octants, blended smoothly
- a denser outer skin (thickness and density) on the sides and top; the base stays open for wicking
- node bulbs (spheres at joints that act as small water reservoirs)
- a vertical bias for strut direction
- Physarum-style flow growth: radii adapt to carry water from the wet base to the evaporating surfaces,
  with total gel volume held constant (after Tero et al. 2010)
- connectivity, irregularity and a random seed

Nodes are placed by variable-density Poisson-disc sampling, struts come from a pruned (optionally
anisotropic) Delaunay graph, and the result is voxelized for simulation.

## Model, in brief (tier 1, prototype)

- Rewetting: the part starts dried to a set water activity and is immersed; open pores flood instantly and
  water diffuses into the struts (explicit finite differences, checked against Crank's solution in the tests).
- Swelling: volumetric strain from polymer fraction, relative to the as-printed state; the score penalises
  uneven swelling (stress proxy).
- Drying and livability: gel surfaces evaporate to room humidity, shaded by the geodesic vapour path through
  open pores to the outside air (sealed pockets do not evaporate); each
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
