# ELM Lattice Lab (prototype)

One interface that runs a team of agents to design **stochastic, graded beam-and-node lattices** for
3D-printed engineered living materials (BSA-PEGDA hydrogel with embedded microbes). Every candidate lattice is
voxelized and simulated with water and nutrient fed from **point hydration sources** on its base, scored for
**hydration**, **nutrient delivery**, **livability** and **growth volume** of the chosen organism (with even
**swelling** as a guardrail), checked for **printability**, and the agents iterate toward the best printable
balance. Every lattice the agents generate can be browsed in the **Gallery** tab, and struts can be coloured by
hydration, nutrient, livability or growth. A second **material mode** grows a self-aggregating microbial
matrix in the pore space instead of printing the cells into the gel (see below).

## Material modes

The sidebar picks where the matrix comes from.

**Top-down** (default) is the original model: cells are printed inside the BSA-PEGDA gel and ride along.

**Self-aggregating** grows a microbial matrix in the pore space of the printed lattice instead. One biomass
field and one oxygen field are solved on the same voxel grid: cells colonise pores that the hydration sources
keep fed, consume oxygen, and secrete matrix; the matrix lowers the local diffusivity through the published
tortuosity law, so colonisation throttles its own supply. Rate constants come from the agent-based bacterial
nanocellulose cultivation study (Cellulose 2026, doi 10.1007/s10570-026-07284-w), the only self-aggregating
system with a complete published parameter set. Cellulose is the **calibration** organism, not necessarily the
printed one: every metric is a property of the fields, so swapping the organism changes the constants and not
the scores.

The derived aerobic depth, sqrt(D / (c_resp x N)) at the published inoculum, comes out at about 1.3 mm, which
reproduces the roughly 1 mm active depth that study reports. That single number is the design rule: a strut
wide enough to hold water can still be too wide to breathe.

| Metric | Role | Means |
| --- | --- | --- |
| `dead_core_fraction` | guardrail (**both modes**) | gel deeper than the aerobic depth from any pore open to air |
| `aerobic_pore_fraction` | objective input | pore voxels still above 0.06 mg/L oxygen at the end of the run |
| `colonisation_reach` | objective `colonisation` | share of pore space the matrix reaches, discounted when there is little pore space |
| `bridging_fraction` | objective `bridging` | closable gaps (under `bridge_gap_um`) that the matrix actually closes |
| `viable_matrix_density_g_cm3` | reported | matrix in pores that are both fed and aerobic, per cm3 of block |
| `pore_closure_fraction` | guardrail | pore volume filled; a lattice that fills up stops being one |
| `self_choking_ratio` | guardrail | diffusivity at the end over the start |
| `depth_uniformity_cv` | diagnostic | spread of matrix with depth. Deliberately **not** an objective: a graded matrix may be what you want, and maximising evenness would design the gradient out |
| `limited_by_medium_fraction`, `limited_by_oxygen_fraction` | diagnostic | which supply binds, per pore |

In this mode the optimizer runs two extra objectives (`colonisation`, `bridging`) and an **Aggregation**
agent that thins gel with a dead core, wicks medium further in when the matrix is starved, and tightens the
growth when gaps are too wide to bridge. Like the other field agents it writes 1 mm need maps that the next
generation's attractors read (`_need_unreached` pulls struts toward pore the matrix never reached,
`_need_suffocated` pushes material out of pore that has medium but no air), so the matrix has a say in where
the geometry goes rather than only scoring the geometry it was given. Struts can be coloured by the matrix and oxygen fields.

## Geometry modes

**Lattice** (default) grows beam-and-node struts from the hydration sources by space colonization, as described
below. The matrix, in the self-aggregating mode, then fills that lattice's pores.

**Grown** makes the organism build the structure. The printed part is only a sparse feeding scaffold, at the
printer's minimum strut; everything else is grown out from it by supply-limited interfacial growth, one thin
layer at a time:

- medium wicks up through the solid from the source pads, so the supply at a front falls with the geodesic
  path back to a pad;
- oxygen diffuses in from the open air and is consumed at the biomass surface, so a front that sticks out
  into open space breathes better than one in a crevice.

Growth rate is the product of the two, raised to a branchiness exponent (`grow_oxygen_exp`, a genome gene).
**Nothing in the code draws a branch.** Branching is the Mullins-Sekerka instability of a diffusion-limited
front — the faster-breathing tips run away from their neighbours — which is the same mechanism behind
dense-branching morphology in real colonies. A front that cannot breathe or cannot be fed does not advance,
so the form stops on its own rather than filling the block.

The objective set becomes the base five plus `yield`, which counts matrix the organism built **that can still
breathe** (within the aerobic depth of open air), not matrix for its own sake. A **Grown form** agent owns
the scaffold sparsity and the front genes and trades yield against the dead core. Printability is checked on
the scaffold alone, since that is the only part that goes on the printer, and the Export tab offers its STL
separately.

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

A default run (5 x 10 x 5 mm, 125 um voxels, 6 generations) evaluates about 170 lattices and takes about
6 to 9 minutes on a laptop CPU with 3 to 4 workers.

## The agents

| Agent | Knows | Proposes |
| --- | --- | --- |
| Material | BSA-PEGDA swelling, sorption isotherm, diffusivity; the organism's water, nutrient and oxygen needs | Briefs the team (incl. how far nutrient reaches before the cells eat it); flags when strain leaves the tier-1 range |
| Hydration | Wetting from the sources, share of pores that wick, water held while drying, per region | Tightens pores where water does not arrive; routes capillary channels to dry regions; Physarum flow from the sources; wider channel bores |
| Nutrient | Nutrient concentration vs. the organism's half-saturation level, per region | Thins and multiplies struts where cores starve; points channels at starved regions |
| Livability | Time each voxel stays above the organism's growth water activity; oxygen limit for aerobes | Feeds dry regions with channels; denser skin (longer vapour path); tighter pores; node reservoirs |
| Growth | Gel that stays wet, fed and oxygenated (mm3), per region | Adds gel where it would live, trims it where it dies |
| Swelling | Uneven swelling between thick and thin regions | Smooths the regional grading fields and gradients |
| Printability | Min strut and gap (206 um), sealed resin pockets, max wicking pore (1 mm), connectivity | Repairs every proposal before it is simulated |
| Aggregation (self-aggregating, lattice geometry) | Oxygen depth, matrix reach, bridging, pore closure and self-choking | Thins gel that cannot breathe; wicks medium further in; tightens growth so gaps can close |
| Grown form (grown geometry) | Scaffold sparsity, how far the front advanced, how much of the grown matrix still breathes | Trades yield against the dead core: fewer layers and a sparser scaffold when it grows itself shut, longer wicking when the far matrix starves |
| Explorer | Nothing in particular | Random jumps, random regional grading and fresh seeds, to keep the search stochastic |
| Breeder | Two lead designs | Crossover, gene by gene and region by region |
| Coordinator | Your objective weights | Keeps the designs with the best weighted, printable balance; widens the mutation size when the search stalls; records the trade-off front |

There is no pre-made or random base network. Every lattice is **grown** from the hydration point
sources on the base:

1. Attractor points are scattered where the design needs material. Their density follows a coarse
   per-region demand field and a finer 1 mm need map; both are written by the agents from the simulated
   hydration, nutrient, livability and growth fields of the lead designs (stigmergy).
2. Branches grow out of the source points by space colonization (Runions et al. 2007): each tip steps toward
   the attractors that pull on it, with an optional climbing bias (tropism).
3. Any gap wider than the printer's largest allowed pore seeds new attractors, and growth fills it.
4. Tips fuse with nearby branches of other lineages (anastomosis), which closes loops and turns the trees
   into a lattice.
5. Radii follow a Murray-style pipe law from the number of tips each branch feeds, can then adapt to water
   flow from the sources (Physarum, Tero et al. 2010), and the most-fed trunks can be printed as hollow
   capillaries (open bore, printable wall).

Growth genome: attractor density, influence and kill distances, step, tropism, height bias, fusion distance
and count, tip radius, branching exponent, trunk radius cap, hollow-trunk share, flow adaptation, node bulbs,
need-map weight, regional demand, need map, seed.

The default domain is 5 x 10 x 5 mm (x, y, z) with 8 sources spread over the 5 x 10 mm base.

## Model, in brief (tier 1, prototype)

- Hydration sources: a random group of points on the base (count, spot radius and layout seed are inputs).
  Medium wets the gel above each spot and wicks through connected pores up to a set size. A wicked pore keeps
  supplying gel only within a capillary supply length of a source, measured along the pore network with a
  Poiseuille weighting (wide channels carry water further). Bench soak (full immersion) is still available.
- Water and nutrient diffuse into the struts together (explicit finite differences; full-immersion uptake is
  checked against Crank's solution in the tests). Cells consume nutrient by Monod kinetics wherever they are
  wet enough to grow.
- Organisms: presets for E. coli, S. cerevisiae, B. subtilis and Synechococcus (growth and survival a_w,
  oxygen need, cell loading, nutrient uptake, half-saturation). Values are estimates to be replaced.
- Swelling: volumetric strain from polymer fraction, relative to the as-printed state; the score penalises
  uneven swelling (stress proxy).
- Livability period: the sources keep feeding while the rest of the surface evaporates to room humidity,
  shaded by the geodesic vapour path to open air; each voxel's livability is the time it stays above the
  organism's growth water activity, over a target time. Growth volume is the gel that is still wet enough,
  fed and oxygenated at the end.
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
