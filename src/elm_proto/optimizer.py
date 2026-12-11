"""Coordinator: runs the agents generation by generation and keeps the
designs that best balance hydration, nutrient delivery, livability and growth
volume while keeping swelling even and the part printable."""
from __future__ import annotations

import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass, field, replace
from typing import Callable

import numpy as np

from .agents import (HEAT, BreederAgent, Design, ExplorerAgent, GrowthAgent, HydrationAgent, LivabilityAgent,
                     MaterialAgent, NutrientAgent, PrintabilityAgent, SwellingAgent, evaluate)
from .lattice import BOUNDS, FIELD_BOUNDS, N_REGIONS, Genome

OBJECTIVES = ("hydration", "nutrient", "livability", "growth", "swelling")


@dataclass
class RunResult:
    best: Design
    population: list[Design]
    history: list[dict]
    log: list[str]
    contributions: dict
    pareto: list[Design]
    all_designs: list[Design] = field(default_factory=list)


def _eval_job(args):
    g, p, origin, gen = args
    return evaluate(g, p, origin, gen)


def random_genome(rng) -> Genome:
    vals = {k: float(rng.uniform(*BOUNDS[k])) for k in BOUNDS}
    vals["radius_um"] = float(rng.uniform(110, 300))
    vals["spacing_mm"] = float(rng.uniform(0.6, 1.4))
    vals["skin_mm"] = float(rng.choice([0.0, rng.uniform(0.1, 0.6)]))
    vals["skin_density"] = float(rng.uniform(0.6, 1.0))
    vals["node_bulb"] = float(rng.uniform(1.0, 1.6))
    vals["aniso_z"] = float(rng.uniform(0.8, 1.3))
    vals["flow_adapt"] = float(rng.choice([0.0, rng.uniform(0.2, 0.8)]))
    vals["sc_strength"] = float(rng.choice([0.0, rng.uniform(0.2, 0.8)]))
    for k, (lo, hi) in FIELD_BOUNDS.items():
        mid = 0.5 * (lo + hi)
        vals[k] = tuple(mid + (rng.uniform(lo, hi, N_REGIONS) - mid) * 0.4)
    return Genome(**vals, seed=int(rng.integers(1, 2**31 - 1))).clipped()


def fitness(designs: list[Design], weights: dict) -> np.ndarray:
    """Weighted sum of per-objective normalised ranks (scale-free), with
    infeasible designs always ranked below feasible ones."""
    n = len(designs)
    f = np.zeros(n)
    wsum = sum(weights.values()) or 1.0
    for k in OBJECTIVES:
        v = np.array([d.scores[k] for d in designs])
        rank = v.argsort().argsort() / max(n - 1, 1)
        span = v.max() - v.min()
        norm = (v - v.min()) / span if span > 1e-12 else np.zeros(n)
        f += weights.get(k, 0) / wsum * (0.5 * rank + 0.5 * norm)
    f -= np.array([0 if d.feasible else 10 for d in designs])
    return f


def pareto_front(designs: list[Design]) -> list[Design]:
    feas = [d for d in designs if d.feasible] or designs
    S = np.array([[d.scores[k] for k in OBJECTIVES] for d in feas])
    keep = []
    for i in range(len(feas)):
        dominated = np.any(np.all(S >= S[i], axis=1) & np.any(S > S[i], axis=1))
        if not dominated:
            keep.append(feas[i])
    return keep


def run(p: dict, progress: Callable[[float, str], None] | None = None, workers: int | None = None) -> RunResult:
    opt = p["optimizer"]
    rng = np.random.default_rng(opt["seed"])
    weights = opt["weights"]
    elite_n = int(opt["elite"])
    gens = int(opt["generations"])
    workers = workers or max(1, min(6, (os.cpu_count() or 2) - 1))
    say = progress or (lambda f, msg: None)

    material = MaterialAgent(p)
    hydration, swelling, livability = HydrationAgent(), SwellingAgent(), LivabilityAgent(p)
    nutrient, growth = NutrientAgent(p), GrowthAgent()
    explorer, printer, breeder = ExplorerAgent(), PrintabilityAgent(), BreederAgent()
    HEAT["value"] = 1.0
    best_f, stall = -np.inf, 0
    proposers = [hydration, nutrient, livability, growth, swelling, explorer]
    log = [f"[Material] {material.briefing(p)}"]
    contributions = {a.name: 0 for a in proposers}
    contributions["Seed"] = 0
    contributions["Breeder"] = 0

    # 'spawn' everywhere, so Linux and macOS behave the same way Windows does
    pool = ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) if workers > 1 else None
    def eval_many(jobs):
        nonlocal pool
        if pool:
            try:
                return list(pool.map(_eval_job, jobs))
            except BrokenProcessPool:
                # e.g. Windows cannot spawn workers from this host process: carry on serially
                pool.shutdown(wait=False, cancel_futures=True)
                pool = None
                log.append("[Coordinator] Parallel workers unavailable here; continuing on one core.")
        return [_eval_job(j) for j in jobs]

    uid = 0
    try:
        say(0.02, "Seeding random stochastic lattices")
        seeds = [random_genome(rng) for _ in range(elite_n * 3)]
        pop = eval_many([(g, p, "Seed", 0) for g in seeds])
        for d in pop:
            uid += 1; d.uid = uid
        all_designs = list(pop)
        history = []
        for gen in range(1, gens + 1):
            f = fitness(pop, weights)
            order = np.argsort(-f)
            elites = [pop[i] for i in order[:elite_n]]
            for e in elites[:1]:
                log.append(f"[Gen {gen}] Lead design #{e.uid} ({e.origin}): " + ", ".join(
                    f"{k} {e.scores[k]:.2f}" for k in OBJECTIVES))
                log.append(f"  [Hydration] {hydration.assess(e)}")
                log.append(f"  [Nutrient] {nutrient.assess(e)}")
                log.append(f"  [Livability] {livability.assess(e)}")
                log.append(f"  [Growth] {growth.assess(e)}")
                log.append(f"  [Swelling] {swelling.assess(e)}")
                log.append(f"  [Printability] {printer.assess(e, p)}")
                log.append(f"  [Material] {material.assess(e)}")
            # step-size adaptation: widen the search after a stall, narrow it after progress
            lead = pop[order[0]]
            wsum = sum(weights.values()) or 1.0
            lead_f = sum(weights.get(k, 0) * lead.scores[k] for k in OBJECTIVES) / wsum
            if lead_f > best_f + 1e-4:
                best_f, stall = lead_f, 0
                HEAT["value"] = max(0.7, HEAT["value"] * 0.85)
            else:
                stall += 1
                HEAT["value"] = min(3.0, HEAT["value"] * 1.5)
                log.append(f"  [Coordinator] No improvement for {stall} generation(s): mutation size x{HEAT['value']:.2f}.")
            jobs = []
            for e in elites:
                for a in proposers:
                    child = a.propose(e.genome, e, rng)
                    child = printer.repair(child, e, rng)
                    jobs.append((child, p, a.name, gen))
            for _ in range(max(1, elite_n // 2)):
                i, j = rng.choice(len(elites), size=2, replace=False)
                child = breeder.cross(elites[i].genome, elites[j].genome, rng)
                jobs.append((printer.repair(child, elites[i], rng), p, breeder.name, gen))
            say(gen / (gens + 1), f"Generation {gen}/{gens}: evaluating {len(jobs)} agent proposals")
            kids = eval_many(jobs)
            for d in kids:
                uid += 1; d.uid = uid
            all_designs += kids
            merged = elites + kids + [pop[i] for i in order[elite_n:elite_n * 2]]
            f2 = fitness(merged, weights)
            o2 = np.argsort(-f2)
            pop = [merged[i] for i in o2[: elite_n * 3]]
            for d in pop[:elite_n]:
                if d.generation == gen:
                    contributions[d.origin] = contributions.get(d.origin, 0) + 1
            b = pop[0]
            history.append({"generation": gen, **{k: b.scores[k] for k in OBJECTIVES},
                            "feasible_share": float(np.mean([d.feasible for d in kids]))})
        best = pop[0]
        say(0.97, "Re-evaluating the winner with full fields")
        best_full = evaluate(best.genome, p, best.origin, best.generation, keep=True)
        best_full.uid = best.uid
        log.append(f"[Coordinator] Winner #{best.uid} from the {best.origin} agent, generation {best.generation}.")
        return RunResult(best=best_full, population=pop, history=history, log=log,
                         contributions=contributions, pareto=pareto_front(all_designs), all_designs=all_designs)
    finally:
        if pool:
            pool.shutdown()
