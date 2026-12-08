"""Instances euclidiennes reproductibles du problème du voyageur de commerce."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

import numpy as np

from ..utils import seeded_rng


@dataclass(frozen=True)
class TSPProblem:
    """TSP symétrique à distances euclidiennes et permutations comme solutions."""

    name: str
    coordinates: np.ndarray
    target: float
    kind: str = "tsp"
    round_distances: bool = False
    source: str = "synthetic"
    instance_seed: Optional[int] = None
    optimum: Optional[float] = None

    @property
    def dimension(self) -> int:
        return int(self.coordinates.shape[0])

    def evaluate(self, route: np.ndarray) -> float:
        points = self.coordinates[np.asarray(route, dtype=int)]
        closed = np.vstack((points, points[:1]))
        edges = np.diff(closed, axis=0)
        lengths = np.sqrt(np.sum(edges * edges, axis=1))
        if self.round_distances:
            lengths = np.floor(lengths + 0.5)
        return float(np.sum(lengths))

    def initialize(self, rng: np.random.Generator) -> np.ndarray:
        return rng.permutation(self.dimension)

    def operator_names(self, pool: str = "full"):
        if pool == "v1":
            return ("swap", "inversion")
        if pool != "full":
            raise ValueError("Pool TSP inconnu: " + pool)
        return ("swap", "inversion", "insertion", "scramble", "Or-opt")

    def nearest_neighbor_tour(self, start_city: int = 0) -> np.ndarray:
        remaining = set(range(self.dimension))
        route = [int(start_city)]
        remaining.remove(int(start_city))
        while remaining:
            current = route[-1]
            next_city = min(remaining, key=lambda city: (
                self._edge_length(current, city), city))
            route.append(next_city)
            remaining.remove(next_city)
        return np.asarray(route, dtype=int)

    def _edge_length(self, left: int, right: int) -> float:
        distance = float(np.linalg.norm(self.coordinates[left]
                                        - self.coordinates[right]))
        return float(np.floor(distance + 0.5)) if self.round_distances else distance

    def crossover(self, a: np.ndarray, b: np.ndarray,
                  rng: np.random.Generator) -> np.ndarray:
        """Croisement ordonné OX, qui conserve une permutation valide."""
        n = self.dimension
        left, right = sorted(rng.choice(n, size=2, replace=False).tolist())
        child = np.full(n, -1, dtype=int)
        child[left:right] = a[left:right]
        present = set(int(v) for v in child if v >= 0)
        fill = [int(v) for v in b if int(v) not in present]
        cursor = 0
        for position in list(range(right, n)) + list(range(0, left)):
            child[position] = fill[cursor]
            cursor += 1
        return child

    def mutate(self, child: np.ndarray, operator: int,
               rng: np.random.Generator, pool: str = "v1") -> np.ndarray:
        result = np.array(child, dtype=int, copy=True)
        if pool == "v1" or (pool == "full" and operator in (0, 1)):
            left, right = sorted(rng.choice(self.dimension, size=2,
                                           replace=False).tolist())
        if operator == 0:
            result[left], result[right] = result[right], result[left]
        elif operator == 1:
            result[left:right + 1] = result[left:right + 1][::-1]
        elif pool == "full" and operator == 2:
            source = int(rng.integers(self.dimension))
            destination = int(rng.integers(self.dimension))
            city = int(result[source])
            shortened = np.delete(result, source)
            result = np.insert(shortened, destination, city)
        elif pool == "full" and operator == 3:
            left, right = sorted(rng.choice(self.dimension, size=2,
                                           replace=False).tolist())
            result[left:right + 1] = rng.permutation(result[left:right + 1])
        elif pool == "full" and operator == 4:
            segment_length = int(rng.integers(1, min(3, self.dimension - 1) + 1))
            source = int(rng.integers(0, self.dimension - segment_length + 1))
            segment = result[source:source + segment_length].copy()
            shortened = np.concatenate((result[:source],
                                        result[source + segment_length:]))
            destination = int(rng.integers(len(shortened) + 1))
            result = np.concatenate((shortened[:destination], segment,
                                     shortened[destination:]))
        else:
            raise ValueError("Opérateur TSP inconnu")
        return result


def nearest_neighbor_length(coordinates: np.ndarray,
                            round_distances: bool = False) -> float:
    """Longueur d'une tournée gloutonne déterministe depuis la ville 0."""
    coords = np.asarray(coordinates, dtype=float)
    n = len(coords)
    remaining = set(range(1, n))
    route = [0]
    while remaining:
        current = route[-1]
        def edge_length(city):
            length = float(np.linalg.norm(coords[current] - coords[city]))
            return float(np.floor(length + 0.5)) if round_distances else length
        nxt = min(remaining, key=lambda city: (edge_length(city), city))
        route.append(nxt)
        remaining.remove(nxt)
    points = coords[route]
    closed = np.vstack((points, points[:1]))
    edges = np.diff(closed, axis=0)
    lengths = np.sqrt(np.sum(edges * edges, axis=1))
    if round_distances:
        lengths = np.floor(lengths + 0.5)
    return float(np.sum(lengths))


def make_tsp(size: int, seed: int) -> TSPProblem:
    """Génère une instance euclidienne fixe; le seuil est la tournée gloutonne."""
    rng = seeded_rng(seed)
    coordinates = rng.uniform(0.0, 100.0, size=(size, 2))
    target = nearest_neighbor_length(coordinates)
    return TSPProblem("tsp%d" % size, coordinates, target,
                      source="synthetic", instance_seed=seed)


TSPLIB_OPTIMA = {
    "eil51": 426.0, "berlin52": 7542.0, "st70": 675.0,
    "kroA100": 21282.0,
}


def load_tsplib_euc_2d(path: Path, optimum: Optional[float] = None,
                       name: Optional[str] = None) -> TSPProblem:
    """Load a TSPLIB EUC_2D coordinate instance from a local .tsp file."""
    values: Dict[str, str] = {}
    coordinates = []
    in_section = False
    with Path(path).open(encoding="utf-8") as stream:
        for raw_line in stream:
            line = raw_line.strip()
            if not line:
                continue
            if line.upper() == "NODE_COORD_SECTION":
                in_section = True
                continue
            if line.upper() == "EOF":
                break
            if in_section:
                fields = line.split()
                if len(fields) != 3:
                    raise ValueError("Ligne de coordonnées TSPLIB invalide: " + line)
                coordinates.append((int(fields[0]), float(fields[1]),
                                    float(fields[2])))
            elif ":" in line:
                key, value = line.split(":", 1)
                values[key.strip().upper()] = value.strip()
            else:
                fields = line.split(None, 1)
                if len(fields) == 2:
                    values[fields[0].strip().upper()] = fields[1].strip()
    instance_name = name or values.get("NAME", Path(path).stem)
    if values.get("TYPE", "TSP").upper() != "TSP":
        raise ValueError("Seules les instances TYPE TSP sont prises en charge.")
    if values.get("EDGE_WEIGHT_TYPE", "").upper() != "EUC_2D":
        raise ValueError("Le chargeur prend uniquement en charge EUC_2D.")
    identifiers = [item[0] for item in coordinates]
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("Les identifiants de villes TSPLIB doivent être uniques.")
    coordinates.sort(key=lambda item: item[0])
    points = np.asarray([(x, y) for _identifier, x, y in coordinates],
                        dtype=float)
    expected = int(values.get("DIMENSION", len(points)))
    if points.shape != (expected, 2):
        raise ValueError("La dimension TSPLIB ne correspond pas aux coordonnées.")
    target = nearest_neighbor_length(points, round_distances=True)
    optimum = next((value for key, value in TSPLIB_OPTIMA.items()
                    if key.lower() == instance_name.lower()), None)
    return TSPProblem(instance_name, points, target, round_distances=True,
                      source="TSPLIB95 %s" % instance_name,
                      optimum=optimum)


def make_tsplib_berlin52() -> TSPProblem:
    """Charge Berlin52 depuis le fichier TSPLIB95 versionné dans le dépôt."""
    data_path = Path(__file__).resolve().parent / "data" / "berlin52.tsp"
    return load_tsplib_euc_2d(data_path, name="berlin52")


def make_tsplib(name: str) -> TSPProblem:
    """Load one of the locally shipped TSPLIB EUC_2D instances."""
    key = name.lower()
    canonical = next((item for item in TSPLIB_OPTIMA if item.lower() == key), None)
    if canonical is None:
        raise ValueError("Instance TSPLIB inconnue: " + name)
    data_path = Path(__file__).resolve().parent / "data" / (canonical + ".tsp")
    return load_tsplib_euc_2d(data_path, name=canonical)
