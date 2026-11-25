"""Product graphs and null graphs for the added graph models (NumPy/NetworkX only).

Relations come from SG-24's static memberships, the same origin-available contract the
paper uses. A relation links two products when they share at least one value of it.
Null controls follow the paper's Level-3 families:

* ``random``: Erdos-Renyi graph with the observed edge count, per relation.
* ``degree_preserving``: double-edge swaps that keep every product's degree, per relation.
* ``permuted``: the observed graph with product labels shuffled, so structure is intact
  but neighbours no longer match the products they describe.
* ``random_groups``: product-to-sub-group assignment shuffled, keeping group sizes.
"""
from __future__ import annotations

import networkx as nx
import numpy as np

from focused_audit.common import RELATIONS
from focused_audit.preprocessing import load_metadata

GRAPH_FAMILIES = ("random", "degree_preserving", "permuted")
GROUP_FAMILIES = ("random_groups",)


def memberships_for(nodes: list[str]) -> dict[str, dict[str, tuple[str, ...]]]:
    _, memberships = load_metadata()
    missing = sorted(set(nodes) - set(memberships))
    if missing:
        raise KeyError(f"Products without metadata: {missing}")
    return {node: memberships[node] for node in nodes}


def relation_adjacency(memberships: dict, nodes: list[str], relations=RELATIONS) -> dict[str, np.ndarray]:
    n = len(nodes)
    out = {}
    for relation in relations:
        adjacency = np.zeros((n, n), dtype=np.float32)
        for i in range(n):
            for j in range(i + 1, n):
                if set(memberships[nodes[i]][relation]) & set(memberships[nodes[j]][relation]):
                    adjacency[i, j] = adjacency[j, i] = 1.0
        out[relation] = adjacency
    return out


def group_assignment(memberships: dict, nodes: list[str], relation: str = "sub_group") -> np.ndarray:
    """Index of each product's group; every SG-24 product has exactly one sub-group."""
    labels = []
    for node in nodes:
        values = memberships[node][relation]
        if len(values) != 1:
            raise ValueError(f"{node} must have exactly one {relation}, found {values}")
        labels.append(values[0])
    universe = sorted(set(labels))
    return np.array([universe.index(label) for label in labels], dtype=np.int64)


def singleton_groups(n: int) -> np.ndarray:
    return np.arange(n, dtype=np.int64)


def random_groups(assignment: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    return assignment[rng.permutation(len(assignment))]


def random_graph(adjacency: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    n = adjacency.shape[0]
    edges = int(np.triu(adjacency, 1).sum())
    pairs = np.array([(i, j) for i in range(n) for j in range(i + 1, n)])
    chosen = pairs[rng.choice(len(pairs), size=edges, replace=False)]
    out = np.zeros_like(adjacency)
    out[chosen[:, 0], chosen[:, 1]] = out[chosen[:, 1], chosen[:, 0]] = 1.0
    return out


def rewired_graph(adjacency: np.ndarray, rng: np.random.Generator, swaps_per_edge: int = 5,
                  tries_per_edge: int = 150) -> np.ndarray:
    graph = nx.from_numpy_array(adjacency)
    edges = graph.number_of_edges()
    possible = len(graph) * (len(graph) - 1) // 2
    if edges >= 2 and edges < possible:
        try:
            nx.double_edge_swap(graph, nswap=swaps_per_edge * edges, max_tries=tries_per_edge * edges,
                                seed=int(rng.integers(0, 2**31 - 1)))
        except nx.NetworkXAlgorithmError:
            pass  # partial rewiring is kept, as in the paper's archived controls
    return nx.to_numpy_array(graph, nodelist=range(adjacency.shape[0]), dtype=np.float32)


def permuted_graph(adjacency: np.ndarray, permutation: np.ndarray) -> np.ndarray:
    return adjacency[np.ix_(permutation, permutation)]


def null_adjacency(observed: dict[str, np.ndarray], family: str, rng: np.random.Generator,
                   swaps_per_edge: int = 5, tries_per_edge: int = 150) -> dict[str, np.ndarray]:
    if family == "random":
        return {r: random_graph(a, rng) for r, a in observed.items()}
    if family == "degree_preserving":
        return {r: rewired_graph(a, rng, swaps_per_edge, tries_per_edge) for r, a in observed.items()}
    if family == "permuted":
        permutation = rng.permutation(next(iter(observed.values())).shape[0])
        return {r: permuted_graph(a, permutation) for r, a in observed.items()}
    raise ValueError(f"Unknown graph null family: {family}")


def empty_adjacency(observed: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    return {r: np.zeros_like(a) for r, a in observed.items()}
