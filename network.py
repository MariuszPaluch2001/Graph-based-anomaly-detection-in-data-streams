import numpy as np
import networkx as nx
from aspects import NY
import logging

logger = logging.getLogger(__name__)

class Network:
    def __init__(self, edges, nodes, X_init, H):
        self.edges = edges
        self.nodes = nodes

        self.X = np.array(X_init)
        self.H = np.array(H)

        self.snapshot(0)

    def snapshot(self, t) -> nx.DiGraph:
        self.graph = nx.DiGraph()
        self.graph.add_nodes_from(self.nodes)
        for edge in self.edges:
            if t >= edge["t_start"] and t <= edge["t_end"]:
                self.graph.add_edge(
                    *edge["edge"],
                    K=edge["K"],
                    F=edge["F"],
                    G=edge["G"],
                )

        self.Z = np.zeros((self.NV, self.NV, NY, NY))
        logger.info(
            f"Snapshot: {t}, edges: {self.graph.edges}, nodes: {self.graph.nodes}"
        )
        return self.graph.copy()

    def update_X(self, node, aspect, val) -> None:
        self.X[node, aspect] = val

    def update_Z(self, i, j, k, l, val) -> None:
        self.Z[i, j, k, l] = val

    @property
    def NV(self) -> int:
        return len(self.nodes)

    @property
    def K(self) -> np.ndarray:
        K = np.zeros((self.NV, self.NV, NY, NY))
        for i, j in self.graph.edges:
            K[i, j, :] = self.graph.edges[(i, j)]["K"]
        return K

    @property
    def F(self) -> np.ndarray:
        F = np.zeros((self.NV, self.NV, NY, NY))
        for i, j in self.graph.edges:
            F[i, j, :] = self.graph.edges[(i, j)]["F"]
        return F

    @property
    def G(self) -> np.ndarray:
        G = np.zeros((self.NV, self.NV, NY, NY))
        for i, j in self.graph.edges:
            G[i, j, :] = self.graph.edges[(i, j)]["G"]
        return G

    @property
    def A(self) -> np.ndarray:
        return self.K / 5

    @property
    def X_new(self) -> np.ndarray:
        T = np.zeros(self.X.shape)
        for (i, k), _ in np.ndenumerate(T):
            T[i, k] = self.H[i, k](self.Z[:, i, :, k])
        return np.clip(self.X + T, 0, 1)

    @property
    def local_centrality(self) -> np.ndarray:
        if self.graph.number_of_edges() > 0:
            return np.array(
                [
                    nx.local_reaching_centrality(self.graph, n)
                    for n in sorted(self.nodes)
                ]
            )
        else:
            return np.zeros(self.graph.number_of_nodes())

    @property
    def in_centrality(self) -> np.ndarray:
        return np.array(
            [nx.in_degree_centrality(self.graph)[n] for n in sorted(self.nodes)]
        )

    @property
    def connections(self):
        return self.graph.edges
