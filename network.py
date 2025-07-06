import numpy as np
import networkx as nx
from aspects import NY


class Network:
    def __init__(self, edges):
        self.network = nx.DiGraph()
        self.network.add_edges_from(edges)
        self.__init_z()

    def __init_z(self):
        for i, j in self.network.edges:
            self.network.edges[(i, j)]["Z"] = np.zeros((NY, NY))

    def set_K(self, K: np.matrix):
        for i, j in self.network.edges:
            self.network.edges[(i, j)]["K"] = K[i, j]

    def set_F(self, F: np.matrix):
        for i, j in self.network.edges:
            self.network.edges[(i, j)]["F"] = F[i, j]

    def set_G(self, G: np.matrix):
        for i, j in self.network.edges:
            self.network.edges[(i, j)]["G"] = G[i, j]

    def set_C(self, C: np.array):
        for i, v in enumerate(C):
            self.network.nodes[i]["C"] = v

    def set_X(self, X: np.array):
        for i, v in enumerate(X):
            self.network.nodes[i]["X"] = v

    def set_H(self, H: np.array):
        for i, v in enumerate(H):
            self.network.nodes[i]["H"] = v

    def set(self, K, F, G, C, X, H):
        self.set_K(K)
        self.set_F(F)
        self.set_G(G)
        self.set_C(C)
        self.set_X(X)
        self.set_H(H)

    @property
    def NV(self) -> int:
        return self.network.number_of_nodes()

    @property
    def K(self):
        K = np.zeros((self.NV, self.NV, NY, NY))
        for i, j in self.network.edges:
            K[i, j, :] = self.network.edges[(i, j)]["K"]
        return K

    @property
    def F(self):
        F = np.zeros((self.NV, self.NV, NY, NY))
        for i, j in self.network.edges:
            F[i, j, :] = self.network.edges[(i, j)]["F"]
        return F

    @property
    def G(self):
        G = np.zeros((self.NV, self.NV, NY, NY))
        for i, j in self.network.edges:
            G[i, j, :] = self.network.edges[(i, j)]["G"]
        return G

    @property
    def Z(self):
        Z = np.zeros((self.NV, self.NV, NY, NY))
        for i, j in self.network.edges:
            Z[i, j, :] = self.network.edges[(i, j)]["Z"]
        return Z

    @property
    def B(self):
        return np.array(
            [self.network.nodes[i]["B"] for i in sorted(self.network.nodes)]
        )

    @property
    def X(self):
        return np.array(
            [self.network.nodes[i]["X"] for i in sorted(self.network.nodes)]
        )

    @property
    def H(self):
        return np.array(
            [self.network.nodes[i]["H"] for i in sorted(self.network.nodes)]
        )

    @property
    def A(self):
        return self.K / 5

    @property
    def Y_new(self):
        T = np.zeros(self.X.shape)
        for (i, k), _ in np.ndenumerate(T):
            T[i, k] = self.H[i, k](self.Z[:, i, :, k])
        return np.clip(self.X + T, 0, 1)

    def update_X(self, node, aspect, val):
        self.network.nodes[node]["X"][aspect] = val

    def update_Z(self, i, j, k, l, val):
        if (i, j) in self.network.edges:
            self.network.edges[(i, j)]["Z"][k][l] = val
