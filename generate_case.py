import numpy as np
from network import Network
from aspects import Aspect, NY

NV = 5

REFERENCE_POINT = np.array([0.5, 0.5, 0.5])

n = Network(
    [
        (1, 0),
        (3, 1),
        (4, 0),
        (4, 1),
        (4, 2)
    ]
)

K = np.zeros((n.NV, n.NV, NY, NY))
F = np.zeros(K.shape, dtype=np.uint32)
G = np.zeros(K.shape, dtype=np.uint32)
C = np.ones(K.shape)
X = np.zeros((NV, NY))
H = np.ndarray(X.shape, dtype=object)

for idx, _ in np.ndenumerate(H):
    H[idx] = np.sum

X[0, Aspect.A] = 0.9
X[0, Aspect.I] = 0.92
X[0, Aspect.C] = 0.91

X[1, Aspect.A] = 0.98
X[1, Aspect.I] = 0.89
X[1, Aspect.C] = 0.95

X[2, Aspect.A] = 0.99
X[2, Aspect.I] = 0.95
X[2, Aspect.C] = 0.92

X[3, Aspect.A] = 0.91
X[3, Aspect.I] = 0.88
X[3, Aspect.C] = 0.91

X[4, Aspect.A] = 0.95
X[4, Aspect.I] = 0.96
X[4, Aspect.C] = 0.91

# v0 ---(AxA)---> v1
K[1, 0, Aspect.I, Aspect.A] = -5
K[1, 0, Aspect.I, Aspect.I] = -5
K[1, 0, Aspect.C, Aspect.C] = -5

K[3, 1, Aspect.A, Aspect.A] = -5
K[3, 1, Aspect.I, Aspect.I] = -5
K[3, 1, Aspect.C, Aspect.C] = -5

K[4, 0, Aspect.A, Aspect.A] = 4
K[4, 0, Aspect.I, Aspect.I] = 4
K[4, 0, Aspect.C, Aspect.C] = 6

K[4, 1, Aspect.A, Aspect.A] = 6
K[4, 1, Aspect.I, Aspect.I] = 2
K[4, 1, Aspect.C, Aspect.C] = 5

K[4, 2, Aspect.A, Aspect.A] = 1
K[4, 2, Aspect.I, Aspect.I] = 6
K[4, 2, Aspect.C, Aspect.C] = 7

#---------------------------------


F[4, 0, Aspect.A, Aspect.A] = 1
F[4, 0, Aspect.I, Aspect.I] = 3
F[4, 0, Aspect.C, Aspect.C] = 4

F[4, 1, Aspect.A, Aspect.A] = 2
F[4, 1, Aspect.I, Aspect.I] = 3
F[4, 1, Aspect.C, Aspect.C] = 2

F[4, 2, Aspect.A, Aspect.A] = 2
F[4, 2, Aspect.I, Aspect.I] = 3
F[4, 2, Aspect.C, Aspect.C] = 3

#-----------------------------------

G[1, 0, Aspect.I, Aspect.A] = 3
G[1, 0, Aspect.I, Aspect.I] = 2
G[1, 0, Aspect.C, Aspect.C] = 4

G[3, 1, Aspect.A, Aspect.A] = 3
G[3, 1, Aspect.I, Aspect.I] = 4
G[3, 1, Aspect.C, Aspect.C] = 3


print(K)
print("-"*30)
print(F)
print("-"*30)
print(G)
print("-"*30)
print(C)
print("-"*30)
print(X)
print("-"*30)
print(H)
