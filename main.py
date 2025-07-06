import numpy as np
from network import Network
from aspects import Aspect, NY
from rpm import scalarize, detection
from load import load

NV, EDGES, LABELS, K, F, G, X, H, C = load(5)

# NV = 2
# REFERENCE_POINT = np.array([0.5, 0.5, 0.5])

n = Network(EDGES)

# NV = 5

REFERENCE_POINT = np.array([1.0, 1.0, 1.0])


n.set(K, F, G, C, X, H)

events = {}

Yold = np.nan * n.X
Y = n.Y_new

stime = np.uint32(0)

icnt = 0

MAX_SIM_TIME = 100
MAX_NOW_LOOPS = 100
EPS = 1e-3
THRESHOLD = 0.3
scal_results = []
anomaly_results = []
while True:
    icnt += 1
    print(f"ICNT: {icnt}")
    print(f"STIME: {stime}")
    if stime > MAX_SIM_TIME:
        print("Osiągnięto limit czasu symulowanego")
        break
    if icnt > MAX_NOW_LOOPS:
        print(f"Brak zbieżności stanu systemu w chwili t={stime}")
        break
    for (j, l), _ in np.ndenumerate(Y):
        delta = Y[j, l] - Yold[j, l]
        if np.abs(delta) < EPS:
            continue
        for (i, k), _ in np.ndenumerate(Y):
            z = n.A[i, j, k, l] * (Y[j, l] - C[i, j, k, l])
            if z != 0.0:
                if delta < 0:
                    t = stime + n.F[i, j, k, l]
                else:
                    t = stime + n.G[i, j, k, l]
                if t not in events:
                    events[t] = {}
                events[t][(i, j, k, l)] = z
    Yold = np.copy(Y)
    if not stime in events:
        if not any(events):
            break
        stime = min(events)
        icnt = 0
    for key, val in events[stime].items():
        i, j, k, l = key
        n.update_Z(i, j, k, l, val)

    Y = n.Y_new
    n.set_X(Y)
    res = scalarize(n.X, REFERENCE_POINT, 1e-1)
    print(res)
    out = detection(res, THRESHOLD)
    # print(out)
    scal_results.append(res)
    anomaly_results.append(out)
    del events[stime]

from plot import plot_scalarize, plot_network


scal_results = np.array(scal_results)
anomaly_results = np.array(anomaly_results)
from sklearn.metrics import precision_recall_fscore_support, accuracy_score

#plot_network(n)
print(f"Accuracy  , Precission  , Recall  , F1")
for node in [0, 1, 2]:
    #plot_scalarize(scal_results[:, node], THRESHOLD, node)
    acc = accuracy_score(LABELS[node], anomaly_results[:, node][: len(LABELS[node])])
    precission, recall, f1, _ = precision_recall_fscore_support(
        LABELS[node], anomaly_results[:, node][: len(LABELS[node])], average="macro", warn_for=[]
    )
    print(f"{node} & {acc:.3f} & {precission:.3f} & {recall:.3f} & {f1:.3f} \\\\")
    print("\hline")
