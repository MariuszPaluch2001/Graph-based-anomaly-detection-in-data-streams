import json
import numpy as np
import os
from aspects import NY

PATH = "./scenario/"


def load(scenario):
    with open(os.path.join(PATH, f"case{scenario}.json"), "r") as f:
        data = json.load(f)

        print(f"{'-'*100}\nDescription: {data['DESCRIPTION']}\n{'-'*100}")

        NV = int(data["NV"])

        assert NV > 0

        EDGES = np.array(data["EDGES"])
        assert np.unique(np.array(EDGES).flatten()).__len__() == NV

        LABELS = dict()

        for node in data["LABELS"]["NODES"].keys():
            length = data["LABELS"]["NODES"][node]["LEN"]
            label_array = np.zeros(length)
            for range in data["LABELS"]["NODES"][node]["ANOMALIES"]:
                a, b = range
                assert a >= 0 and b < length
                label_array[a:b] = 1
                LABELS[int(node)] = label_array
        K = np.zeros((NV, NV, NY, NY))

        for d in data["K"]:
            i, j, k, l, val = d["from"], d["to"], d["a_from"], d["a_to"], d["val"]
            K[i, j, k, l] = val

        assert K.shape == (NV, NV, NY, NY)

        C = np.ones((NV, NV, NY, NY))

        for d in data["C"]:
            i, j, k, l, val = d["from"], d["to"], d["a_from"], d["a_to"], d["val"]
            C[i, j, k, l] = val

        assert C.shape == (NV, NV, NY, NY)

        F = np.zeros((NV, NV, NY, NY))

        for d in data["F"]:
            i, j, k, l, val = d["from"], d["to"], d["a_from"], d["a_to"], d["val"]
            F[i, j, k, l] = val

        assert F.shape == (NV, NV, NY, NY)

        G = np.zeros((NV, NV, NY, NY))

        for d in data["G"]:
            i, j, k, l, val = d["from"], d["to"], d["a_from"], d["a_to"], d["val"]
            G[i, j, k, l] = val

        assert G.shape == (NV, NV, NY, NY)

        X = np.array(data["X"])

        assert X.shape == (NV, NY)

        H = np.ndarray(X.shape, dtype=object)

        for idx, val in np.ndenumerate(np.array(data["H"])):
            match val:
                case "sum":
                    H[idx] = np.sum
                case "mean":
                    H[idx] = np.mean

        assert H.shape == (NV, NY)

        return NV, EDGES, LABELS, K, F, G, X, H, C


if __name__ == "__main__":
    NV, EDGES, K, F, G, X, _, C = load(0)
    from aspects import Aspect, NY

    NV = 2
    REFERENCE_POINT = np.array([0.5, 0.5, 0.5])

    K2 = np.zeros(K.shape, dtype=np.uint32)

    K2[1, 0, Aspect.A, Aspect.A] = 5
    K2[0, 1, Aspect.A, Aspect.A] = 1
    print(K)
    print(K2)
