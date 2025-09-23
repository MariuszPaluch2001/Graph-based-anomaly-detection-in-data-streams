import json
import numpy as np
import os
from aspects import NY
import logging

logger = logging.getLogger(__name__)

PATH = "./scenario/"


def load(scenario):
    with open(os.path.join(PATH, f"case{scenario}.json"), "r") as f:
        data = json.load(f)

        logger.info(f"\n{'-'*100}\nDescription: {data['DESCRIPTION']}\n{'-'*100}")

        NV = int(data["NV"])

        assert NV > 0

        EDGES = data["EDGES"]

        SIM_TIME = data["SIM_TIME"]

        NODES = np.array(data["NODES"])

        C = np.array(data["C"])

        LABELS = dict()

        for node in data["LABELS"]["NODES"].keys():
            label_array = np.zeros(SIM_TIME)
            for range in data["LABELS"]["NODES"][node]["ANOMALIES"]:
                a, b = range
                assert a >= 0 and b < SIM_TIME
                label_array[a:b] = 1

            LABELS[int(node)] = label_array

        X = np.array(data["X"])

        assert X.shape == (NV, NY)

        H = np.ndarray(X.shape, dtype=object)

        for idx, val in np.ndenumerate(np.array(data["H"])):
            match val:
                case "sum":
                    H[idx] = np.sum
                case "mean":
                    H[idx] = lambda x: (0 if not x.any() else np.mean(x, where=x != 0))
                case "max":
                    H[idx] = lambda x: np.count_nonzero(x) * np.min(x)

        assert H.shape == (NV, NY)

        return NODES, EDGES, SIM_TIME, LABELS, X, H, C
