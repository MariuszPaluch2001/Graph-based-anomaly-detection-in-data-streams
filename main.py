import numpy as np
from network import Network
from aspects import NY, Aspect
from plot import plot_scalarize, plot_structure
from sklearn.metrics import precision_recall_fscore_support, accuracy_score
from rpm import scalarize, detection
from load import load
import itertools
import logging
import argparse
from typing import List, Tuple


def save_detection(
    point: np.ndarray,
    reference_point: np.ndarray,
    eps: float,
    thr: float,
    As: List,
    Is: List,
    Cs: List,
    scal_results: List,
    anomaly_results: List,
):
    As.append(point[:, Aspect.A])
    Is.append(point[:, Aspect.I])
    Cs.append(point[:, Aspect.C])
    scal = scalarize(point, reference_point, eps)

    logger.info(f"Scalarize: {scal}")

    anom = detection(scal, thr)

    logger.info(f"Anomalies: {anom}")

    scal_results.append(scal)
    anomaly_results.append(anom)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(prog="Microservice simulation")

    parser.add_argument("-s", "--scenario", type=int)
    parser.add_argument(
        "-c", "--criteria", default="security", choices=["security", "structure"]
    )
    parser.add_argument("-e", "--epsilon", type=float, default=1e-3)
    parser.add_argument("-t", "--threshold", type=float, default=0.6)

    args = parser.parse_args()

    logger = logging.getLogger(__name__)

    logging.basicConfig(filename="results/sim.log", filemode="w", level=logging.INFO)

    logger.info("Simulation start")
    logger.info(f"Scenario: {args.scenario}")
    logger.info(f"Epsilon: {args.epsilon}")
    logger.info(f"Criteria: {args.criteria}")
    logger.info(f"Threshold: {args.threshold}")

    EPS = args.epsilon
    THRESHOLD = args.threshold

    NODES, EDGES, SIM_TIME, LABELS, X, H, C = load(args.scenario)

    match args.criteria:
        case "security":
            REFERENCE_POINT = np.array([1.0, 1.0, 1.0])
        case "structure":
            REFERENCE_POINT = np.array([1.0, 1.0, 1.0, 0.0, 0.0])

    n = Network(EDGES, NODES, X, H)

    events = {}

    X_old = np.nan * n.X

    stime = np.uint32(0)

    As, Is, Cs, Ins, Ous, scal_results, anomaly_results = [], [], [], [], [], [], []

    match args.criteria:
        case "security":
            POINT = n.X
        case "structure":
            POINT = np.column_stack((n.X, n.local_centrality, n.in_centrality))

    save_detection(
        POINT,
        REFERENCE_POINT,
        EPS,
        THRESHOLD,
        As,
        Is,
        Cs,
        scal_results,
        anomaly_results,
    )

    if args.criteria == "structure":
        Ins.append(POINT[:, 3])
        Ous.append(POINT[:, 4])

    while stime < SIM_TIME:
        logger.info(f"STIME: {stime}")
        for i, j in n.connections:
            for k, l in itertools.product(range(0, NY), range(0, NY)):
                delta = n.X[j, l] - X_old[j, l]

                z = n.A[i, j, k, l] * (n.X[i, l] - C[l])
                if z != 0.0:
                    if delta < 0:
                        t = stime + n.F[i, j, k, l]
                    else:
                        t = stime + n.G[i, j, k, l]

                    if t not in events:
                        events[t] = {}

                    events[t][(i, j, k, l)] = z

                    logger.info(
                        f"NEW EVENT - Time: {t}, From: {i}, To: {j}, Aspect_From: {k}, Aspect_To: {l}, Val: {z}"
                    )

        for key, val in events.get(stime, {}).items():
            i, j, k, l = key
            n.update_Z(i, j, k, l, val)

        events.pop(stime, None)

        X_old = np.copy(n.X)
        n.X = n.X_new

        match args.criteria:
            case "security":
                POINT = n.X
            case "structure":
                POINT = np.column_stack((n.X, n.local_centrality, n.in_centrality))

        logger.info(f"POINT:\n\tA\tI\tC\tout\tin\n{POINT}")

        save_detection(
            POINT,
            REFERENCE_POINT,
            EPS,
            THRESHOLD,
            As,
            Is,
            Cs,
            scal_results,
            anomaly_results,
        )

        if args.criteria == "structure":
            Ins.append(POINT[:, 3])
            Ous.append(POINT[:, 4])

        stime += 1

        n.snapshot(stime)

    scal_results = np.array(scal_results)
    anomaly_results = np.array(anomaly_results)
    As = np.array(As)
    Is = np.array(Is)
    Cs = np.array(Cs)
    Ins = np.array(Ins)
    Ous = np.array(Ous)

    logger.info(f"Accuracy  , Precission  , Recall  , F1")
    for node in NODES:
        plot_scalarize(
            scal_results[:, node],
            As[:, node],
            Is[:, node],
            Cs[:, node],
            THRESHOLD,
            node,
        )
        if args.criteria == "structure":
            plot_structure(Ous[:, node], Ins[:, node], node)

        acc = accuracy_score(
            LABELS[node], anomaly_results[:, node][: len(LABELS[node])]
        )
        precission, recall, f1, _ = precision_recall_fscore_support(
            LABELS[node],
            anomaly_results[:, node][: len(LABELS[node])],
            average="macro",
            warn_for=[],
        )
        logger.info(
            f"{node} & {acc:.3f} & {precission:.3f} & {recall:.3f} & {f1:.3f} \\\\"
        )
        logger.info("\hline")
