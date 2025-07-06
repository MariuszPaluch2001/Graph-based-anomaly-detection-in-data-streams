import matplotlib.pyplot as plt
import matplotlib as mpl
import networkx as nx
from network import Network


def plot_scalarize(scal, threshold, service_number):
    plt.plot(scal)
    plt.axhline(y=threshold, color="r", linestyle="-")
    plt.title(f"Mikroserwis {service_number}")
    plt.xlabel("Czas")
    plt.ylabel("Wartość skalaryzacji")
    plt.show()


def plot_network(net: Network):
    G = net.network
    pos = nx.spring_layout(G)

    nx.draw_networkx_nodes(G, pos)
    nx.draw_networkx_edges(
        G,
        pos,
        # arrowstyle="->",
        # arrowsize=10,
        # width=2,
    )
    edge_labels = nx.get_edge_attributes(G, "K")
    nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels)
    nx.draw_networkx_labels(G, pos)

    ax = plt.gca()
    ax.set_axis_off()
    plt.show()
