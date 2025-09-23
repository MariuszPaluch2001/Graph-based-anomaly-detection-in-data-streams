import matplotlib.pyplot as plt
import matplotlib as mpl
import networkx as nx
from network import Network


def plot_scalarize(scal, As, Is, Cs, threshold, service_number):
    plt.plot(scal, label="Scal")
    plt.axhline(y=threshold, color="r", linestyle="-", label="Thr")
    plt.plot(As, label="A")
    plt.plot(Is, label="I")
    plt.plot(Cs, label="C")
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')    
    plt.subplots_adjust(right=0.80)
    plt.title(f"Mikroserwis {service_number}")
    plt.xlabel("Czas")
    plt.ylabel("Wartość skalaryzacji")
    plt.savefig(f"results/scal-{service_number}.png")
    plt.clf()

def plot_structure(loc_centr, in_centr, service_number):
    ax = plt.gca()
    ax.set_ylim([0, 1])
    plt.plot(loc_centr, label="C_in")
    plt.plot(in_centr, label="C_r")
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')    
    plt.subplots_adjust(right=0.80)
    plt.title(f"Mikroserwis {service_number}")
    plt.xlabel("Czas")
    plt.ylabel("Wartość aspektu")
    plt.savefig(f"results/structure-{service_number}.png")
    plt.clf()
    
def plot_network(net: Network):
    G = net.graph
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
