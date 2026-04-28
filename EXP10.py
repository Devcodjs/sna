import networkx as nx
import matplotlib.pyplot as plt
import random

# ----------- Create Graph -----------
G = nx.erdos_renyi_graph(50, 0.05, seed=42)

# ----------- Common Setup -----------
steps = 15
initial_infected = [0]

# ----------- SI Model -----------
def SI_model(G):
    infected = set(initial_infected)
    infected_count = []

    for _ in range(steps):
        new_infected = set(infected)
        for node in infected:
            for neighbor in G.neighbors(node):
                if neighbor not in infected and random.random() < 0.3:
                    new_infected.add(neighbor)
        infected = new_infected
        infected_count.append(len(infected))

    return infected_count

# ----------- SIS Model -----------
def SIS_model(G):
    infected = set(initial_infected)
    infected_count = []

    for _ in range(steps):
        new_infected = set()
        for node in G.nodes():
            if node in infected:
                if random.random() < 0.7:
                    new_infected.add(node)
            else:
                for neighbor in G.neighbors(node):
                    if neighbor in infected and random.random() < 0.3:
                        new_infected.add(node)
                        break
        infected = new_infected
        infected_count.append(len(infected))

    return infected_count

# ----------- SIR Model -----------
def SIR_model(G):
    infected = set(initial_infected)
    recovered = set()
    infected_count = []

    for _ in range(steps):
        new_infected = set()
        new_recovered = set()

        for node in infected:
            for neighbor in G.neighbors(node):
                if neighbor not in infected and neighbor not in recovered:
                    if random.random() < 0.3:
                        new_infected.add(neighbor)

            if random.random() < 0.5:
                new_recovered.add(node)

        infected = (infected | new_infected) - new_recovered
        recovered |= new_recovered

        infected_count.append(len(infected))

    return infected_count

# ----------- Linear Cascade (LC) -----------
def LC_model(G):
    active = set(initial_infected)
    activated_count = []

    for _ in range(steps):
        new_active = set(active)
        for node in active:
            for neighbor in G.neighbors(node):
                if neighbor not in active and random.random() < 0.2:
                    new_active.add(neighbor)
        active = new_active
        activated_count.append(len(active))

    return activated_count

# ----------- Run Models -----------
si = SI_model(G)
sis = SIS_model(G)
sir = SIR_model(G)
lc = LC_model(G)

# ----------- Plot -----------
plt.figure(figsize=(10,6))

plt.plot(si, label="SI Model")
plt.plot(sis, label="SIS Model")
plt.plot(sir, label="SIR Model")
plt.plot(lc, label="Linear Cascade")

plt.xlabel("Time Steps")
plt.ylabel("Number of Infected Nodes")
plt.title("Information Diffusion Models Comparison")
plt.legend()
plt.grid()

plt.show()