import networkx as nx

def build_custom_friend_network() -> nx.Graph:
    G = nx.Graph()
    people = [
        ("Aarav",  {"age": 22, "posts": 120, "interest": "tech"}),
        ("Bhavna", {"age": 24, "posts": 340, "interest": "art"}),
        ("Chirag", {"age": 21, "posts": 80,  "interest": "tech"}),
        ("Diya",   {"age": 23, "posts": 210, "interest": "music"}),
        ("Esha",   {"age": 25, "posts": 50,  "interest": "sports"}),
        ("Farhan", {"age": 22, "posts": 410, "interest": "tech"}),
        ("Gauri",  {"age": 26, "posts": 150, "interest": "art"}),
        ("Harsh",  {"age": 20, "posts": 90,  "interest": "music"}),
        ("Isha",   {"age": 24, "posts": 260, "interest": "sports"}),
        ("Jay",    {"age": 23, "posts": 180, "interest": "tech"}),
    ]
    G.add_nodes_from(people)
    edges = [
        ("Aarav","Bhavna",5),("Aarav","Chirag",8),("Aarav","Farhan",6),
        ("Bhavna","Diya",4),("Bhavna","Gauri",7),("Chirag","Farhan",9),
        ("Diya","Harsh",5),("Esha","Isha",6),("Farhan","Jay",3),
        ("Gauri","Isha",4),("Harsh","Jay",2),("Chirag","Jay",5),
        ("Aarav","Diya",2),("Esha","Gauri",3),
    ]
    for u, v, w in edges:
        G.add_edge(u, v, weight=w, years=w // 2 + 1)
    return G


def build_karate_club() -> nx.Graph:
    return nx.karate_club_graph()


def get_graph(name: str) -> nx.Graph:
    if name.startswith("Custom"):
        return build_custom_friend_network()
    return build_karate_club()
