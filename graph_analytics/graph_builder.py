import random
from .data_loading import build_graph_from_edges

def generate_graph(num_nodes , density=0.2 , seed=None):  
  if num_nodes < 0 or not (0.0 <= density <= 1.0):
    raise ValueError("Enter a valid input")
  rng = random.Random(seed) 
  node_ids = list(range(1, num_nodes + 1))
  max_edges = num_nodes  * (num_nodes  - 1) // 2
  target_edges = int(density * max_edges)
  random_edges = set()
  if density > 0.5:
    all_edges = [
        (u, v, 1.0)
        for u in range(1, num_nodes + 1)
        for v in range(u + 1, num_nodes + 1)
    ]
    random_edges = rng.sample(all_edges, target_edges)
  else:
        
    while len(random_edges) < target_edges :
        x,y = sorted([rng.randint(1,num_nodes ),rng.randint(1,num_nodes )])
        if x == y :
          continue
        random_edges.add((x,y,1.0)) 
  return  build_graph_from_edges(node_ids, random_edges) 




