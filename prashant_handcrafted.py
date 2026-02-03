import networkx as nx
import numpy as np
import pymetis
import kahip as kahip
import nltk
from nltk.corpus import wordnet as wn
import random
import time
import requests
import tarfile
import io
import pickle
import os
import warnings
import sys

warnings.filterwarnings("ignore")

# --- Setup WordNet ---
try:
    wn.all_synsets('n')
except LookupError:
    print("Downloading WordNet...")
    nltk.download('wordnet', quiet=True)

# ==============================================================================
# PART 1: DATA LOADERS
# ==============================================================================

def build_wordnet_graph():
    print("Building WordNet graph...")
    G = nx.DiGraph()
    for synset in wn.all_synsets('n'):
        u = synset.name()
        G.add_node(u)
        for hypernym in synset.hypernyms():
            G.add_edge(u, hypernym.name())
    print(f"WordNet stats: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges.")
    return G

def build_cora_graph():
    print("\nLoading Cora Citation Network...")
    url = "https://linqs-data.soe.ucsc.edu/public/lbc/cora.tgz"
    try:
        response = requests.get(url)
        with tarfile.open(fileobj=io.BytesIO(response.content), mode="r:gz") as tar:
            cites_file = tar.extractfile("cora/cora.cites")
            content = cites_file.read().decode('utf-8')
            G = nx.DiGraph()
            for line in content.strip().split('\n'):
                parts = line.split('\t')
                if len(parts) < 2: continue
                G.add_edge(parts[0], parts[1])
            print(f"Cora stats: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges.")
            return G
    except Exception as e:
        print(f"Failed to load Cora: {e}")
        return None

def build_gene_ontology_graph():
    print("\nLoading Gene Ontology (GO)...")
    url = "http://purl.obolibrary.org/obo/go/go-basic.obo"
    try:
        response = requests.get(url)
        content = response.content.decode('utf-8')
        G = nx.DiGraph()
        current_term = None
        for line in content.split('\n'):
            line = line.strip()
            if line == "[Term]": current_term = None
            elif line.startswith("id: GO:"): current_term = line.split('id: ')[1]
            elif line.startswith("is_a:") and current_term:
                G.add_edge(current_term, line.split('is_a: ')[1].split(' !')[0])
        if len(G) > 0:
            largest = max(nx.weakly_connected_components(G), key=len)
            G = G.subgraph(largest).copy()
        print(f"GO stats: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges.")
        return G
    except Exception as e:
        print(f"Failed to load GO: {e}")
        return None

# ==============================================================================
# PART 2: SEPARATOR ORACLES (DEBUGGED)
# ==============================================================================

def _refine_edge_cut_to_vertex_separator(G_sub, P0, P1):
    """Helper: Converts Edge Cut (P0, P1) into Min Vertex Separator S."""
    if not P0 or not P1:
        nodes = list(G_sub.nodes())
        return {nodes[0]}, set(nodes[1:]), set()

    cut_edges = []
    for u in P0:
        for v in G_sub.successors(u):
            if v in P1: cut_edges.append((u, v))
        for v in G_sub.predecessors(u):
            if v in P1: cut_edges.append((u, v))

    if not cut_edges: return set(), P0, P1

    B_graph = nx.Graph()
    B_graph.add_edges_from(cut_edges)
    top = {n for n in B_graph.nodes() if n in P0}

    try:
        S = nx.bipartite.minimum_vertex_cover(B_graph, top)
    except:
        match = nx.bipartite.maximum_matching(B_graph, top)
        S = nx.bipartite.to_vertex_cover(B_graph, match, top)

    return S, P0 - S, P1 - S

def separator_metis_vc(G_sub):
    """Oracle 1: PyMetis (Fast Edge Cut) -> Min Vertex Cover."""
    nodes = list(G_sub.nodes())

    # Check Disconnected
    U = G_sub.to_undirected()
    if not nx.is_connected(U):
        comps = sorted(list(nx.connected_components(U)), key=len, reverse=True)
        A, B = set(), set()
        la, lb = 0, 0
        for c in comps:
            if la <= lb: A.update(c); la += len(c)
            else: B.update(c); lb += len(c)
        return set(), A, B

    if len(nodes) < 3:
        mid = len(nodes) // 2
        return {nodes[mid]}, set(nodes[:mid]), set(nodes[mid+1:])

    node_map = {n: i for i, n in enumerate(nodes)}
    rev_map = {i: n for i, n in enumerate(nodes)}
    adj = []
    for i in range(len(nodes)):
        u = rev_map[i]
        neighbors = set()
        for n in nx.all_neighbors(G_sub, u):
            if n in node_map: neighbors.add(node_map[n])
        adj.append(np.array(list(neighbors), dtype=np.int64))

    best_cut = None
    best_parts = None
    for trial in range(5):
        # Shuffle node ordering to get different partitions
        perm = np.random.permutation(len(nodes))
        perm_adj = [None] * len(nodes)
        fwd = {perm[i]: i for i in range(len(nodes))}
        for old_i in range(len(nodes)):
            new_i = fwd[old_i]
            perm_adj[new_i] = np.array([fwd[nb] for nb in adj[old_i]], dtype=np.int64)
        try:
            cut, parts = pymetis.part_graph(2, adjacency=perm_adj)
        except:
            continue
        # Unpermute
        orig_parts = [0] * len(nodes)
        for new_i in range(len(nodes)):
            orig_parts[perm[new_i]] = parts[new_i]
        if best_cut is None or cut < best_cut:
            best_cut = cut
            best_parts = orig_parts

    if best_parts is None:
        mid = len(nodes) // 2
        return {nodes[mid]}, set(nodes[:mid]), set(nodes[mid+1:])

    P0 = {rev_map[i] for i, p in enumerate(best_parts) if p == 0}
    P1 = {rev_map[i] for i, p in enumerate(best_parts) if p == 1}

    return _refine_edge_cut_to_vertex_separator(G_sub, P0, P1)

def separator_kahip_vc(G_sub, imbalance=0.03, mode=2, seed=0, trials=5):
    """Oracle 2: KaHIP (Fast Edge Cut) -> Min Vertex Cover (best over trials)."""
    if kahip is None:
        raise RuntimeError("KaHIP not available. Install with `pip install kahip`.")

    nodes = list(G_sub.nodes())

    # Check Disconnected
    U = G_sub.to_undirected()
    if not nx.is_connected(U):
        comps = sorted(list(nx.connected_components(U)), key=len, reverse=True)
        A, B = set(), set()
        la, lb = 0, 0
        for c in comps:
            if la <= lb: A.update(c); la += len(c)
            else: B.update(c); lb += len(c)
        return set(), A, B

    if len(nodes) < 3:
        mid = len(nodes) // 2
        return {nodes[mid]}, set(nodes[:mid]), set(nodes[mid+1:])

    node_map = {n: i for i, n in enumerate(nodes)}
    rev_map = {i: n for i, n in enumerate(nodes)}

    xadj = [0]
    adjncy = []
    adjcwgt = []
    for u in nodes:
        neighbors = set()
        for n in nx.all_neighbors(G_sub, u):
            if n in node_map and n != u:
                neighbors.add(node_map[n])
        neigh_list = list(neighbors)
        adjncy.extend(neigh_list)
        adjcwgt.extend([1] * len(neigh_list))
        xadj.append(len(adjncy))

    vwgt = [1] * len(nodes)

    best_sep = None
    best_cut = None
    best_parts = None
    for trial in range(trials):
        try:
            cut, parts = kahip.kaffpa(
                vwgt, xadj, adjcwgt, adjncy,
                2, imbalance, 1, seed + trial, mode
            )
        except Exception:
            continue
        P0 = {rev_map[i] for i, p in enumerate(parts) if p == 0}
        P1 = {rev_map[i] for i, p in enumerate(parts) if p == 1}
        S, A_nodes, B_nodes = _refine_edge_cut_to_vertex_separator(G_sub, P0, P1)
        if best_sep is None or len(S) < len(best_sep) or (len(S) == len(best_sep) and cut < best_cut):
            best_sep = S
            best_cut = cut
            best_parts = (A_nodes, B_nodes)

    if best_sep is None:
        mid = len(nodes) // 2
        return {nodes[mid]}, set(nodes[:mid]), set(nodes[mid+1:])

    return best_sep, best_parts[0], best_parts[1]

# ==============================================================================
# PART 3: EMBEDDING & BASELINE
# ==============================================================================

def recursive_embed(G, full_G, oracle_func, depth=0):
    if len(G) <= 1:
        if len(G) == 1:
            n = list(G.nodes())[0]
            return {n: {'a': np.array([1.]), 'b': np.array([1.])}}, 1, 1.0
        return {}, 0, 0.0

    S, A_nodes, B_nodes = oracle_func(G)

    emb_A, dim_A, norm_A = recursive_embed(G.subgraph(list(A_nodes)).copy(), full_G, oracle_func, depth+1)
    emb_B, dim_B, norm_B = recursive_embed(G.subgraph(list(B_nodes)).copy(), full_G, oracle_func, depth+1)

    dim_rec = max(dim_A, dim_B)
    scale_A = max(1.0, norm_A)
    scale_B = max(1.0, norm_B)
    M1, M2 = 100.0, 20.0

    S_in, S_out = {}, {}
    for s in S:
        S_in[s] = nx.ancestors(full_G, s) | {s} if s in full_G else set()
        S_out[s] = nx.descendants(full_G, s) | {s} if s in full_G else set()

    sorted_S = sorted(list(S))
    embeddings = {}
    current_max = 0.0

    for u in list(A_nodes) + list(B_nodes) + list(S):
        va_rec, vb_rec = np.zeros(dim_rec), np.zeros(dim_rec)
        if u in emb_A:
            d = len(emb_A[u]['a'])
            va_rec[:d] = emb_A[u]['a'] / scale_A
            vb_rec[:d] = emb_A[u]['b'] / scale_A
        elif u in emb_B:
            d = len(emb_B[u]['a'])
            va_rec[:d] = emb_B[u]['a'] / scale_B
            vb_rec[:d] = emb_B[u]['b'] / scale_B

        va_sep, vb_sep = np.zeros(2), np.zeros(2)
        if u in A_nodes: va_sep[0]=1; vb_sep[1]=-M1
        elif u in B_nodes: va_sep[1]=1; vb_sep[0]=-M1

        va_conn, vb_conn = np.zeros(len(S)), np.zeros(len(S))
        for i, s in enumerate(sorted_S):
            if u in S_in[s]: va_conn[i] = M2
            if u in S_out[s]: vb_conn[i] = M2

        fa = np.concatenate([va_rec, va_sep, va_conn])
        fb = np.concatenate([vb_rec, vb_sep, vb_conn])
        embeddings[u] = {'a': fa, 'b': fb}
        current_max = max(current_max, np.linalg.norm(fa), np.linalg.norm(fb))

    return embeddings, dim_rec + 2 + len(S), current_max

def handcrafted_embed(G, target_dim=64):
    nodes = list(G.nodes())
    node_to_idx = {n: i for i, n in enumerate(nodes)}
    n_nodes = len(nodes)
    start_t = time.time()

    raw_X = np.random.randn(n_nodes, target_dim).astype(np.float32)
    norms = np.linalg.norm(raw_X, axis=1, keepdims=True)
    X = raw_X / norms

    Q = np.zeros_like(X)
    for i, u in enumerate(nodes):
        relevant_docs = nx.descendants(G, u) | {u}
        indices = [node_to_idx[r] for r in relevant_docs]
        if indices:
            vec_sum = np.sum(X[indices], axis=0)
            Q[i] = vec_sum

    q_norms = np.linalg.norm(Q, axis=1, keepdims=True)
    Q = Q / (q_norms + 1e-9)
    print(f"  -> DeepMind (d={target_dim}) finished in {time.time()-start_t:.4f}s")

    embeddings = {}
    for i, u in enumerate(nodes):
        embeddings[u] = {'a': Q[i], 'b': X[i]}
    return embeddings

def evaluate_embedding(name, G, embeddings):
    print(f"   [Eval] {name}")
    nodes = list(embeddings.keys())

    # Binary Accuracy
    pos, neg = 0, 0
    count = 0
    while count < 500:
        u = random.choice(nodes)
        try: d = list(nx.descendants(G, u))
        except: continue
        if d:
            v = random.choice(d)
            if v in embeddings and np.dot(embeddings[u]['a'], embeddings[v]['b']) > 0: pos += 1
            count += 1
    count = 0
    while count < 500:
        u, v = random.sample(nodes, 2)
        if not nx.has_path(G, u, v):
            if np.dot(embeddings[u]['a'], embeddings[v]['b']) <= 0: neg += 1
            count += 1
    acc = (pos + neg) / 1000
    print(f"     -> Binary Acc: {acc*100:.1f}%")

    # Recall@k
    mat_b = np.array([embeddings[n]['b'] for n in nodes])
    recalls = []
    candidates = [n for n in nodes if G.out_degree(n) > 0]
    queries = random.sample(candidates, min(200, len(candidates)))

    for q in queries:
        true_targets = nx.descendants(G, q) | {q}
        k = len(true_targets)
        scores = np.dot(mat_b, embeddings[q]['a'])
        if k < len(nodes): top_k_indices = np.argpartition(scores, -k)[-k:]
        else: top_k_indices = np.arange(len(nodes))
        retrieved = {nodes[i] for i in top_k_indices}
        correct = len(retrieved.intersection(true_targets))
        recalls.append(correct / k if k > 0 else 1.0)

    print(f"     -> Recall@k:   {np.mean(recalls)*100:.1f}%")

# ==============================================================================
# PART 4: MAIN
# ==============================================================================

if __name__ == "__main__":

    datasets = [
        ("WordNet", build_wordnet_graph), # Added WordNet back
        ("Cora", build_cora_graph),
        ("Gene Ontology", build_gene_ontology_graph),
    ]

    # datasets = [
        # ("WordNet", build_wordnet_graph), # Added WordNet back
    # ]

    oracles = []
    # oracles = [("PyMetis+VC", separator_metis_vc)]
    if kahip is not None:
        oracles.append(("KaHIP+VC", separator_kahip_vc))
    else:
        print("KaHIP not available; skipping KaHIP+VC oracle.")

    os.makedirs("embeddings_output", exist_ok=True)

    for data_name, builder in datasets:
        print("\n" + "="*60)
        print(f"BENCHMARK: {data_name}")
        print("="*60)

        G = builder()
        if G is None: continue

        # A. Compare Oracles
        print("\n--- Comparing Separator Oracles ---")
        best_dim = float('inf')

        for oracle_name, oracle_func in oracles:
            print(f"\n>> Oracle: {oracle_name}")
            start_t = time.time()
            try:
                emb, dim, _ = recursive_embed(G, G, oracle_func)
                t = time.time() - start_t
                print(f"   Dimension: {dim} | Time: {t:.2f}s")
                evaluate_embedding(f"{data_name} ({oracle_name})", G, emb)
                if dim < best_dim: best_dim = dim
            except Exception as e:
                print(f"   Failed: {e}")

        # B. Baseline DeepMind Scaling
        # print(f"\n--- Baseline Scaling (Targeting < {best_dim} dims?) ---")
        # baseline_dims = [64, 128, 256, 512, 1024, 2048]

        # for d in baseline_dims:
        #     print(f"\n>> DeepMind Handcrafted (d={d})")
        #     emb_dm = handcrafted_embed(G, target_dim=d)
        #     evaluate_embedding(f"Baseline {d}d", G, emb_dm)

    print("\nAll benchmarks complete.")
