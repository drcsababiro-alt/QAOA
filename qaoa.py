

import os, json, math, time, argparse
from dataclasses import dataclass
from typing import List, Tuple, Dict, Any, Optional

import numpy as np
import networkx as nx
from scipy.optimize import minimize

try:
    import pandas as pd
except Exception:
    pd = None

# ================= QAOA core ==================

def apply_rx_layer_inplace(psi: np.ndarray, beta: float, n: int) -> None:
    cos = math.cos(beta); sin = math.sin(beta)
    N = psi.shape[0]
    for q in range(n):
        step = 1 << q; block = step << 1
        for base in range(0, N, block):
            i = base; j = base + step
            for _ in range(step):
                a = psi[i]; c = psi[j]
                psi[i] = cos * a - 1j * sin * c
                psi[j] = -1j * sin * a + cos * c
                i += 1 
                j += 1

def qaoa_state_from_Cdiag(C_diag: np.ndarray, gammas: np.ndarray, betas: np.ndarray) -> np.ndarray:
    assert len(gammas) == len(betas)
    p = len(gammas); n = int(math.log2(C_diag.shape[0])); N = 1 << n
    psi = np.ones(N, dtype=np.complex128) / math.sqrt(N)  # |+>^n
    for t in range(p):
        psi *= np.exp(-1j * gammas[t] * C_diag)
        apply_rx_layer_inplace(psi, betas[t], n)
    return psi

def expected_cost(psi: np.ndarray, C_diag: np.ndarray) -> float:
    probs = np.abs(psi)**2
    return float(np.dot(probs, C_diag))

def zz_correlations(psi: np.ndarray) -> np.ndarray:
    n = int(math.log2(psi.shape[0])); N = 1 << n
    probs = np.abs(psi)**2; idx = np.arange(N, dtype=np.uint64)
    z = np.empty((n, N), dtype=np.int8)
    for i in range(n):
        bi = ((idx >> i) & 1).astype(np.int8)
        z[i] = (1 - 2*bi).astype(np.int8)
    corr = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        zi = z[i].astype(np.int16)
        for j in range(n):
            corr[i, j] = float(np.dot(probs, zi * z[j].astype(np.int16)))
    return corr

# ============ Problem encodings (diagonal spectra) ==============

def maxcut_C_diag(n: int, edges: List[Tuple[int,int]]) -> np.ndarray:
    N = 1 << n; idx = np.arange(N, dtype=np.uint64)
    C = np.zeros(N, dtype=np.float64)
    for (i,j) in edges:
        bi = (idx >> i) & 1; bj = (idx >> j) & 1
        C += (bi ^ bj)
    return C

def tseitin_C_diag(G: nx.Graph) -> np.ndarray:
    edges = [tuple(sorted(e)) for e in G.edges()]
    m = len(edges); N = 1 << m
    edge_index = {e:i for i,e in enumerate(edges)}
    inc = {v: [edge_index[tuple(sorted((v,u)))] for u in G.neighbors(v)]
           for v in G.nodes()}
    idx = np.arange(N, dtype=np.uint64)
    violations = np.zeros(N, dtype=np.float64)
    for v in G.nodes():
        E = inc[v]
        if not E: continue
        z_prod = np.ones(N, dtype=np.int8)
        for e_idx in E:
            be = ((idx >> e_idx) & 1).astype(np.int8)
            z = (1 - 2*be).astype(np.int8)
            z_prod = (z_prod * z).astype(np.int8)
        s_v = np.int8(1 if G.nodes[v].get('charge', 0) == 0 else -1)
        term = (1 - s_v * z_prod).astype(np.int16) / 2.0
        violations += term
    reward = G.number_of_nodes() - violations
    return reward

Clause = List[Tuple[int, bool]]  # (var_index, is_negated)

def random_k_sat(n_vars: int, m_clauses: int, k: int, seed: int = 0) -> List[Clause]:
    rng = np.random.RandomState(seed); clauses: List[Clause] = []
    for _ in range(m_clauses):
        vars_ = rng.choice(n_vars, size=k, replace=False)
        negs = rng.randint(0, 2, size=k).astype(bool)
        clause: Clause = [(int(v), bool(negs[i])) for i, v in enumerate(vars_)]
        seen = {}; taut = False
        for v, neg in clause:
            if v in seen and seen[v] != neg: taut = True; break
            seen[v] = neg
        if taut:
            vars_ = rng.choice(n_vars, size=k, replace=False)
            negs = rng.randint(0, 2, size=k).astype(bool)
            clause = [(int(v), bool(negs[i])) for i, v in enumerate(vars_)]
        clauses.append(clause)
    return clauses

def max_k_sat_C_diag(n_vars: int, clauses: List[Clause]) -> np.ndarray:
    N = 1 << n_vars; idx = np.arange(N, dtype=np.uint64)
    C = np.zeros(N, dtype=np.float64)
    bits = np.empty((n_vars, N), dtype=np.int8)
    for i in range(n_vars):
        bits[i] = ((idx >> i) & 1).astype(np.int8)
    for clause in clauses:
        sat = np.zeros(N, dtype=np.int8)
        for (v, is_neg) in clause:
            lit_true = (1 - bits[v]) if is_neg else bits[v]
            sat = np.maximum(sat, lit_true)
        C += sat
    return C

# ================= Graph generators ==================

def random_d_regular(n: int, d: int, seed: int = 0) -> nx.Graph:
    return nx.random_regular_graph(d, n, seed=seed)

def grid_graph(m: int, k: int) -> nx.Graph:
    G = nx.grid_2d_graph(m, k); mapping = {xy:i for i,xy in enumerate(G.nodes())}
    return nx.relabel_nodes(G, mapping)

def ladder_graph(n: int) -> nx.Graph:
    return nx.ladder_graph(n)

def random_tree(n: int, seed: int = 0) -> nx.Graph:
    return nx.random_tree(n, seed=seed)

def mgg_expander(size: int) -> nx.Graph:
    G = nx.generators.expanders.margulis_gabber_galil_graph(size)
    mapping = {xy: i for i, xy in enumerate(G.nodes())}
    return nx.relabel_nodes(G, mapping, copy=True)

def make_tseitin_charges(G: nx.Graph, unsat: bool = True, seed: int = 0) -> None:
    rng = np.random.RandomState(seed)
    charges = rng.randint(0, 2, size=G.number_of_nodes())
    if unsat and (charges.sum() % 2 == 0):
        i = rng.randint(0, G.number_of_nodes()); charges[i] ^= 1
    for (v,b) in zip(G.nodes(), charges):
        G.nodes[v]['charge'] = int(b)

# ============ Distances for correlations ==================

def _apsp(G: nx.Graph) -> Dict[int, Dict[int, int]]:
    return dict(nx.all_pairs_shortest_path_length(G))

def var_graph_native(problem: str,
                     G: Optional[nx.Graph],
                     clauses: Optional[List[Clause]],
                     n_vars: Optional[int]) -> nx.Graph:
    if problem == 'maxcut':
        VG = nx.Graph(); VG.add_nodes_from(range(G.number_of_nodes())); VG.add_edges_from(G.edges()); return VG
    elif problem == 'tseitin':
        LG = nx.line_graph(G).copy()
        edge_list = [tuple(sorted(e)) for e in G.edges()]
        mapping = {edge: i for i, edge in enumerate(edge_list)}
        LG = nx.relabel_nodes(LG, mapping)
        for i in range(len(edge_list)):
            if i not in LG: LG.add_node(i)
        return LG
    elif problem == 'ksat':
        VG = nx.Graph(); VG.add_nodes_from(range(n_vars))
        for clause in clauses:
            vars_in_clause = [v for (v, _) in clause]
            for i in range(len(vars_in_clause)):
                for j in range(i+1, len(vars_in_clause)):
                    VG.add_edge(vars_in_clause[i], vars_in_clause[j])
        return VG
    else:
        raise ValueError(problem)

def var_graph_factor(problem: str,
                     G: Optional[nx.Graph],
                     clauses: Optional[List[Clause]],
                     n_vars: Optional[int]) -> nx.Graph:
    """Build a bipartite factor graph and collapse distances to variable-variable distances."""
    if problem == 'tseitin':
        # variables = edges, factors = vertices
        edges = [tuple(sorted(e)) for e in G.edges()]
        m = len(edges)
        B = nx.Graph()
        for i in range(m):
            B.add_node(('x', i))
        for v in G.nodes():
            B.add_node(('f', int(v)))
        for i, (u, v) in enumerate(edges):
            B.add_edge(('x', i), ('f', int(u)))
            B.add_edge(('x', i), ('f', int(v)))
        VG = nx.Graph(); VG.add_nodes_from(range(m))
        for i in range(m):
            for j in range(i+1, m):
                if len(set((edges[i][0], edges[i][1])) & set((edges[j][0], edges[j][1]))) > 0:
                    VG.add_edge(i, j)
        return VG
    elif problem == 'ksat':
        m = len(clauses)
        B = nx.Graph()
        for i in range(n_vars):
            B.add_node(('x', i))
        for c in range(m):
            B.add_node(('f', c))
            for (v, _) in clauses[c]:
                B.add_edge(('x', v), ('f', c))
        VG = nx.Graph(); VG.add_nodes_from(range(n_vars))
        for c in range(m):
            vs = [v for (v, _) in clauses[c]]
            for i in range(len(vs)):
                for j in range(i+1, len(vs)):
                    VG.add_edge(vs[i], vs[j])
        return VG
    else:
        return var_graph_native(problem, G, clauses, n_vars)

def correlation_profile_by_distance(psi: np.ndarray, var_graph: nx.Graph) -> Dict[int, Dict[str, float]]:
    corr = zz_correlations(psi); n = corr.shape[0]
    dists = _apsp(var_graph)
    buckets: Dict[int, List[float]] = {}; buckets_abs: Dict[int, List[float]] = {}
    for i in range(n):
        for j in range(i+1, n):
            dij = dists.get(i, {}).get(j, None)
            if dij is None or math.isinf(dij): continue
            val = float(corr[i, j])
            buckets.setdefault(dij, []).append(val)
            buckets_abs.setdefault(dij, []).append(abs(val))
    profile: Dict[int, Dict[str, float]] = {}
    for dist, vals in sorted(buckets.items()):
        arr = np.array(vals, dtype=float); arr_abs = np.array(buckets_abs[dist], dtype=float)
        profile[dist] = {'mean': float(arr.mean()) if arr.size else float('nan'),
                         'mean_abs': float(arr_abs.mean()) if arr_abs.size else float('nan'),
                         'count': int(arr.size)}
    return profile

# ============ Fourier-parameterized schedules ==================

def fourier_layers_from_coeffs(p: int, q: int,
                               coeffs_gamma: np.ndarray,
                               coeffs_beta: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    tgrid = (np.arange(p) + 0.5) / p
    gammas = np.full(p, coeffs_gamma[0], dtype=float)
    betas  = np.full(p, coeffs_beta[0],  dtype=float)
    for k in range(1, q+1):
        gammas += coeffs_gamma[k] * np.sin(np.pi * k * tgrid)
        betas  += coeffs_beta[k]  * np.sin(np.pi * k * tgrid)
    return gammas, betas

def fit_fourier_from_layers(gammas: np.ndarray, betas: np.ndarray, q: int) -> Tuple[np.ndarray, np.ndarray]:
    p = len(gammas); tgrid = (np.arange(p) + 0.5) / p
    X = np.ones((p, q+1), dtype=float)
    for k in range(1, q+1): X[:, k] = np.sin(np.pi * k * tgrid)
    a, *_ = np.linalg.lstsq(X, gammas, rcond=None); b, *_ = np.linalg.lstsq(X, betas, rcond=None)
    return a, b

def optimize_qaoa_fourier(C_diag: np.ndarray, p: int, q: int, n_restarts: int = 8, seed: int = 0,
                          bounds_gamma: Tuple[float,float] = (0.0, math.pi),
                          bounds_beta:  Tuple[float,float] = (0.0, math.pi/2),
                          maxiter: int = 1500,
                          warm_coeffs_from: Optional[Tuple[np.ndarray, np.ndarray]] = None
                          ) -> Tuple[float, Tuple[np.ndarray,np.ndarray], Dict[str,Any]]:
    rng = np.random.RandomState(seed); best_val = -1e18
    best_layers: Optional[Tuple[np.ndarray, np.ndarray]] = None; info: Dict[str, Any] = {}

    def clamp_layers(g, b):
        g = np.clip(g, *bounds_gamma); b = np.clip(b, *bounds_beta); return g, b

    def objective(coeffs_vec: np.ndarray) -> float:
        a = coeffs_vec[:q+1]; b = coeffs_vec[q+1:2*(q+1)]
        g, be = fourier_layers_from_coeffs(p, q, a, b); g, be = clamp_layers(g, be)
        psi = qaoa_state_from_Cdiag(C_diag, g, be)
        return -expected_cost(psi, C_diag)

    inits: List[np.ndarray] = []
    if warm_coeffs_from is not None:
        a0, b0 = warm_coeffs_from; inits.append(np.concatenate([a0, b0]))
    for _ in range(max(1, n_restarts - len(inits))):
        a0 = np.zeros(q+1); b0 = np.zeros(q+1)
        a0[0] = rng.uniform(*bounds_gamma); b0[0] = rng.uniform(*bounds_beta)
        if q > 0:
            a0[1:] = rng.normal(0.0, 0.2, size=q)
            b0[1:] = rng.normal(0.0, 0.1, size=q)
        inits.append(np.concatenate([a0, b0]))

    for x0 in inits:
        res = minimize(objective, x0, method='Nelder-Mead',
                       options={'maxiter': maxiter, 'xatol':1e-3, 'fatol':1e-3, 'disp': False})
        a = res.x[:q+1]; b = res.x[q+1:2*(q+1)]
        g, be = fourier_layers_from_coeffs(p, q, a, b); g, be = clamp_layers(g, be)
        val = -res.fun
        if val > best_val:
            best_val = val; best_layers = (g, be)
            info = {'nit': int(res.nit), 'nfev': int(res.nfev), 'success': bool(res.success), 'message': str(res.message),
                    'fourier_coeffs_gamma': a.tolist(), 'fourier_coeffs_beta': b.tolist(), 'q': q}
    assert best_layers is not None
    return best_val, best_layers, info

# ============ Optimization wrappers ==================

def optimize_qaoa(C_diag: np.ndarray, p: int, n_restarts: int = 8, seed: int = 0,
                  bounds_gamma: Tuple[float,float] = (0.0, math.pi),
                  bounds_beta:  Tuple[float,float] = (0.0, math.pi/2),
                  maxiter: int = 2000,
                  warm_start_from: Optional[Tuple[np.ndarray, np.ndarray]] = None
                  ) -> Tuple[float, Tuple[np.ndarray,np.ndarray], Dict[str,Any]]:
    best_val = -1e18; best_params: Optional[Tuple[np.ndarray,np.ndarray]] = None
    rng = np.random.RandomState(seed); info = {}
    def clamp_params(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        g = np.clip(x[:p], *bounds_gamma); b = np.clip(x[p:], *bounds_beta); return g, b
    def objective(x):
        g, b = clamp_params(np.asarray(x)); psi = qaoa_state_from_Cdiag(C_diag, g, b)
        return -expected_cost(psi, C_diag)
    inits: List[np.ndarray] = []
    if warm_start_from is not None and len(warm_start_from[0]) > 0:
        g_prev, b_prev = warm_start_from; p_prev = len(g_prev)
        if p_prev == p:
            x0 = np.concatenate([g_prev, b_prev]); inits.append(x0)
        else:
            g_new = np.zeros(p); b_new = np.zeros(p)
            for t in range(p):
                idx = int(round((t * (p_prev-1)) / max(1, (p-1)))); idx = max(0, min(p_prev-1, idx))
                g_new[t] = g_prev[idx]; b_new[t] = b_prev[idx]
            x0 = np.concatenate([g_new, b_new]); inits.append(x0)
    for _ in range(max(1, n_restarts - len(inits))):
        x0 = np.concatenate([
            rng.uniform(bounds_gamma[0], bounds_gamma[1], size=p),
            rng.uniform(bounds_beta[0],  bounds_beta[1],  size=p)
        ]); inits.append(x0)
    for x0 in inits:
        res = minimize(objective, x0, method='Nelder-Mead',
                       options={'maxiter': maxiter, 'xatol':1e-3, 'fatol':1e-3, 'disp': False})
        g, b = clamp_params(res.x); val = -res.fun
        if val > best_val:
            best_val = val; best_params = (g, b)
            info = {'nit': int(res.nit), 'nfev': int(res.nfev), 'success': bool(res.success), 'message': str(res.message)}
    assert best_params is not None
    return best_val, best_params, info

# ============ Experiment orchestration ==================

@dataclass
class ExperimentConfig:
    problem: str                  # 'maxcut' | 'tseitin' | 'ksat'
    graph_family: Optional[str]   # for maxcut/tseitin: 'dreg'|'grid'|'ladder'|'tree'|'mgg' ; None for ksat
    n: int                        # base graph vertices (maxcut/tseitin) or vars (ksat)
    family_params: Dict[str, Any] # e.g. {'d':3} or {'m':3,'k':4}; for kSAT: {'k':3,'alpha':3.0} or {'m':...}
    p_list: List[int]
    seeds: List[int]
    restarts: int = 8
    warm_start: bool = True
    maxiter: int = 2000
    fourier_q: int = 0            # if >0, use Fourier-parameterized schedules with q harmonics
    distance_mode: str = "native" # 'native' or 'factor' (Tseitin, kSAT)

def build_graph(cfg: ExperimentConfig, seed: int) -> Optional[nx.Graph]:
    if cfg.problem == 'ksat': return None
    fam = cfg.graph_family
    if fam == 'dreg':
        d = int(cfg.family_params.get('d', 3)); return random_d_regular(cfg.n, d, seed=seed)
    elif fam == 'grid':
        m = int(cfg.family_params.get('m', int(math.sqrt(cfg.n))))
        k = int(cfg.family_params.get('k', int(math.ceil(cfg.n/m)))); return grid_graph(m, k)
    elif fam == 'ladder':
        return ladder_graph(max(2, cfg.n//2))
    elif fam == 'tree':
        return random_tree(cfg.n, seed=seed)
    elif fam == 'mgg':
        side = int(round(math.sqrt(cfg.n))) or 2; return mgg_expander(side)
    else:
        raise ValueError(f"Unknown graph family: {cfg.graph_family}")

def build_instance(cfg: ExperimentConfig, seed: int):
    if cfg.problem == 'maxcut':
        G = build_graph(cfg, seed); n = G.number_of_nodes()
        edges = [(int(u), int(v)) for u,v in G.edges()]; C_diag = maxcut_C_diag(n, edges)
        opt = float(C_diag.max()); n_qubits = n
        aux = {'graph': G, 'clauses': None, 'n_vars': None}; return C_diag, opt, n_qubits, aux
    elif cfg.problem == 'tseitin':
        G = build_graph(cfg, seed); make_tseitin_charges(G, unsat=True, seed=seed)
        C_diag = tseitin_C_diag(G); opt = float(C_diag.max()); n_qubits = G.number_of_edges()
        aux = {'graph': G, 'clauses': None, 'n_vars': None}; return C_diag, opt, n_qubits, aux
    elif cfg.problem == 'ksat':
        k = int(cfg.family_params.get('k', 3))
        if 'm' in cfg.family_params: m_clauses = int(cfg.family_params['m'])
        else: alpha = float(cfg.family_params.get('alpha', 3.0)); m_clauses = int(round(alpha * cfg.n))
        clauses = random_k_sat(cfg.n, m_clauses, k, seed=seed)
        C_diag = max_k_sat_C_diag(cfg.n, clauses); opt = float(C_diag.max()); n_qubits = cfg.n
        aux = {'graph': None, 'clauses': clauses, 'n_vars': cfg.n}; return C_diag, opt, n_qubits, aux
    else:
        raise ValueError(cfg.problem)

def make_var_graph(cfg: ExperimentConfig, aux: Dict[str, Any]) -> nx.Graph:
    if cfg.distance_mode == "factor":
        return var_graph_factor(cfg.problem, aux['graph'], aux['clauses'], aux['n_vars'])
    else:
        return var_graph_native(cfg.problem, aux['graph'], aux['clauses'], aux['n_vars'])

def run_experiments(cfg: ExperimentConfig, outdir: str, tag: str = "") -> List[Dict[str, Any]]:
    os.makedirs(outdir, exist_ok=True)
    results: List[Dict[str, Any]] = []; corr_rows: List[Dict[str, Any]] = []
    for seed in cfg.seeds:
        C_diag, OPT, n_qubits, aux = build_instance(cfg, seed)
        VG = make_var_graph(cfg, aux)
        prev_layers: Optional[Tuple[np.ndarray,np.ndarray]] = None

        for p in cfg.p_list:
            if cfg.fourier_q > 0:
                warm_coeffs = None
                if prev_layers is not None:
                    a, b = fit_fourier_from_layers(prev_layers[0], prev_layers[1], q=cfg.fourier_q)
                    warm_coeffs = (a, b)
                best_val, best_layers, info = optimize_qaoa_fourier(
                    C_diag, p, cfg.fourier_q, n_restarts=cfg.restarts, seed=seed,
                    maxiter=cfg.maxiter, warm_coeffs_from=warm_coeffs
                )
            else:
                best_val, best_layers, info = optimize_qaoa(
                    C_diag, p, n_restarts=cfg.restarts, seed=seed,
                    maxiter=cfg.maxiter, warm_start_from=prev_layers if cfg.warm_start else None
                )
            g, b = best_layers; ratio = best_val / OPT if OPT > 0 else float('nan')
            row = {
                'tag': tag, 'problem': cfg.problem,
                'graph_family': cfg.graph_family if cfg.problem != 'ksat' else 'var-graph',
                'seed': seed,
                'n_base_vertices': aux['graph'].number_of_nodes() if aux['graph'] is not None else None,
                'n_qubits': n_qubits, 'p': p,
                'best_value': best_val, 'OPT': OPT, 'approx_ratio': ratio,
                'gammas': json.dumps(g.tolist()), 'betas': json.dumps(b.tolist()),
                'nit': info.get('nit', None), 'nfev': info.get('nfev', None),
                'success': info.get('success', None), 'message': info.get('message', ""),
                'family_params': json.dumps(cfg.family_params), 'fourier_q': cfg.fourier_q,
                'fourier_coeffs_gamma': json.dumps(info.get('fourier_coeffs_gamma', [])),
                'fourier_coeffs_beta': json.dumps(info.get('fourier_coeffs_beta', [])),
                'distance_mode': cfg.distance_mode,
            }
            results.append(row)

            psi = qaoa_state_from_Cdiag(C_diag, g, b)
            prof = correlation_profile_by_distance(psi, VG)
            for dist, stats in prof.items():
                corr_rows.append({
                    'tag': tag, 'problem': cfg.problem, 'graph_family': row['graph_family'],
                    'seed': seed, 'n_qubits': n_qubits, 'p': p, 'distance': dist,
                    'mean_zz': stats['mean'], 'mean_abs_zz': stats['mean_abs'], 'count_pairs': stats['count'],
                    'distance_mode': cfg.distance_mode,
                })
            print(f"[{cfg.problem}|{row['graph_family']}] seed={seed} p={p} "
                  f"ratio={ratio:.4f} fourier_q={cfg.fourier_q} dist={cfg.distance_mode}")
            prev_layers = best_layers

    ts = time.strftime("%Y%m%d-%H%M%S")
    res_path = os.path.join(outdir, f"results_{tag}_{ts}.csv")
    corr_path = os.path.join(outdir, f"correlations_{tag}_{ts}.csv")
    if pd is not None:
        pd.DataFrame(results).to_csv(res_path, index=False)
        pd.DataFrame(corr_rows).to_csv(corr_path, index=False)
    else:
        import csv
        if results:
            with open(res_path, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
                writer.writeheader(); writer.writerows(results)
        if corr_rows:
            with open(corr_path, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(corr_rows[0].keys()))
                writer.writeheader(); writer.writerows(corr_rows)
    print(f"Saved results to: {res_path}\nSaved correlations to: {corr_path}")
    return results

# ============== Plotting helpers (optional) ==================

def plot_ratio_vs_p(csv_path: str, save_path: Optional[str] = None):
    if pd is None:
        print("pandas not available; skipping plot."); return
    try:
        import matplotlib.pyplot as plt
    except Exception:
        print("matplotlib not available; skipping plot."); return
    df = pd.read_csv(csv_path)
    req = {'problem','graph_family','p','approx_ratio'}
    if not req.issubset(df.columns):
        print("CSV missing columns; skipping plot."); return
    groups = df.groupby(['problem','graph_family','p'])['approx_ratio']
    summary = groups.agg(['mean','std','count']).reset_index()
    plt.figure(figsize=(7,4.5))
    for (prob, fam), sub in summary.groupby(['problem','graph_family']):
        sub = sub.sort_values('p')
        xs = sub['p'].values; ys = sub['mean'].values
        yerr = (sub['std'] / np.sqrt(np.maximum(1, sub['count']))).values
        plt.errorbar(xs, ys, yerr=yerr, marker='o', linestyle='-', label=f"{prob}|{fam}")
    plt.xlabel("p (depth)"); plt.ylabel("Approx. ratio"); plt.title("Approx. ratio vs p")
    plt.legend(); plt.tight_layout()
    if save_path: plt.savefig(save_path, dpi=220); print(f"Saved {save_path}")
    else: plt.show()

# ============== Suites & CLI ==================

def suite_small_demo(outdir: str):
    tag = "small_demo"
    cfg1 = ExperimentConfig('maxcut','dreg',10, {'d':3}, [1,2], list(range(4)),
                            restarts=6, warm_start=True, maxiter=1500, fourier_q=0, distance_mode='native')
    run_experiments(cfg1, outdir, tag=tag)
    cfg2 = ExperimentConfig('tseitin','dreg',8, {'d':3}, [1,2], list(range(4)),
                            restarts=6, warm_start=True, maxiter=1500, fourier_q=0, distance_mode='factor')
    run_experiments(cfg2, outdir, tag=tag)
    cfg3 = ExperimentConfig('ksat',None,12, {'k':3,'alpha':3.0}, [1,2], list(range(4)),
                            restarts=6, warm_start=True, maxiter=1500, fourier_q=0, distance_mode='factor')
    run_experiments(cfg3, outdir, tag=tag)

def suite_depth_sweep(outdir: str):
    """Fourier-QAOA default for deeper p to get smoother schedules and fewer params."""
    tag = "depth_sweep"
    cfg = ExperimentConfig('maxcut','dreg',12, {'d':3}, [1,2,3,4], list(range(6)),
                           restarts=8, warm_start=True, maxiter=2500, fourier_q=1, distance_mode='native')
    run_experiments(cfg, outdir, tag=tag)

def suite_compare_nd(outdir: str):
    """Compare families and sizes with factor-graph distances for Tseitin/SAT where relevant."""
    for fam, fparams in [('dreg', {'d':3}), ('dreg', {'d':5}), ('mgg', {})]:
        for n in [12,14,16]:
            tag = f"compare_nd_{fam}_n{n}"
            cfg = ExperimentConfig('maxcut', fam, n, fparams, [1,2,3,4], list(range(6)),
                                   restarts=6, warm_start=True, maxiter=2200, fourier_q=1, distance_mode='native')
            run_experiments(cfg, outdir, tag=tag)
    for n in [10,12,14]:
        tag = f"compare_nd_tseitin_n{n}"
        cfgT = ExperimentConfig('tseitin','dreg',n, {'d':3}, [1,2,3,4], list(range(6)),
                                restarts=6, warm_start=True, maxiter=2200, fourier_q=1, distance_mode='factor')
        run_experiments(cfgT, outdir, tag=tag)
    for n in [12,14,16]:
        tag = f"compare_nd_ksat_n{n}"
        cfgS = ExperimentConfig('ksat',None,n, {'k':3,'alpha':3.0}, [1,2,3,4], list(range(6)),
                                restarts=6, warm_start=True, maxiter=2200, fourier_q=1, distance_mode='factor')
        run_experiments(cfgS, outdir, tag=tag)

def parse_args():
    p = argparse.ArgumentParser(description="QAOA experiments (MaxCut, Tseitin, Max-k-SAT)")
    p.add_argument('--suite', type=str, default='small_demo',
                   help='Which suite: small_demo | depth_sweep | compare_nd')
    p.add_argument('--outdir', type=str, default='out', help='Output directory')
    p.add_argument('--plot', action='store_true', help='Plot from latest CSVs')
    return p.parse_args()

def find_latest_csvs(outdir: str):
    if not os.path.isdir(outdir): return None, None
    files = sorted(os.listdir(outdir))
    res = [f for f in files if f.startswith('results_') and f.endswith('.csv')]
    cor = [f for f in files if f.startswith('correlations_') and f.endswith('.csv')]
    return (os.path.join(outdir, res[-1]) if res else None,
            os.path.join(outdir, cor[-1]) if cor else None)

if __name__ == "__main__":
    args = parse_args(); os.makedirs(args.outdir, exist_ok=True)
    if args.suite == 'small_demo': suite_small_demo(args.outdir)
    elif args.suite == 'depth_sweep': suite_depth_sweep(args.outdir)
    elif args.suite == 'compare_nd': suite_compare_nd(args.outdir)
    else: print(f"Unknown suite: {args.suite}")
    if args.plot:
        res_csv, corr_csv = find_latest_csvs(args.outdir)
        if res_csv: plot_ratio_vs_p(res_csv, save_path=os.path.join(args.outdir, "ratio_vs_p.png"))
