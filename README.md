# QAOA Depth Barrier Experiments

This repository provides a Python implementation of numerical experiments for the **Quantum Approximate Optimization Algorithm (QAOA)** on various problem families. The code was developed to support research on **depth barriers**, linking **proof complexity lower bounds** to the expressive power of shallow variational circuits.

## Features

- Exact-state simulation of QAOA for small- to medium-size instances.
- Problem Hamiltonians implemented as diagonal spectra:
  - **MaxCut** on different graph families (random d-regular, MGG expanders, grids, trees, ladders).
  - **Tseitin formulas** on d-regular graphs with charges.
  - **Random k-SAT** instances.
- Fourier-parameterized QAOA schedules with automatic fitting and warm-starting.
- Extraction of:
  - Approximation ratios,
  - Optimized parameter schedules,
  - Pauli-Z two-point correlation profiles aggregated by graph distance.
- CSV output for results and correlation data, suitable for plotting and paper-ready figures.

## Requirements

- Python 3.8+
- NumPy
- SciPy
- NetworkX
- Pandas (optional, for CSV export and plotting)
- Matplotlib (optional, for quick plots)

Install dependencies with:
```bash
pip install numpy scipy networkx pandas matplotlib
```

## Usage

The main script `qaoa.py` can be run directly from the command line.  

### Example: Small demo suite
```bash
python qaoa.py --suite small_demo --outdir results_demo
```

### Example: Depth sweep (p = 1..4 with Fourier schedules)
```bash
python qaoa.py --suite depth_sweep --outdir results_depth
```

### Example: Comparative runs across graph families
```bash
python qaoa.py --suite compare_nd --outdir results_compare
```

### Plotting
If `--plot` is passed, the latest results CSV will be summarized into a depth–performance figure:
```bash
python qaoa.py --suite depth_sweep --outdir results_depth --plot
```

This generates `ratio_vs_p.png` in the chosen output directory.

## Output

Each run produces:
- `results_<tag>_<timestamp>.csv` with approximation ratios, optimized parameters, and metadata.
- `correlations_<tag>_<timestamp>.csv` with correlation profiles by distance.
- (Optional) PNG figures for approximation ratio vs. depth.

## Example CSV columns

- `problem`: maxcut | tseitin | ksat
- `graph_family`: dreg | mgg | grid | ladder | tree | var-graph
- `n_qubits`: number of qubits (variables)
- `p`: QAOA depth
- `approx_ratio`: achieved approximation ratio
- `gammas`, `betas`: optimized parameter schedules
- `mean_abs_zz`: mean absolute <ZiZj> correlator for given graph distance

## Citation

If you use this code in academic work, please cite:

```
Cs. Biró, "Depth Barriers for the Quantum Approximate Optimization Algorithm: 
Proof Complexity and Numerical Evidence", (2025).
```

## License

This project is distributed for research and educational use.  
Please check with the author for redistribution or commercial use.
