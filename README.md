# giFBA: Greedy Interaction Flux Balance Analysis

giFBA is a [COBRApy](https://opencobra.github.io/cobrapy/) extension for simulating
metabolic exchange in microbial communities using the Greedy Interaction Flux Balance 
Analysis technique. Instead of solving one large compartmentalized LP for the whole 
community (cFBA) or a single joint objective (MICOM), giFBA iterates: each organism 
is optimized independently against a shared environmental pool of metabolites, only 
secreted fluxes update that pool, and the process repeats until the community reaches 
a fixed point (or a periodic attractor).

**Documentation:** <https://m-3-lab.github.io/giFBA/> (source in [`docs/`](docs/))

## Installation

```bash
pip install "git+https://github.com/m-3-lab/giFBA.git@main#subdirectory=package"
```

Requires Python 3.10–3.13. Optional extras and a development setup are covered in
[Installation](docs/installation.md).

### For contributors

[`environment.yml`](environment.yml) builds a conda environment with everything the
repository uses: the package (editable) with its `gurobi` and `micom` extras, pytest,
the MkDocs toolchain, Jupyter, and the libraries needed by the example notebooks and
the dFBA benchmark (matplotlib, plotly, seaborn, scikit-learn, networkx, tol-colors,
py4cytoscape, ...).

```bash
conda env create -f environment.yml
conda activate gifba-dev
python -m pytest package/tests
```

After editing the file, run `conda env update -f environment.yml --prune`.

## Quickstart

```python
import cobra as cb
from gifba import gifbaObject

model_a = cb.io.load_json_model("organism_a.json")
model_b = cb.io.load_json_model("organism_b.json")

community = gifbaObject(
    models=[model_a, model_b],
    media={"EX_glc__D_e": -10},   # negative flux = uptake available in the shared pool
    rel_abund=[0.5, 0.5],
)

env_final, org_final = community.run_gifba(n_iterations=50, method="pfba")
print(community.summarize())
```

See the [API Reference](docs/api.md), [Examples](docs/examples.md), and
[Contributing](docs/contributing.md) for more.

## AI Usage

Parts of this repository — including portions of the code, tests, and this
documentation — were drafted & implemented with the assistance of AI coding tools (Claude Code).
All AI-assisted contributions are reviewed by the project maintainers, and the
underlying scientific method, model validation, and numerical results (e.g. unit 
testing) are checked against expected biological/mathematical behavior rather 
than taken on faith from generated output.

## TODO

- [ ] Make default `oc_rounding` value as 12 (not 6). Default minimum growth to 0.001. Ensure documentation is consistent across repo. 
- [x] Remove `optim_method_x`, the new version will use newton method only to find oc/uc. 
- [ ] Ensure freezing of metabolite X_j adjustment only occurs in under consumption case. Never freeze a metabolite that is actively overconsumed. 
- [ ] Update version to gifba version 0.4.0 - since UC is now significantly different. 
- [ ] Add later, not any time soon: Create an agent SKILL.md that outlines the entire giFBA algorithm/package so researchers can now easily implement without needing to fully query the package/api and instead able to use the skill. 