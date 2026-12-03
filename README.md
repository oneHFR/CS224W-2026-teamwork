# CS224W Course Project (Autumn 2026)

Do the training tricks from *Classic GNNs are Strong Baselines* (Luo et al., NeurIPS 2024) still hold on industrial graphs from GraphLand (NeurIPS 2025 D&B)?

| Folder | Content |
|---|---|
| `proposal/` | Proposal, NeurIPS 2022 style (`proposal.tex`) |
| `milestone/` | Milestone draft (due Nov 10), same style (`milestone.tex`) |
| `report/` | Final Medium blog post (`blog-post.md`, Chinese copy `blog-post-zh.md`) and its figures (`assets/`, PNG + SVG) |
| `code/` | `CS224W_Final_Project.ipynb` (final notebook), `final_experiments.py` (all 362 runs), `summarize.py`, `make_blog_figures.py` (blog figures from `results/`), earlier notebooks |
| `results/` | `results.jsonl` (one line per run), `degree_quartiles.csv`, `results-tables.md` |

**Final Colab (with outputs):** https://colab.research.google.com/drive/15pYJBmefefnFs0Pyu6c6GgnG5hwr3XJ2

Overleaf: this repo is synced via Overleaf's GitHub integration. Set the main document in Overleaf (Menu, Main document) to the deliverable you are working on, e.g. `proposal/proposal.tex`. Each deliverable folder is self-contained (its own `.sty` and `.bib`).

Data (GraphLand `tolokers-2`, `artnet-exp`) is downloaded by PyG `GraphLandDataset` and is not committed.
