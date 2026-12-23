# Building the DECO-RAG Research Paper PDF

## Option 1: Overleaf / arXiv (Zero Local Install — Recommended)
1. Upload both [deco_rag_paper.tex](deco_rag_paper.tex) and [references.bib](references.bib) into a new Overleaf project (or arXiv submission tarball).
2. Set compiler to `pdfLaTeX` (default) and click **Recompile** — produces a clean two-column camera-ready PDF immediately.

## Option 2: Compile Locally on macOS
```bash
brew install tectonic
cd paper
tectonic deco_rag_paper.tex
```
Or with MacTeX (`pdflatex` + `bibtex`):
```bash
cd paper
pdflatex deco_rag_paper.tex
bibtex deco_rag_paper
pdflatex deco_rag_paper.tex
pdflatex deco_rag_paper.tex
```
