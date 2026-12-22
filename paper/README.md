# Building the manuscript

[Read the article](../Seismic-JEPA.pdf) · [Edit the LaTeX source](../Seismic-JEPA.tex) · [Review the data](../benchmark/README.md)

The article covers one fitted recurrent propagator and its matched controls on R1–R8. The [architecture inventory](../method/inventory.json) derives sizes from the saved matrices. [Figure generation](figures.py) uses the measured source coordinates, saved sections, error norms and timing records. The geometry and error plots show different quantities from the signed sections. Colors in each wavefield row use the same symmetric range across all three panels.

Use Python 3.12 and a TeX installation with pdfLaTeX, TikZ, New TX text and math, Source Sans, microtype, titlesec and the standard LaTeX collections. From the repository root run

```sh
python -m pip install -r paper/requirements.txt
sh paper/build.sh
```

The build checks archived scores and dimensions, regenerates figures and table fragments, then runs pdfLaTeX twice. It stops on unresolved references and overfull boxes. Auxiliary files go to `.runs/paper/pdf`. The finished PDF replaces `Seismic-JEPA.pdf` at the root. Rebuilding requires no simulation or training. To regenerate the wavefield archive from the physical fields, follow the [explorer guide](../explorer/README.md) first.

To refresh the README preview after changing the signed sections, run Ghostscript from the repository root.

```sh
gs -q -dBATCH -dNOPAUSE -sDEVICE=png16m -r176 -dTextAlphaBits=4 -dGraphicsAlphaBits=4 -sOutputFile=paper/sections.png paper/figures/slices.pdf
```
