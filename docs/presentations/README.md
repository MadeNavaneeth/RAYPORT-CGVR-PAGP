# Presentations

[`RayPort_Faculty_Copy_Implementation.pptx`](RayPort_Faculty_Copy_Implementation.pptx)
is the latest 15-slide faculty copy. It contains the single-slide literature
table, methodology flowchart, implementation details and GPU results. The other
`RayPort_Faculty_Copy*.pptx` files retain earlier faculty versions.

[`RayPort_PAGP_Lab_Phase_2.pptx`](RayPort_PAGP_Lab_Phase_2.pptx) is the longer
presentation, with ten paper-by-paper literature slides and MPI scaling results.
The OpenACC GPU run used GCC with NVPTX on WSL 2; NVIDIA's HPC SDK compiler
remains untested.

`archive/` contains earlier decks kept for reference. Those versions can differ
from the current findings and should not be treated as the latest presentation.
The root-level `make_ppt.py` builds a legacy deck and requires the optional
`python-pptx` package; it does not generate the current presentation.
