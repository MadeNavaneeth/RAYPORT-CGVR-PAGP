# Presentations

`RayPort_PAGP_Lab_Phase_2.pptx` is the latest PAGP lab presentation. It includes
the RVCE identity, ten paper-by-paper literature slides, implementation walkthrough,
matched CUDA and OpenACC GPU results and MPI scaling measurements. The OpenACC GPU
run used GCC with NVPTX on WSL 2; NVIDIA's HPC SDK compiler remains untested.

`archive/` contains earlier decks kept for reference. Those versions can differ
from the current findings and should not be treated as the latest presentation.
The root-level `make_ppt.py` builds a legacy deck and requires the optional
`python-pptx` package; it does not generate the current presentation.
