# Presentations

Choose the deck for your presentation:

| Deck | When to use it |
| --- | --- |
| [Faculty presentation](RayPort_Faculty_Original_Font_Styles.pptx) | The current 15-slide deck, with the blue RVCE style and the font styles from the Phase 1 reference. Includes the literature table, methodology, implementation and results. |
| [Full PAGP Lab EL Phase 2 presentation](RayPort_PAGP_Lab_Phase_2.pptx) | The longer 32-slide deck, including individual paper slides and MPI scaling results. |

The OpenACC GPU run used GCC with NVPTX on WSL 2; NVIDIA's HPC SDK compiler
remains untested. See [validation notes](../VALIDATION.md) for the scope of the
measurements and comparisons.

## Earlier versions

Previous faculty copies are in [archive/faculty_versions/](archive/faculty_versions/).
Earlier EL decks are in [archive/](archive/). They are kept for reference and may
contain older results or design choices.

The root-level `make_ppt.py` generates a legacy deck in `out/` and requires the
optional `python-pptx` package. It does not generate either deck listed above.
