# Research

The research workspace separates current work from earlier manuscripts:

- [Paper 5: SensibleGeometry architecture](paper5-sensiblegeometry-architecture/) is the active SysCon 2027 draft and validation plan.
- [Previous papers](papers/previous/) preserves the three earlier manuscript sources and PDFs. They are historical drafts, not evidence that their claims have been verified against the current implementation.
- [Other reference material](papers/) includes a previously retained external paper.
- [Python](python/) contains the offline model and benchmark scripts.
- [Results](results/) contains the historical GNC-Bench v2 artifact; see the caveat in the [project README](../README.md#historical-offline-research-benchmarks-researchresultsgnc_bench_resultsjson).
- `experiments/`, if present locally, contains ignored historical research material and is not included in the repository.

The conference workspace's `paper5-sensiblegeometry-architecture` is a local symbolic link to the repository directory. Edit either path to change the same files. The link lives outside this repository and is not created by a clone; collaborators can use the repository directory directly. Keep the link target available when switching branches.

To compile the active paper, run `TEXINPUTS=../: pdflatex -interaction=nonstopmode -halt-on-error manuscript.tex` twice from its directory. This uses the IEEEtran class retained in `research/`. From `papers/previous/`, use `TEXINPUTS=../../:` when compiling an earlier source. Generated build files need not be committed.
