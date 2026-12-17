# ESWA revision

[The Cost of Skipping Fusion](../paper/main.pdf) adds a pointwise sharp
limit for a reference tape that already contains disagreements. The
all-agreement heterogeneous-cost problem is an application of the audit
design of Aslam, Popa, and Rivest (2008). The general result matches an
adaptive-query converse to an attainable construction on each specified
tape. Its constructive bound is a hindsight benchmark unless the anchor
can be specified in advance. The separate targeted [overlap review](REVISION-PRIOR-ART.md)
covers randomized certificate verification, stratification and limitations.
Li and Pei remains verified at bibliographic level only.

## Independent holdouts

The [protocol](PROTOCOL.md) fixed two additional datasets and the same
risk and disagreement budget before fitting either model pair. The
split audit was 4.63 points behind the strongest matched control on Dry
Bean and 0.53 points behind on Letter Recognition. These results retain
both missed targets. They do not replace the original six-dataset test.
The new theoretical results characterize a ceiling under specified
assumptions and do not establish a deployable allocation win.

## Reproduce

Run from research/v21 with the environment documented in the parent README.

    export PYTHONPATH="$PWD:$PWD/support/v20:$PWD/revision"
    (cd revision && sha256sum -c protocol.sha256)
    python -m unittest test_plan revision/test_revision.py
    python revision/prepare.py /tmp/tri-v21-eswa-data
    python revision/split_audit.py /tmp/tri-v21-eswa-data
    python revision/anchor.py
    python revision/weighted.py

The per-batch and linear program outputs are saved as JSON. The two
UCI archives are downloaded with pinned hashes. The program uses exact
sampling probabilities evaluated in floating point and the HiGHS
linear program solver. Tests compare enumeration and compressed versus
unrestricted designs on small populations.

The manuscript source is under paper/. The included APA 7 references
can be rebuilt using Pandoc 2.17+ and python3 build_refs.py in that folder.
Run latexmk there to compile the PDF. Submission materials and verified
journal requirements are under submission/.
