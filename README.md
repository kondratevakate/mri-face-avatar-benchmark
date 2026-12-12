# MRI face avatar benchmark

Code for *How Precise Are Single-Photo 3D Head Avatars? A Validation against MRI in Millimeters*
(MIDL 2027, Clinical Translation and Validation track, submission 98; under review).

Nine released single-photo face and head avatar methods are run as published on untextured
renders of skin surfaces extracted from structural MRI, and each is compared with its own
default face (the same model set to its average face, in the same pose and camera).
Celebrity photographs taken over 20 years add an identification and repeatability test without
a 3D reference. The paper asks four questions:

1. RQ1: How large is the noise of the MRI reference?
2. RQ2: Does the avatar capture the individual face beyond its own default face?
3. RQ3: Is the avatar repeatable on the same face?
4. RQ4: Does the avatar follow the session geometry that MRI measures?

## Layout

| Path | Contents |
| --- | --- |
| `src/` | MRI skin surface extraction and rendering, registration, evaluation, statistics (`paper_analysis.py`), photograph arm (`celeb_*.py`) |
| `gpu/` | One runner per avatar method (DECA, MICA, SMIRK, GAGAvatar, UIKA, LAM, FlexAvatar) and the GPU VM setup script |
| `tools/` | Case A analysis, eyeball stripping, prediction copy, integrity checks, default-face gallery |
| `artifacts/` | Small aggregate results (JSON, CSV, TSV) cited by the paper; `MANIFEST.tsv` lists their SHA-256 |
| `tests/` | Unit tests; they need no data and no GPU |

## Environment

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt
python -m pytest -q tests
```

Scripts that read data or external tools take the location from environment variables. When a
variable is unset the path starts with `<NAME>_NOT_SET` and the run stops at the first read.

| Variable | Points to |
| --- | --- |
| `DATA_ROOT` | Local data tree with the MRI datasets and the pipeline outputs |
| `TDDFA_REPO` | 3DDFA_V2 checkout with built extensions and weights |
| `FACE_PY` | Python of the MediaPipe environment used by `src/mp_landmarks.py` |
| `ILM_SRC` | Face-frame preprocessing code used by `src/prep_renders.py` |
| `DECA_REPO`, `MICA_REPO`, `SMIRK_REPO`, `SMIRK_CKPT`, `GAG_REPO`, `UIKA_REPO`, `LAM_REPO`, `FLEX_REPO`, `FLEX_WORK` | Method checkouts with their weights (`gpu/run_*.py`) |

## Methods

Each avatar method runs from its own public release and environment; weights are downloaded
from the original authors under their licences. FLAME and other model assets are not
redistributed here.

## Data and privacy

- Public data: SIMON, MyConnectome (ds000031) and IXI MRI, the MIDA head model, IMDB-WIKI photographs. Obtain them from
  their providers under their terms.
- No MRI-derived faces, renders, meshes, photographs or error maps are in this repository; only
  aggregate numbers are.

## Licence

MIT, see `LICENSE`. To cite, see `CITATION.cff`.
