# Third-party notices

The trained sentence encoder is based on [sentence-transformers/all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41). The project fine-tuned the encoder and added a separate intent classifier and prototype model. The encoder is split into files for transfer. See the [model card](models/minilm/README.md) and [Apache 2.0 licence](models/minilm/LICENSE).

Python libraries are installed from the pinned requirements files. Their own licences apply. This repository does not redistribute the Windows wheel cache.

The optional published reference uses reported figures from T. Li et al., “Detection Algorithm for Malicious Control Commands in Active Distribution Networks Based on GloVe,” Electronics Letters, 61, e70252 (2025), [DOI 10.1049/ell2.70252](https://doi.org/10.1049/ell2.70252). The accompanying synthetic cases were written for this project. The article and its original dataset are not bundled.
