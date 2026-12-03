# losses

Loss modules used by the active training loop.

- `arcface_loss.py`: ArcFace classifier/loss implementation for angular-margin
  manuscript classification.
- `combined_loss.py`: combines joint ArcFace/CE loss, optional branch auxiliary
  losses, and latent regularization. Geniza contrastive loss is orchestrated from
  `main.py`/`train/trainer.py` when enabled in config.

Current defaults in [loss.json](../config/loss.json) enable ArcFace and disable
cross-entropy. The configured tile and glyph auxiliary coefficients are 0.10 and
0.30. The word coefficient starts at 0.05, with two full-weight epochs and
decay ending at epoch five. The word branch is enabled in the current
[architecture configuration](../config/model_architecture.json).

Role in the page-to-clustering pipeline:

- The loss does not run during clustering, but it shapes the latent space that
  clustering uses later.
- ArcFace trains the fused page latent to separate manuscript labels angularly.
- Auxiliary tile/glyph losses use branch latents so individual branches remain
  discriminative instead of relying only on fusion.
- Optional Geniza contrastive loss is orchestrated by `main.py`/`trainer.py` and
  can further structure same-manuscript or related-fragment neighborhoods when
  enabled.
