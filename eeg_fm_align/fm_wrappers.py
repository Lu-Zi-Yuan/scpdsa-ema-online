"""Unified pretrained EEG Foundation Model wrappers (CBraMod, LaBraM, EEGPT, REVE).

Each wrapper loads official HuggingFace pretrained weights via braindecode and exposes:
  - target_fs: native pretraining sampling frequency (200 Hz or 256 Hz)
  - extract(X, batch_size): returns float32 trial embeddings with preserved spatial structure
    (temporal mean per channel flattened to (N, C*D), or (N, 4*512) for EEGPT summary tokens)
    AND optionally global-mean pooled embeddings (N, D).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import numpy as np

from eeg_fm_align.datasets import LEGACY_1020_ALIAS


class EEGFoundationExtractor:
    """Wrapper around a pretrained EEG foundation model for feature extraction & adaptation."""

    def __init__(self, model_name: str, ch_names: list[str], device: str = "cuda"):
        self.model_name = model_name.lower()
        self.ch_names = list(ch_names)
        self.n_chans = len(ch_names)
        self.device = device
        self.model: nn.Module | None = None

        if self.model_name in ("cbramod", "cbramod_postproj"):
            from braindecode.models import CBraMod
            self.target_fs = 200
            self.embed_dim = 200
            self.model = CBraMod.from_pretrained(
                "braindecode/cbramod-pretrained",
                n_outputs=2,
                n_chans=self.n_chans,
                n_times=800,
                sfreq=200,
                return_encoder_output=True,
            ).to(device).eval()

        elif self.model_name == "labram":
            from braindecode.models import Labram
            self.target_fs = 200
            self.embed_dim = 200
            m = Labram.from_pretrained("braindecode/labram-pretrained").to(device).eval()
            # Slice temporal embedding from 15 patches (3000 samples) to 4 patches (800 samples, 4s)
            m.patch_embed[0].n_patchs = 4
            m.temporal_embedding = nn.Parameter(m.temporal_embedding[:, :5, :].clone().to(device))
            self.model = m
            self._labram_chs = [c.upper() for c in self.ch_names]

        elif self.model_name == "eegpt":
            from braindecode.models import EEGPT
            self.target_fs = 256
            self.embed_dim = 512
            m = EEGPT.from_pretrained(
                "braindecode/eegpt-pretrained",
                n_chans_target=62,
                chan_proj_type="none",
                return_encoder_output=True,
            ).to(device).eval()
            mapped = [LEGACY_1020_ALIAS.get(c.upper(), c.upper()) for c in self.ch_names]
            self._eegpt_cids = m.target_encoder.prepare_chan_ids(mapped).to(device)
            m.target_encoder.num_patches = (self.n_chans, m.target_encoder.num_patches[1])
            self.model = m

        elif self.model_name == "reve":
            from braindecode.models import REVE
            self.target_fs = 200
            self.embed_dim = 512
            chs_info = [{"ch_name": c} for c in self.ch_names]
            self.model = REVE.from_pretrained(
                "brain-bzh/reve-base",
                n_chans=self.n_chans,
                n_times=800,
                sfreq=200,
                n_outputs=2,
                chs_info=chs_info,
            ).to(device).eval()

        else:
            raise ValueError(f"Unknown model_name: {model_name}")

        self.n_params = sum(p.numel() for p in self.model.parameters())

    @torch.no_grad()
    def extract(
        self,
        X: np.ndarray,
        batch_size: int | None = None,
        pool: str = "chan_mean",
    ) -> np.ndarray:
        """Extract frozen foundation-model features for trials X of shape (N, C, T).

        pool:
          - 'chan_mean'  : average over temporal patches, preserve per-channel tokens -> (N, C*D)
                           (for EEGPT: average over temporal patches -> (N, 4*512 = 2048))
          - 'global_mean': average over both channels and temporal patches -> (N, D)
          - 'spatial_grid': return raw (N, C, D) after temporal mean (N, 4, 512 for EEGPT)
        """
        if batch_size is None:
            # Conservative batch sizes for 8GB RTX 4060 (especially high-channel Weibo 59ch)
            if self.model_name == "reve":
                batch_size = 8 if self.n_chans > 30 else 32
            elif self.model_name == "labram":
                batch_size = 16 if self.n_chans > 30 else 64
            elif self.model_name == "eegpt":
                batch_size = 16 if self.n_chans > 30 else 32
            else:
                batch_size = 32 if self.n_chans > 30 else 64

        outs = []
        N = X.shape[0]
        use_amp = self.device.startswith("cuda")
        amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

        for i in range(0, N, batch_size):
            xb = torch.from_numpy(np.ascontiguousarray(X[i : i + batch_size])).to(
                self.device, dtype=torch.float32
            )
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                if self.model_name == "cbramod":
                    # Pre-proj_out raw Criss-Cross Transformer encoder features: (B, C, T_p=4, D=200)
                    # Bypasses the masked-reconstruction proj_out head that braindecode's forward() applies.
                    x_rearr = self.model.rearrange(xb)
                    patch_emb = self.model.patch_embedding(x_rearr, None)
                    h = self.model.encoder(patch_emb)
                    h_c = h.mean(dim=2)  # (B, C, D)

                elif self.model_name == "cbramod_postproj":
                    # Legacy post-proj_out output from braindecode's CBraMod.forward()
                    h = self.model(xb)
                    h_c = h.mean(dim=2)  # (B, C, D)

                elif self.model_name == "labram":
                    # (B, C*4, 200) -> (B, C, 4, 200)
                    h = self.model(xb, return_patch_tokens=True, ch_names=self._labram_chs)
                    B = xb.shape[0]
                    h = h.view(B, self.n_chans, -1, self.embed_dim)
                    h_c = h.mean(dim=2)  # (B, C, D)

                elif self.model_name == "eegpt":
                    # (B, 31, 4, 512) -> mean over 31 temporal patches -> (B, 4, 512)
                    h = self.model.target_encoder(xb, self._eegpt_cids)
                    h_c = h.mean(dim=1)  # (B, 4, 512)

                elif self.model_name == "reve":
                    # return_features=True gives {"features": (B, C, T_p=4, 512)}
                    h = self.model(xb, return_features=True)["features"]
                    h_c = h.mean(dim=2)  # (B, C, 512)

            h_c = h_c.float()
            if pool == "chan_mean":
                feat = h_c.flatten(1)
            elif pool == "global_mean":
                feat = h_c.mean(dim=1)
            elif pool == "spatial_grid":
                feat = h_c
            else:
                raise ValueError(f"Unknown pool: {pool}")
            outs.append(feat.cpu().numpy())

        return np.concatenate(outs, axis=0).astype(np.float32)

    def release(self) -> None:
        del self.model
        self.model = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
