"""Action-conditioned GRU World Model for Trackmania (150x280 RGB).

Predicts the next frame x_{t+1} given current frame x_t, action a_t (6-dim),
and recurrent hidden state h_t.
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class FrameEncoder(nn.Module):
    """CNN encoder: (B, 3, 150, 280) in [-1, 1] -> (B, latent_dim)."""

    def __init__(self, latent_dim: int = 256) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=4, stride=2, padding=1),   # 75 x 140
            nn.SiLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),  # 37 x 70
            nn.GroupNorm(8, 64),
            nn.SiLU(),
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1), # 18 x 35
            nn.GroupNorm(16, 128),
            nn.SiLU(),
            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1), # 9 x 17
            nn.GroupNorm(32, 256),
            nn.SiLU(),
            nn.Conv2d(256, 256, kernel_size=3, stride=2, padding=1), # 5 x 9
            nn.GroupNorm(32, 256),
            nn.SiLU(),
        )
        self.proj = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 5 * 9, latent_dim),
            nn.LayerNorm(latent_dim),
            nn.SiLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(self.conv(x))


class FrameDecoder(nn.Module):
    """CNN decoder: (B, hidden_dim) -> (B, 3, 150, 280) in [-1, 1]."""

    def __init__(self, hidden_dim: int = 512) -> None:
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(hidden_dim, 256 * 5 * 9),
            nn.SiLU(),
        )
        self.up1 = nn.Sequential(
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.GroupNorm(32, 256),
            nn.SiLU(),
        )
        self.up2 = nn.Sequential(
            nn.Conv2d(256, 128, kernel_size=3, padding=1),
            nn.GroupNorm(16, 128),
            nn.SiLU(),
        )
        self.up3 = nn.Sequential(
            nn.Conv2d(128, 64, kernel_size=3, padding=1),
            nn.GroupNorm(8, 64),
            nn.SiLU(),
        )
        self.up4 = nn.Sequential(
            nn.Conv2d(64, 32, kernel_size=3, padding=1),
            nn.GroupNorm(4, 32),
            nn.SiLU(),
        )
        self.out_conv = nn.Conv2d(32, 3, kernel_size=3, padding=1)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        x = self.fc(h).view(-1, 256, 5, 9)
        x = F.interpolate(x, size=(9, 17), mode="bilinear", align_corners=False)
        x = self.up1(x)
        x = F.interpolate(x, size=(18, 35), mode="bilinear", align_corners=False)
        x = self.up2(x)
        x = F.interpolate(x, size=(37, 70), mode="bilinear", align_corners=False)
        x = self.up3(x)
        x = F.interpolate(x, size=(75, 140), mode="bilinear", align_corners=False)
        x = self.up4(x)
        x = F.interpolate(x, size=(150, 280), mode="bilinear", align_corners=False)
        return torch.tanh(self.out_conv(x))


class GRUWorldModel(nn.Module):
    """Recurrent world model with CNN encoder/decoder and GRU dynamics."""

    def __init__(
        self,
        action_dim: int = 6,
        latent_dim: int = 256,
        action_emb_dim: int = 64,
        hidden_dim: int = 512,
        num_layers: int = 1,
    ) -> None:
        super().__init__()
        self.action_dim = action_dim
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        self.encoder = FrameEncoder(latent_dim=latent_dim)
        self.action_emb = nn.Sequential(
            nn.Linear(action_dim, action_emb_dim),
            nn.SiLU(),
        )
        self.gru = nn.GRU(
            input_size=latent_dim + action_emb_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
        )
        self.decoder = FrameDecoder(hidden_dim=hidden_dim)

    def init_hidden(self, batch_size: int, device: torch.device) -> torch.Tensor:
        return torch.zeros(self.num_layers, batch_size, self.hidden_dim, device=device)

    def forward_sequence(
        self,
        frames: torch.Tensor,
        actions: torch.Tensor,
        h0: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Teacher-forced sequence forward pass.

        Args:
            frames: (B, T, 3, 150, 280) in [-1, 1]
            actions: (B, T, 6)
            h0: Optional (num_layers, B, hidden_dim)

        Returns:
            pred_frames: (B, T, 3, 150, 280) predicted next frames
            h_n: (num_layers, B, hidden_dim) final hidden state
        """
        b, t, c, h, w = frames.shape
        z = self.encoder(frames.reshape(b * t, c, h, w)).reshape(b, t, self.latent_dim)
        a = self.action_emb(actions)
        gru_in = torch.cat([z, a], dim=-1)
        out, h_n = self.gru(gru_in, h0)
        pred = self.decoder(out.reshape(b * t, self.hidden_dim)).reshape(b, t, c, h, w)
        return pred, h_n

    @torch.no_grad()
    def step(
        self,
        frame: torch.Tensor,
        action: torch.Tensor,
        h: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Single-step rollout for interactive play.

        Args:
            frame: (B, 3, 150, 280) in [-1, 1]
            action: (B, 6)
            h: Optional (num_layers, B, hidden_dim)

        Returns:
            next_frame: (B, 3, 150, 280) in [-1, 1]
            next_h: (num_layers, B, hidden_dim)
        """
        z = self.encoder(frame)
        a = self.action_emb(action)
        gru_in = torch.cat([z, a], dim=-1).unsqueeze(1)
        out, next_h = self.gru(gru_in, h)
        next_frame = self.decoder(out.squeeze(1))
        return next_frame, next_h
