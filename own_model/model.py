"""Rating-conditioned human-move network (own design).

Input  : the last HISTORY positions (12 piece planes each, side-to-move perspective), castling,
         en-passant file, 50-move counter; plus both players' ratings and the mover's clock.
Trunk  : residual conv blocks; every block is modulated (FiLM) by an embedding of
         (own rating, opponent rating, clock), so one network covers every rating range.
Pool   : optional rating-pool embedding (unknown / Lichess online / FIDE over-the-board) in the same FiLM input.
Time   : both clocks, the time control (base + increment), the share of base time left, who is
         ahead on the clock, and how long the opponent took on their last move (from %clk).
Heads  : policy over N_MOVES move slots (illegal moves masked at use time); game result from the
         mover's side (loss / draw / win); think time per move = log(1 + seconds) a player of this
         rating spends before playing that move (learned only from games with %clk timestamps;
         games without timestamps still train the move and result heads).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .encoding import HISTORY, M, N_MOVES

ELO_MIN, ELO_STEP, ELO_BINS = 600, 100, 24          # <700 … ≥2800 in 100-point bins
N_TIME = 9                                           # continuous time features, see time_features()


def elo_bin(elo: torch.Tensor) -> torch.Tensor:
    return ((elo.float() - ELO_MIN) / ELO_STEP).floor().clamp(0, ELO_BINS - 1).long()


def time_features(meta: torch.Tensor) -> torch.Tensor:
    """[B, N_TIME]: what a human at the board knows about time. Unknown values (-1) become 0 with a flag."""
    def get(k):
        v = meta[:, M[k]].float()
        return v.clamp(min=0), (v >= 0).float()
    clk, k_clk = get("clock")
    opp, k_opp = get("clock_oppo")
    base, k_base = get("base")
    inc, _ = get("inc")
    ospent, k_osp = get("opp_spent")
    frac = torch.where(k_clk * k_base > 0, clk / (base + 1), torch.zeros_like(clk)).clamp(0, 2)
    lead = torch.where(k_clk * k_opp > 0, torch.tanh((clk - opp) / 60), torch.zeros_like(clk))
    return torch.stack([k_clk, torch.log1p(clk) / 7, torch.log1p(opp) / 7, frac, lead,
                        torch.log1p(base) / 8, inc / 30, torch.log1p(ospent) / 5, k_osp], 1)


def planes(boards: torch.Tensor, meta: torch.Tensor) -> torch.Tensor:
    """int8 boards [B,H,64] + int16 meta [B,META] -> float planes [B, 12H+7, 8, 8] (on the boards' device)."""
    B = boards.shape[0]
    oh = F.one_hot(boards.long(), 13)[..., 1:]                      # [B,H,64,12]
    x = oh.permute(0, 1, 3, 2).reshape(B, HISTORY * 12, 8, 8).float()
    cast = meta[:, M["castling"]].long()
    bits = torch.stack([(cast >> i) & 1 for i in range(4)], 1).float()[:, :, None, None].expand(B, 4, 8, 8)
    ep = meta[:, M["ep_file"]].long()
    ep_plane = torch.zeros(B, 1, 8, 8, device=boards.device)
    has = ep > 0
    if has.any():
        ep_plane[has, 0, :, ep[has] - 1] = 1.0
    r50 = (meta[:, M["rule50"]].float() / 100.0)[:, None, None, None].expand(B, 1, 8, 8)
    ones = torch.ones(B, 1, 8, 8, device=boards.device)
    return torch.cat([x, bits, ep_plane, r50, ones], 1)


class Block(nn.Module):
    def __init__(self, c: int, cond: int):
        super().__init__()
        self.c1, self.b1 = nn.Conv2d(c, c, 3, padding=1, bias=False), nn.BatchNorm2d(c)
        self.c2, self.b2 = nn.Conv2d(c, c, 3, padding=1, bias=False), nn.BatchNorm2d(c)
        self.film = nn.Linear(cond, 2 * c)

    def forward(self, x, cond):
        y = F.relu(self.b1(self.c1(x)))
        y = self.b2(self.c2(y))
        g, b = self.film(cond).chunk(2, dim=1)
        y = y * (1 + g[:, :, None, None]) + b[:, :, None, None]
        return F.relu(x + y)


class HumanMoveNet(nn.Module):
    def __init__(self, channels: int = 128, blocks: int = 10, cond: int = 128, pool: bool = False):
        """pool=True adds the rating-pool input (unknown / Lichess / FIDE, meta field "pool"); v2 checkpoints
        were trained without it and load with pool=False."""
        super().__init__()
        self.config = {"channels": channels, "blocks": blocks, "cond": cond, "pool": pool}
        c_in = HISTORY * 12 + 7
        self.e_self, self.e_oppo = nn.Embedding(ELO_BINS, 48), nn.Embedding(ELO_BINS, 48)
        self.t_mlp = nn.Sequential(nn.Linear(N_TIME, 32), nn.ReLU())
        self.e_pool = nn.Embedding(3, 16) if pool else None
        self.cond = nn.Sequential(nn.Linear(48 + 48 + 32 + (16 if pool else 0), cond), nn.ReLU(),
                                  nn.Linear(cond, cond), nn.ReLU())
        self.stem = nn.Sequential(nn.Conv2d(c_in, channels, 3, padding=1, bias=False), nn.BatchNorm2d(channels), nn.ReLU())
        self.blocks = nn.ModuleList([Block(channels, cond) for _ in range(blocks)])
        self.p_conv = nn.Sequential(nn.Conv2d(channels, 16, 1, bias=False), nn.BatchNorm2d(16), nn.ReLU())
        self.p_fc = nn.Linear(16 * 64, N_MOVES)
        self.v_conv = nn.Sequential(nn.Conv2d(channels, 4, 1, bias=False), nn.BatchNorm2d(4), nn.ReLU())
        self.v_fc = nn.Sequential(nn.Linear(4 * 64, 128), nn.ReLU(), nn.Linear(128, 3))
        # think time: log(1 + seconds) this human will spend on the move (needs position + ratings + clock)
        self.t_conv = nn.Sequential(nn.Conv2d(channels, 4, 1, bias=False), nn.BatchNorm2d(4), nn.ReLU())
        self.t_fc = nn.Sequential(nn.Linear(4 * 64 + cond, 256), nn.ReLU(), nn.Linear(256, N_MOVES))

    def forward(self, boards, meta):
        x = planes(boards, meta)
        feats = [self.e_self(elo_bin(meta[:, M["elo_self"]])), self.e_oppo(elo_bin(meta[:, M["elo_oppo"]])),
                 self.t_mlp(time_features(meta))]
        if self.e_pool is not None:
            pool = meta[:, M["pool"]].long().clamp(0, 2) if meta.shape[1] > M["pool"] else \
                torch.zeros(meta.shape[0], dtype=torch.long, device=meta.device)
            feats.append(self.e_pool(pool))
        cond = self.cond(torch.cat(feats, 1))
        x = self.stem(x)
        for blk in self.blocks:
            x = blk(x, cond)
        policy = self.p_fc(self.p_conv(x).flatten(1))
        value = self.v_fc(self.v_conv(x).flatten(1))
        think = self.t_fc(torch.cat([self.t_conv(x).flatten(1), cond], 1))      # [B, N_MOVES] log(1+s)
        return policy, value, think


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
