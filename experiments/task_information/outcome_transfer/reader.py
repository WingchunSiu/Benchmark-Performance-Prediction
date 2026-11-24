"""Outcome-set reader. Inputs are complete-task encoder vectors, not solver states."""
import math

import torch
from torch import Tensor, nn
from torch.nn.functional import normalize


class OutcomeSetReader(nn.Module):
    """Read model-specific support outcomes without model IDs or ordered slots.

    The task encoder is passed in by a caller. It can be learned jointly; the
    module does not detach its vectors. Query answers are not model inputs.
    """

    def __init__(self, text_dim: int, width: int = 96, heads: int = 4,
                 *, local_rule: str = 'attention'):
        super().__init__()
        if heads < 1 or width % heads:
            raise ValueError('width must divide into one or more heads')
        if local_rule not in ('attention', 'cosine'):
            raise ValueError('local_rule must be attention or cosine')
        self.heads, self.width, self.local_rule = heads, width, local_rule
        self.embed = nn.Sequential(nn.LayerNorm(text_dim), nn.Linear(text_dim, width), nn.GELU())
        self.base = nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Linear(width, 1))
        self.global_update = nn.Sequential(nn.Linear(3, width), nn.GELU(), nn.Linear(width, 1))
        if local_rule == 'attention':
            self.keys = nn.Linear(width, width, bias=False)
            self.queries = nn.Linear(width, width, bias=False)
        self.values = nn.Sequential(nn.Linear(width, width), nn.GELU())
        self.local_update = nn.Sequential(nn.Linear(width * 2, width), nn.GELU(), nn.Linear(width, 1))

    def forward(
        self, query_vec: Tensor, support_vec: Tensor, support_pass: Tensor,
        support_mask: Tensor, *, use_local: bool = True, calibrate: bool = True,
    ) -> Tensor:
        """Return B x Q logits given encoded B x Q queries and B x S support tasks.

        `use_local=False` retains target-wide evidence, including expected support
        difficulty, but removes any pairing between a task and its pass/fail label.
        `calibrate=False` provides a text-only reference.
        """
        q = self.embed(query_vec)
        base = self.base(q).squeeze(-1)
        if not calibrate or support_vec.size(1) == 0:
            return base
        safe_support = torch.where(support_mask[..., None], support_vec, 0)
        s = self.embed(safe_support)
        generic = self.base(s).squeeze(-1).sigmoid()
        labels = torch.where(support_mask, support_pass, 0).to(generic.dtype)
        mask = support_mask.to(generic.dtype)
        count = mask.sum(dim=-1)
        observed = (labels.sum(dim=-1) + .5) / (count + 1)
        expected = ((mask * generic).sum(dim=-1) + .5) / (count + 1)
        global_features = torch.stack((torch.logit(observed), torch.logit(expected), count.log1p()), dim=-1)
        offset = self.global_update(global_features) * (count > 0).unsqueeze(-1)
        logit = base + offset
        if not use_local:
            return logit

        b, qn, _ = q.shape
        sn, d = s.shape[1], self.width // self.heads
        if self.local_rule == 'attention':
            keys = self.keys(s).reshape(b, sn, self.heads, d).transpose(1, 2)
            queries = self.queries(q).reshape(b, qn, self.heads, d).transpose(1, 2)
            scores = (queries @ keys.transpose(-2, -1)) / math.sqrt(d)
        else:
            # Same values and prediction head, but no learned attention weights.
            # Use a shared fixed encoder when treating this as a cosine control.
            scores = 8 * (normalize(query_vec.float(), dim=-1)
                          @ normalize(safe_support.float(), dim=-1).transpose(-2, -1))
            scores = scores[:, None].to(s.dtype)
        residual = (labels - generic) * mask
        # Center against the episode mean so this path is concerned with *which*
        # labels were observed, not the aggregate deviation shared by all queries.
        centered = (residual - residual.sum(-1, keepdim=True) / count.clamp_min(1)[:, None]) * mask
        vals = self.values(s) * centered[..., None]
        vals = vals.reshape(b, sn, self.heads, d).transpose(1, 2)
        allowed = support_mask[:, None, None, :]
        scores = scores.masked_fill(~allowed, torch.finfo(scores.dtype).min)
        weight = scores.softmax(-1) * allowed
        delta = (weight @ vals).transpose(1, 2).reshape(b, qn, self.width)
        # The local path must vanish when no paired evidence is available.
        change = (self.local_update(torch.cat((q, delta), dim=-1))
                  - self.local_update(torch.cat((q, torch.zeros_like(delta)), dim=-1)))
        return logit + change.squeeze(-1)
