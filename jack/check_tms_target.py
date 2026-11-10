import sys

import torch

W = torch.load(sys.argv[1], map_location="cpu")["linear1.weight"]  # (n_hidden, n_features)
norms = W.norm(dim=0)
angles = (torch.rad2deg(torch.atan2(W[1], W[0])) % 360).sort().values
gaps = torch.diff(angles, append=angles[:1] + 360)
ok = bool(((norms > 0.9) & (norms < 1.1)).all() and ((gaps - 72).abs() <= 10).all())
print(
    "norms",
    [round(x, 3) for x in norms.tolist()],
    "gaps",
    [round(x, 1) for x in gaps.tolist()],
    "PASS" if ok else "FAIL",
)
