import torch

import param_decomp.persistent_pgd as persistent_pgd
from jack.run_per_document_ppgd import original_init
from param_decomp.configs import PersistentPGDReconLossConfig
from param_decomp.models.batch_and_loss_fns import recon_loss_kl
from param_decomp.models.component_model import ComponentModel, ParamDecompRunInfo
from param_decomp.routing import AllLayersRouter
from param_decomp.utils.run_utils import parse_config

CHECKPOINT = "/home/nus_founder/goodfire/s-eab2ace8_local/model_400000.pth"
CONFIG = "jack/configs/ss2L_per_document_smoke.yaml"
B, T = 2, 16


def make_state(model, ppgd_cfg, per_document: bool) -> persistent_pgd.PersistentPGDState:
    kwargs = dict(
        module_to_c=model.module_to_c,
        batch_dims=(B, T),
        device="cpu",
        use_delta_component=True,
        cfg=ppgd_cfg,
        reconstruction_loss=recon_loss_kl,
    )
    if per_document:
        return persistent_pgd.PersistentPGDState(**kwargs)
    state = persistent_pgd.PersistentPGDState.__new__(persistent_pgd.PersistentPGDState)
    original_init(state, **kwargs)
    return state


def main() -> None:
    torch.manual_seed(0)
    model = ComponentModel.from_run_info(ParamDecompRunInfo.from_path(CHECKPOINT)).eval()
    (ppgd_cfg,) = [
        c
        for c in parse_config(CONFIG, None).loss_metric_configs
        if isinstance(c, PersistentPGDReconLossConfig)
    ]
    assert ppgd_cfg.scope.type == "per_batch_per_position"

    batch = torch.randint(0, 4019, (B, T))
    target = model(batch, cache_type="input")
    ci = model.calc_causal_importances(
        pre_weight_acts=target.cache, detach_inputs=False, sampling="continuous"
    ).lower_leaky
    ci = {k: v.detach() for k, v in ci.items()}
    weight_deltas = {k: v.detach() for k, v in model.calc_weight_deltas().items()}

    doc = make_state(model, ppgd_cfg, per_document=True)
    pos = make_state(model, ppgd_cfg, per_document=False)
    for k, src in doc.sources.items():
        assert src.shape == (B, 1, model.module_to_c[k] + 1), src.shape
        with torch.no_grad():
            pos.sources[k].copy_(src.expand(B, T, -1))
    print("source shapes OK:", {k: tuple(v.shape) for k, v in list(doc.sources.items())[:2]})

    mask_infos = persistent_pgd.get_ppgd_mask_infos(ci, weight_deltas, doc.sources, "all", (B, T))
    for k, info in mask_infos.items():
        src = doc.sources[k].detach()
        assert torch.allclose(info.component_mask, ci[k] + (1 - ci[k]) * src[..., :-1])
        assert (info.weight_delta_and_mask[1] == src[..., -1].expand(B, T)).all()
    print("masks OK: every token of a sequence uses its sequence's source")

    router = AllLayersRouter()
    loss_doc = doc.compute_recon_loss(model, batch, target.output, ci, weight_deltas, router)
    loss_pos = pos.compute_recon_loss(model, batch, target.output, ci, weight_deltas, router)
    grads_doc = doc.get_grads(loss_doc, retain_graph=False)
    grads_pos = pos.get_grads(loss_pos, retain_graph=False)
    print(f"loss per-document {loss_doc.item():.6f}  per-position {loss_pos.item():.6f}")
    max_err = 0.0
    for k in grads_doc:
        summed = grads_pos[k].sum(dim=1, keepdim=True)
        assert torch.allclose(grads_doc[k], summed, rtol=1e-4, atol=1e-8), k
        max_err = max(max_err, (grads_doc[k] - summed).abs().max().item())
    print(
        f"grads OK: per-document grad == per-position grad summed over tokens "
        f"(max abs diff {max_err:.2e})"
    )


if __name__ == "__main__":
    main()
