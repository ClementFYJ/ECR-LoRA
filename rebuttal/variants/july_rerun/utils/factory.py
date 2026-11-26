# Baseline

def get_model(method, args):
    method = method.lower()

    if method == 'baseline':
        from methods.baseline import Baseline
        return Baseline(args)
    elif method == 'vanilla_task_lora':
        from methods.vanilla_task_lora import VanillaTaskLoRA
        return VanillaTaskLoRA(args)
    elif method == 'inflora':
        from methods.inflora import InfLoRA  # https://arxiv.org/pdf/2404.00228
        return InfLoRA(args)
    elif method == 'sdlora':
        from methods.sdlora import SDLoRA    # https://arxiv.org/pdf/2501.13198
        return SDLoRA(args)
    elif method == 'cllora':
        from methods.cllora import CLLoRA    # https://arxiv.org/pdf/2505.24816
        return CLLoRA(args)
    elif method in (
        'cllora_hybrid',
        'cllora_hybrid_clean',
        'cllora_hybrid_pure',
        'cllora_hybrid_pure_no_wsar',
        'cllora_hybrid_pure_plain_merge',
        'cllora_hybrid_pure_free_a',
        'cllora_hybrid_pure_wsar0p05',
        'cllora_hybrid_pure_wsar0p1',
        'cllora_hybrid_pure_wsar0p2',
        'cllora_hybrid_pure_wsar0p3',
        'cllora_hybrid_pure_wsar0p5',
        'cllora_hybrid_pure_wsar0p5_bounded_residual',
        'cllora_hybrid_pure_wsar0p5_drift_sema',
        'cllora_hybrid_pure_wsar0p5_shared_specific_fusion',
        'cllora_hybrid_pure_wsar0p5_retrieval_a',
        'cllora_hybrid_pure_wsar0p5_retrieval_a1',
        'cllora_hybrid_pure_wsar0p5_retrieval_a2',
        'cllora_hybrid_pure_wsar0p5_retrieval_a3',
        'cllora_hybrid_pure_wsar0p5_retrieval_b',
        'cllora_hybrid_pure_wsar0p5_routed_light',
        'cllora_hybrid_pure_wsar0p5_routed',
        'cllora_hybrid_pure_wsar1p0',
        'cllora_hybrid_pure_wsar1p0_bounded_residual',
        'cllora_hybrid_pure_wsar1p0_tier_reuse',
        'cllora_hybrid_pure_wsar1p0_carelite',
        'cllora_hybrid_pure_wsar1p0_shadow_group',
        'cllora_hybrid_pure_wsar1p0_sema_lite',
        'cllora_hybrid_pure_wsar1p0_sema_copy_init',
        'cllora_hybrid_pure_wsar1p0_sema_probe_blend',
        'cllora_hybrid_pure_wsar1p0_sema_block_prior',
        'cllora_hybrid_pure_wsar1p0_functional_sema',
        'cllora_hybrid_pure_wsar1p0_drift_sema',
        'cllora_hybrid_pure_wsar1p0_drift_prior_router',
        'cllora_hybrid_pure_wsar1p0_class_drift_router',
        'cllora_hybrid_pure_wsar1p0_class_soft_router',
        'cllora_hybrid_pure_wsar1p0_router_distill',
        'cllora_hybrid_pure_wsar1p0_shared_router',
        'cllora_hybrid_pure_wsar1p0_shared_specific_fusion',
        'cllora_hybrid_pure_wsar1p0_logit_calib',
        'cllora_hybrid_pure_wsar1p0_adapter_prior_a0p3',
        'cllora_hybrid_pure_wsar1p0_adapter_prior_disabled',
        'cllora_hybrid_pure_wsar1p0_adapter_prior_shared_a0p3',
        'cllora_hybrid_pure_wsar1p0_adapter_prior_energy_lse_a0p2_t0p5',
        'cllora_hybrid_pure_wsar1p0_adapter_prior_sweep',
        'cllora_hybrid_pure_wsar1p0_adapter_prior_norm_energy_max_a0p05_t1p0',
        'cllora_hybrid_pure_wsar1p0_universal_b0p1',
        'cllora_hybrid_pure_wsar3p0',
        'cllora_hybrid_pure_ablate_plain_no_wsar',
        'cllora_hybrid_pure_ablate_plain_wsar1p0',
        'cllora_hybrid_pure_ablate_fisher_no_wsar',
        'cllora_hybrid_pure_ablate_fisher_wsar0p2',
        'cllora_hybrid_pure_ablate_randa_fisher_wsar0p2',
        'cllora_hybrid_pure_ablate_fisher_wsar0p5',
        'cllora_hybrid_pure_ablate_randa_fisher_wsar0p5',
        'cllora_hybrid_pure_ablate_fisher_wsar1p0',
        'cllora_hybrid_pure_ablate_randa_fisher_wsar1p0',
        'cllora_hybrid_pure_ablate_cllora_share_no_merge',
        'cllora_hybrid_router_topk',
        'cllora_hybrid_router_reject',
        'cllora_hybrid_stable_router_topk',
        'cllora_hybrid_stable_router_top3',
        'cllora_hybrid_stable_router_oracle',
        'cllora_hybrid_stable_router_reject',
        'cllora_hybrid_no_fisher',
        'cllora_hybrid_t0free',
        'cllora_hybrid_fisher_only',
    ):
        from methods.cllora_hybrid import CLLoRAHybrid
        return CLLoRAHybrid(args)
    elif method == 'ewclora':
        from methods.ewclora import EWCLoRA  # https://arxiv.org/abs/2602.17559
        return EWCLoRA(args)
    else:
        raise ValueError(f"Unknown method: {method}")
