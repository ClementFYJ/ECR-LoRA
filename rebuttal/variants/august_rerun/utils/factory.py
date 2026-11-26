def get_model(method, args):
    method = method.lower()
    aliases = {"ecrlora", "farad", "flex", "unified_ge_sier"}
    if method == "ecrlora":
        from methods.ecrlora import ECRLoRA

        return ECRLoRA(args)
    if method == "farad":
        from methods.farad import FARAD

        return FARAD(args)
    if method == "flex":
        from methods.flex import FLEX

        return FLEX(args)
    if method in {"unified_ge_sier", "unified-ge-sier"}:
        from methods.unified_ge_sier import UnifiedGESIER

        return UnifiedGESIER(args)
    raise ValueError(f"Unknown method: {method}. Expected one of {sorted(aliases)}")
