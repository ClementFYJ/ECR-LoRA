def get_model(method, args):
    method = method.lower()
    aliases = {
        "ecrlora",
        "cslora",
        "ours",
    }
    if method in aliases:
        from methods.cslora import ECRLoRA

        return ECRLoRA(args)
    raise ValueError(f"Unknown method: {method}. Expected one of {sorted(aliases)}")
