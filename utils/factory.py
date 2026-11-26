def get_model(method, args):
    method = method.lower()
    aliases = {"ecrlora"}
    if method in aliases:
        from methods.ecrlora import ECRLoRA

        return ECRLoRA(args)
    raise ValueError(f"Unknown method: {method}. Expected one of {sorted(aliases)}")
