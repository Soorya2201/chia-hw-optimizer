from .classic import BayesOpt, Genetic, RandomSearch

CLASSIC = {"random": RandomSearch, "bayesopt": BayesOpt, "genetic": Genetic}

# LLM methods and their ablations (see HYPOTHESES.md).
LLM_VARIANTS = {
    "llm": {},
    "llm-blind": {"history": False},         # never sees evaluation results
    "llm-nometrics": {"metrics": False},     # sees tokens/s only, no simulator diagnostics
    "llm-nocost": {"cost_model": False},     # budgets given, area/power formulas hidden
}
HYBRID_VARIANTS = {
    "hybrid": {},
    "hybrid-seedonly": {"every": 0},         # LLM seeds the first population, then plain GA
}
LLM_METHODS = tuple(LLM_VARIANTS) + tuple(HYBRID_VARIANTS)


def make(name, space, workload, seed=0, log_path=None):
    if name in CLASSIC:
        return CLASSIC[name](space, seed)
    from .llm import HybridLLMGA, LLMAgent
    if name in LLM_VARIANTS:
        return LLMAgent(space, workload, seed, log_path=log_path, **LLM_VARIANTS[name])
    if name in HYBRID_VARIANTS:
        return HybridLLMGA(space, workload, seed, log_path=log_path, **HYBRID_VARIANTS[name])
    raise ValueError(f"unknown method {name!r}")
