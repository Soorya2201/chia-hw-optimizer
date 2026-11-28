from .classic import BayesOpt, Genetic, RandomSearch

CLASSIC = {"random": RandomSearch, "bayesopt": BayesOpt, "genetic": Genetic}
LLM_METHODS = ("llm", "hybrid")


def make(name, space, workload, seed=0, log_path=None):
    if name in CLASSIC:
        return CLASSIC[name](space, seed)
    from .llm import HybridLLMGA, LLMAgent
    if name == "llm":
        return LLMAgent(space, workload, seed, log_path=log_path)
    if name == "hybrid":
        return HybridLLMGA(space, workload, seed, log_path=log_path)
    raise ValueError(name)
