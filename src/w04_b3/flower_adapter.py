"""Optional Flower bridge; core testing remains independent of Flower."""
from .local_client import LocalSoftmaxClient

try:
    import flwr as fl
except ImportError:
    fl = None


def build_flower_client(core: LocalSoftmaxClient):
    if fl is None:
        raise RuntimeError("Flower is not installed; install flwr before starting a network client")

    class Adapter(fl.client.NumPyClient):
        def get_parameters(self, config):
            return core.get_parameters()

        def fit(self, parameters, config):
            return core.fit(parameters, config)

        def evaluate(self, parameters, config):
            return core.evaluate(parameters, config)

    return Adapter()
