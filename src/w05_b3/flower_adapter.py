"""Optional Flower NumPyClient bridge for the verified W05 torch client."""
from __future__ import annotations

from .real_data_client import Partition, TorchLocalClient

try:
    import flwr as fl
except ImportError:
    fl = None


def build_flower_client(core: TorchLocalClient, validation: Partition):
    if fl is None:
        raise RuntimeError("Flower is not installed; install flwr before starting a network client")

    class Adapter(fl.client.NumPyClient):
        def get_parameters(self, config):
            return core.get_parameters()

        def fit(self, parameters, config):
            return core.fit(parameters, local_epochs=int(config.get("local_epochs", 1)), batch_size=int(config.get("batch_size", 512)))

        def evaluate(self, parameters, config):
            core.set_parameters(parameters)
            loss, num_examples, metrics = core.evaluate(validation, batch_size=int(config.get("batch_size", 512)))
            return loss, num_examples, metrics

    return Adapter()
