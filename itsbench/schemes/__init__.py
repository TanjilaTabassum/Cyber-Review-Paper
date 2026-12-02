from .baseline import Baseline
from .central_dp import CentralDP
from .secagg import SecureAggregation
from .smart import Smart

REGISTRY = {
    Baseline.name: Baseline,
    CentralDP.name: CentralDP,
    SecureAggregation.name: SecureAggregation,
    Smart.name: Smart,
}

# Slots still open (see README):
#   local_dp   - chosen from the screened literature
#   fl_dp      - federated GRU with DP-SGD (itsbench/fl, needs PyTorch)


def make(name: str, **params):
    return REGISTRY[name](**params)
