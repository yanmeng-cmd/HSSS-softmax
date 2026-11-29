try:
    from .experiment_paths import configure_environment
except ImportError:
    from experiment_paths import configure_environment

configure_environment()

from longformer_common.hardware_softmax import DEFAULT_SOFTMAX_PROFILE, HardwareSoftmaxRuntime, patched_softmax

__all__ = ["DEFAULT_SOFTMAX_PROFILE", "HardwareSoftmaxRuntime", "patched_softmax"]
