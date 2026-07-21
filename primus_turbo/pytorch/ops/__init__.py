# MEGA_VENDOR_SAFE: heavy imports made optional so FlyDSL mega works without building _C
try:
    import warnings
except Exception:
    pass

try:
    from .async_tp import (
        fused_all_gather_matmul,
        fused_all_gather_scaled_matmul,
        fused_matmul_reduce_scatter,
    )
except ImportError as e:
    warnings.warn(f"Primus-Turbo can't support Async-TP - {e}")

try:
    from .activation import *
except Exception:
    pass
try:
    from .attention import *
except Exception:
    pass
try:
    from .gemm import *
except Exception:
    pass
try:
    from .gemm_fp4 import *
except Exception:
    pass
try:
    from .gemm_fp8 import *
except Exception:
    pass
try:
    from .grouped_gemm import *
except Exception:
    pass
try:
    from .grouped_gemm_fp4 import *
except Exception:
    pass
try:
    from .grouped_gemm_fp8 import *
except Exception:
    pass
try:
    from .moe import *
except Exception:
    pass
try:
    from .normalization import *
except Exception:
    pass
try:
    from .quantization import *
except Exception:
    pass
