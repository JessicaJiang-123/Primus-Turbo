# MEGA_VENDOR_SAFE: heavy imports made optional so FlyDSL mega works without building _C
try:
    import torch
except Exception:
    pass

try:
    import primus_turbo.pytorch._C
except Exception:
    pass
try:
    import primus_turbo.pytorch.deep_ep
except Exception:
    pass
try:
    import primus_turbo.pytorch.modules
except Exception:
    pass
try:
    import primus_turbo.pytorch.ops
except Exception:
    pass
try:
    from primus_turbo.pytorch.core import low_precision
except Exception:
    pass

float8_e4m3 = low_precision.float8_e4m3
float8_e5m2 = low_precision.float8_e5m2
float4_e2m1fn_x2 = low_precision.float4_e2m1fn_x2
