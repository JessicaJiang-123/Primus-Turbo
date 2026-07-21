# MEGA_VENDOR_SAFE: heavy imports made optional so FlyDSL mega works without building _C
###############################################################################
# Copyright (c) 2025, Advanced Micro Devices, Inc. All rights reserved.
#
# See LICENSE for license information.
###############################################################################

try:
    from .fused_moe_router import *
except Exception:
    pass
try:
    from .indices_converter import *
except Exception:
    pass
try:
    from .moe_dispatch_combine import *
except Exception:
    pass
try:
    from .moe_permute import *
except Exception:
    pass
try:
    from .permutation import *
except Exception:
    pass
try:
    from .tokens_per_expert_to_mask import *
except Exception:
    pass
