"""Reference algorithms; correctness is conditional on truthful bounds."""
from .core import AffineModel, Certificate, acquire, erasure_resistant, expert_argmax, certified_topk, cdf_cert, envelope_sample, EnvelopeSampler, support_cert
from .dyadic import certified_topk_dyadic, dequant_head, read_head, write_head
from .superpage import SuperPage, build_superpages, certified_superpage_topk
__version__ = '0.3.3'
