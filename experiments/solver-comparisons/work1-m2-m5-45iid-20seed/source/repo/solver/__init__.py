"""Local repair/environment bindings with the remaining modules from frozen R2."""
from settings import SOURCE

__path__.append(str(SOURCE / 'stage2_repo/solver'))
