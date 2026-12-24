"""Field-scale reduced-physics numerical backends (not full EOS solvers)."""
from .compositional import PhaseState, SparseCompositionalTransport, partition_from_flash
__all__ = ['PhaseState', 'SparseCompositionalTransport', 'partition_from_flash']

from .eos import ReflashingCompositionalTransport, EOSDiagnostics
__all__ += ['ReflashingCompositionalTransport', 'EOSDiagnostics']
