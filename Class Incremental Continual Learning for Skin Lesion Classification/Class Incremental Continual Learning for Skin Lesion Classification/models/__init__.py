"""
Models package for Class Incremental Continual Learning
"""

from .cicl_model import DenseNet201CICL, ExemplarMemory, CICLTrainer

__all__ = ['DenseNet201CICL', 'ExemplarMemory', 'CICLTrainer']

