"""Compatibility imports; current artificial graphs use the shared planner."""
from nodefield.reconstruction.typed_reconstruction import GenericTypedDecoder as GenericTypedDecoder


def __getattr__(name):
    if name == "ArtificialRequestPlanner":
        from nodefield.compat.artificial_planner import ArtificialRequestPlanner
        return ArtificialRequestPlanner
    raise AttributeError(name)
