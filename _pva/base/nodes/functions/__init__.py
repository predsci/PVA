"""The Function node family (SCHEMA, Functions).

Importing this package populates ``FUNC_REGISTRY`` (via
``registry_entries``) and registers every Function node class in
``NODE_REGISTRY``, including the Mesh Filters family
(``mesh_filters.py``, SCHEMA § Mesh Filters).  The Interpolator's
in-memory case is covered by Mesh Filters' Sample.
"""

from __future__ import annotations

from .augmenters import AugmenterNode
from .binary_functions import BinaryFunctionNode
from .calculus import CalculusNode, CrossNode, DotNode, MagnitudeNode, NullPointsNode
from .colors import ColormapNode, ComposeRgbaNode, RandomColorsNode
from .conditionals import (
    ApplyNode,
    FilterNode,
    FilterPointsNode,
    ReplaceNode,
    ReplaceWhereNode,
)
from .dataset_edit import SetScaleNode, SetTimeNode, SetValuesNode
from .extract import ExtractNode
from .mesh_filters import (
    ClipBoxNode,
    ClipPlaneNode,
    ClipScalarNode,
    CleanNode,
    ClosestPointNode,
    CollisionNode,
    ComputeNormalsNode,
    ConnectivityNode,
    ContourNode,
    DecimateNode,
    ElevationNode,
    EnclosedPointsNode,
    ExtractSurfaceNode,
    FromMeshNode,
    GlyphNode,
    ImplicitDistanceNode,
    IntersectNode,
    LineIntersectionNode,
    MirrorNode,
    RayTraceNode,
    RotateNode,
    SampleNode,
    SlicePlaneNode,
    SliceOrthogonalNode,
    SmoothSurfaceNode,
    StreamlinesNode,
    ThresholdNode,
    ToMeshNode,
    TriangulateNode,
    WarpByScalarNode,
    WarpByVectorNode,
)
from .pointclouds import (
    CartesianGridNode,
    FibonacciSphereNode,
    SphericalWedgeNode,
)
from .lines import ArcLengthNode, LineEndpointsNode, PointDistanceNode
from .nearest import NearestElementNode, NearestIndexNode
from .reducers import ReducerNode
from .registry_entries import (
    AUGMENTERS,
    BINARY_FUNCTIONS,
    CALCULUS,
    COMPARISONS,
    CONDITIONS,
    PREDICATES,
    REDUCERS,
    UNARY_FUNCTIONS,
)
from .resample import DownsampleNode, UpsampleNode
from .stack_slice import StackSliceNode
from .structural import SliceNode, VSliceNode
from .unary_functions import UnaryFunctionNode
from .volume import VolumePatchNode

__all__ = [
    "UNARY_FUNCTIONS",
    "BINARY_FUNCTIONS",
    "REDUCERS",
    "COMPARISONS",
    "PREDICATES",
    "CONDITIONS",
    "CALCULUS",
    "AUGMENTERS",
    "UnaryFunctionNode",
    "BinaryFunctionNode",
    "ExtractNode",
    "SliceNode",
    "VSliceNode",
    "FilterNode",
    "FilterPointsNode",
    "ReplaceNode",
    "ReplaceWhereNode",
    "ApplyNode",
    "SetScaleNode",
    "SetValuesNode",
    "SetTimeNode",
    "NearestIndexNode",
    "NearestElementNode",
    "StackSliceNode",
    "LineEndpointsNode",
    "ArcLengthNode",
    "PointDistanceNode",
    "DownsampleNode",
    "UpsampleNode",
    "FibonacciSphereNode",
    "CartesianGridNode",
    "SphericalWedgeNode",
    "ReducerNode",
    "CalculusNode",
    "CrossNode",
    "DotNode",
    "MagnitudeNode",
    "NullPointsNode",
    "AugmenterNode",
    "ToMeshNode",
    "FromMeshNode",
    "ClipPlaneNode",
    "ClipBoxNode",
    "SlicePlaneNode",
    "SliceOrthogonalNode",
    "ExtractSurfaceNode",
    "TriangulateNode",
    "DecimateNode",
    "SmoothSurfaceNode",
    "CleanNode",
    "ConnectivityNode",
    "IntersectNode",
    "RotateNode",
    "MirrorNode",
    "ThresholdNode",
    "ClipScalarNode",
    "ContourNode",
    "ElevationNode",
    "WarpByScalarNode",
    "SampleNode",
    "GlyphNode",
    "StreamlinesNode",
    "ComputeNormalsNode",
    "WarpByVectorNode",
    "LineIntersectionNode",
    "RayTraceNode",
    "EnclosedPointsNode",
    "ImplicitDistanceNode",
    "ClosestPointNode",
    "CollisionNode",
    "ColormapNode",
    "RandomColorsNode",
    "ComposeRgbaNode",
    "VolumePatchNode",
]
