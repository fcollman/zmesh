from __future__ import annotations

from dataclasses import dataclass
import warnings
from typing import Any, Dict, Mapping, Optional, Union

import numpy as np

from .mesh import Mesh

__all__ = [
  "TetgenOptions",
  "improve_with_tetgen",
]


class TetgenUnavailableError(ImportError):
  """Raised when the optional tetgen dependency cannot be imported."""


def _import_tetgen():
  try:
    import tetgen  # type: ignore
  except ImportError as exc:
    raise TetgenUnavailableError(
      "TetGen support requires the optional 'tetgen' package. "
      "Install via `pip install zmesh[tetgen]` or `pip install tetgen`."
    ) from exc
  return tetgen


@dataclass(slots=True)
class TetgenOptions:
  """
  Convenience container for TetGen's mesh improvement knobs.

  Parameters mirror the most commonly tuned improvement switches exposed by
  :meth:`tetgen.TetGen.tetrahedralize`. Any parameter left as ``None`` uses
  TetGen's built-in default.
  """

  switches: Optional[str] = None
  quality: Optional[bool] = True
  minratio: Optional[float] = 1.1
  mindihedral: Optional[float] = 10.0
  nobisect: Optional[bool] = False
  steinerleft: Optional[int] = 200000
  opt_scheme: Optional[int] = 7
  opt_iterations: Optional[int] = 5
  opt_max_flip_level: Optional[int] = 3
  opt_max_edge_ratio: Optional[float] = None
  opt_max_asp_ratio: Optional[float] = None
  smooth_cirterion: Optional[int] = 1
  smooth_maxiter: Optional[int] = 15
  smooth_alpha: Optional[float] = 0.2
  maxvolume: Optional[float] = None
  maxvolume_length: Optional[float] = None
  verbose: Optional[Union[bool, float]] = None

  def as_kwargs(self) -> Dict[str, Any]:
    """Return a compact dictionary usable with ``TetGen.tetrahedralize``."""
    params: Dict[str, Any] = {
      "switches": self.switches,
      "quality": self.quality,
      "minratio": self.minratio,
      "mindihedral": self.mindihedral,
      "nobisect": self.nobisect,
      "steinerleft": self.steinerleft,
      "opt_scheme": self.opt_scheme,
      "opt_iterations": self.opt_iterations,
      "opt_max_flip_level": self.opt_max_flip_level,
      "opt_max_edge_ratio": self.opt_max_edge_ratio,
      "opt_max_asp_ratio": self.opt_max_asp_ratio,
      "smooth_cirterion": self.smooth_cirterion,
      "smooth_maxiter": self.smooth_maxiter,
      "smooth_alpha": self.smooth_alpha,
      "maxvolume": self.maxvolume,
      "maxvolume_length": self.maxvolume_length,
      "verbose": self.verbose,
    }
    return { key: value for key, value in params.items() if value is not None }


TetgenImprovementConfig = Optional[Union[
  bool,
  str,
  TetgenOptions,
  Mapping[str, Any],
]]


def _normalize_options(options: TetgenImprovementConfig) -> Optional[Dict[str, Any]]:
  if options is None or options is False:
    return None

  if options is True:
    options = TetgenOptions()

  if isinstance(options, str):
    return { "switches": options }

  if isinstance(options, TetgenOptions):
    return options.as_kwargs()

  if isinstance(options, Mapping):
    return {
      key: value for key, value in options.items()
      if value is not None
    }

  raise TypeError(
    "tetgen options must be a bool, switch string, mapping, or TetgenOptions instance. "
    f"Received type: {type(options)}"
  )


def improve_with_tetgen(
  mesh: Mesh,
  options: TetgenImprovementConfig = True,
) -> Mesh:
  """
  Run TetGen's surface improvement / tetrahedralization pipeline and return the
  resulting surface mesh restricted to the object boundary.
  """
  if mesh.empty():
    return mesh

  tetra_kwargs = _normalize_options(options)
  if tetra_kwargs is None:
    return mesh

  tetgen = _import_tetgen()

  vertices = np.asarray(mesh.vertices, dtype=np.float64, order="C")
  faces = np.asarray(mesh.faces, dtype=np.int32, order="C")

  if faces.size == 0 or vertices.size == 0:
    return mesh

  tet = tetgen.TetGen(vertices, faces)
  # Make sure the surface is watertight before improvement. Skip silently if
  # pymeshfix (required by TetGen) is unavailable.
  try:
    tet.make_manifold()
  except ImportError:
    warnings.warn(
      "TetGen surface cleanup skipped because pymeshfix is not installed. "
      "Install the 'pymeshfix' package to enable manifold repair.",
      RuntimeWarning,
      stacklevel=2,
    )

  # TetGen defaults to quality=True already, but ensure downstream tweaks have a
  # known baseline when users only pass switches or sparse mappings.
  tetra_kwargs.setdefault("quality", True)

  try:
    nodes, _, _, _ = tet.tetrahedralize(**tetra_kwargs)
  except Exception as exc:  # pragma: no cover - tetgen raises generic RuntimeError
    raise RuntimeError(f"TetGen failed to improve mesh id={mesh.id}") from exc

  trifaces = tet.trifaces.copy()
  improved = Mesh(
    vertices=np.asarray(nodes, dtype=np.float32),
    faces=np.asarray(trifaces, dtype=np.uint32),
    normals=None,
    id=mesh.id,
  )
  return improved
