import numpy as np
import pytest

tetgen = pytest.importorskip("tetgen", reason="TetGen optional dependency is missing")

import zmesh
from zmesh import TetgenOptions


def _cube_labels():
  labels = np.zeros((16, 16, 16), dtype=np.uint32)
  labels[3:-3, 3:-3, 3:-3] = 7
  return labels


@pytest.fixture(scope="module")
def mesher():
  mesher = zmesh.Mesher((1.0, 1.0, 1.0))
  mesher.mesh(_cube_labels())
  yield mesher
  mesher.clear()


def test_tetgen_improve_with_defaults(mesher):
  mesh = mesher.get(7, tetgen_improve=True)
  assert mesh.id == 7
  assert mesh.vertices.dtype == np.float32
  assert mesh.faces.dtype == np.uint32
  assert mesh.vertices.size > 0
  assert mesh.faces.size > 0


def test_tetgen_improve_with_custom_dict(mesher):
  mesh = mesher.get(
    7,
    tetgen_improve={
      "minratio": 1.05,
      "mindihedral": 5.0,
      "smooth_maxiter": 5,
      "steinerleft": 50000,
    },
  )
  assert mesh.faces.ndim == 2
  assert mesh.vertices.shape[1] == 3


def test_tetgen_improve_with_dataclass_and_normals(mesher):
  opts = TetgenOptions(minratio=1.02, mindihedral=8.0, smooth_maxiter=12)
  mesh = mesher.get(7, tetgen_improve=opts, normals=True)
  assert mesh.normals is not None
  assert mesh.normals.shape == mesh.vertices.shape
