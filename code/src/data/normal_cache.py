import hashlib
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile

import numpy as np

from .utils import mesh_normals


def cached_normals(vertices, faces, angle, root):
    """Cache only static geometry. Zero normals carry the invalid mask."""
    digest = hashlib.sha256(f'mesh_normals_v1:{float(angle)}'.encode())
    for array in (vertices, faces):
        digest.update(f'{array.shape}:{array.dtype.str}'.encode())
        digest.update(np.ascontiguousarray(array))
    key = digest.hexdigest()
    path = Path(root) / key[:2] / (key + '.npz')
    try:
        with np.load(path, allow_pickle=False) as data:
            vertex, face = data['vertex'], data['face']
            if vertex.shape == vertices.shape and face.shape == (len(faces), 3):
                return vertex, face
    except (FileNotFoundError, BadZipFile, KeyError, ValueError, EOFError):
        pass

    vertex, face = mesh_normals(vertices, faces, angle)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Workers may miss concurrently. Publish only a fully closed archive.
    tmp = NamedTemporaryFile(dir=path.parent, delete=False)
    temporary = Path(tmp.name)
    try:
        with tmp:
            np.savez(tmp, vertex=vertex, face=face)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return vertex, face
