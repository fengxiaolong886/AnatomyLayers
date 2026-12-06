"""Import HRA United Male v1.5 knee soft tissue into the BodyParts3D atlas.

Run with Python 3, NumPy and SciPy: python scripts/import-male-knee.py SOURCE.glb
The source URL and adaptation notes are in public/ATTRIBUTION.md.
"""

import argparse
import gzip
import hashlib
import json
import struct
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


MODELS = Path(__file__).resolve().parents[1] / "public" / "models"
IDENTIFIERS = {
    "Right": {
        "bones": {"femur": "FJ3365", "tibia": "FJ3387", "fibula": "FJ3366", "patella": "FJ3381"},
        "collateral": "VH_M_right_tibial_collaterial_ligament",
    },
    "Left": {
        "bones": {"femur": "FJ3259", "tibia": "FJ3282", "fibula": "FJ3260", "patella": "FJ3275"},
        "collateral": "VH_M_left_tibial_collateral_ligament",
    },
}
CHUNK_NAME = "male-knee-hra"
SOURCE = "HRA male v1.5"


def read_gltf(source):
    header = source.read(20)
    magic, version, _, json_size, json_type = struct.unpack("<4s4I", header)
    if (magic, version, json_type) != (b"glTF", 2, 0x4E4F534A):
        raise ValueError("Expected a glTF 2.0 binary")
    gltf = json.loads(source.read(json_size))
    _, binary_type = struct.unpack("<2I", source.read(8))
    if binary_type != 0x004E4942:
        raise ValueError("Missing glTF binary data")
    return gltf, source.tell()


def bone_surface(points, bone, knee_height):
    # Restrict the reference samples to the joint, excluding the shafts.
    if bone == "patella":
        return points
    if bone == "femur":
        return points[points[:, 1] < knee_height + 0.065]
    return points[points[:, 1] > knee_height - 0.070]


def fit_knee(source_bones, target_bones):
    source_joint = source_bones["tibia"][:, 1].max()
    target_joint = target_bones["tibia"][:, 1].max()
    source_surfaces = {bone: bone_surface(points, bone, source_joint) for bone, points in source_bones.items()}
    target_surfaces = {bone: bone_surface(points, bone, target_joint) for bone, points in target_bones.items()}
    origin = np.mean([points.mean(axis=0) for points in source_surfaces.values()], axis=0)
    center = np.mean([points.mean(axis=0) for points in target_surfaces.values()], axis=0)
    scale = np.ptp(target_bones["patella"], axis=0).mean() / np.ptp(source_bones["patella"], axis=0).mean()
    initial = np.array([0, 0, 0, np.clip(scale, 0.75, 1.24), 0, 0, 0])

    # Match equivalent bones separately in both directions so a nearby
    # different bone or oversampled surface cannot dominate the registration.
    def residual(values):
        rotation = Rotation.from_rotvec(values[:3]).as_matrix()
        errors = []
        for bone, samples in source_surfaces.items():
            transformed = (samples - origin) @ rotation.T * values[3] + center + values[4:]
            target = target_surfaces[bone]
            forward = cKDTree(target).query(transformed)[0]
            backward = cKDTree(transformed).query(target)[0]
            errors.append(np.concatenate((forward, backward)) / np.sqrt(len(forward) + len(backward)))
        return np.concatenate(errors)

    fit = least_squares(
        residual, initial, bounds=([-0.35] * 3 + [0.75] + [-0.06] * 3, [0.35] * 3 + [1.25] + [0.06] * 3),
        max_nfev=120, diff_step=0.001,
    )
    rotation = Rotation.from_rotvec(fit.x[:3]).as_matrix()
    linear = fit.x[3] * rotation
    offset = center + fit.x[4:] - linear @ origin
    rms = float(np.linalg.norm(residual(fit.x)) / np.sqrt(len(source_surfaces)))
    if not np.isfinite(rms) or rms > 0.012:
        raise ValueError(f"Knee registration too far from reference bones: {rms * 1000:.1f} mm")
    return linear, offset, rms


def import_knees(source_path):
    manifest_path = MODELS / "atlas.json"
    atlas = json.loads(manifest_path.read_text(encoding="utf-8"))
    chunk_url = f"/models/{CHUNK_NAME}.bin"
    if any(chunk["url"] == chunk_url for chunk in atlas["chunks"]):
        raise ValueError("Start with a BodyParts3D male catalogue without the knee supplement")
    original_parts = {part["id"]: part for part in atlas["parts"]}
    original_chunks = {}

    def atlas_positions(part_id):
        part = original_parts[part_id]
        index = part["chunk"]
        if index not in original_chunks:
            original_chunks[index] = gzip.decompress((MODELS / Path(atlas["chunks"][index]["gzip"]).name).read_bytes())
        return np.frombuffer(original_chunks[index], dtype="<f4", count=part["vertexCount"] * 3, offset=part["positions"]).reshape(-1, 3)

    geometry = bytearray()
    source_hash = hashlib.sha256()
    registrations = {}

    def append(data):
        geometry.extend(b"\0" * (-len(geometry) % 4))
        start = len(geometry)
        geometry.extend(data.tobytes())
        return start

    with source_path.open("rb") as source:
        gltf, binary_start = read_gltf(source)
        nodes = {node.get("name"): node for node in gltf["nodes"]}

        def mesh(name):
            node = nodes[name]
            primitives = gltf["meshes"][node["mesh"]]["primitives"]
            if len(primitives) != 1 or primitives[0].get("mode", 4) != 4:
                raise ValueError(f"Unexpected mesh layout for {name}")
            primitive = primitives[0]

            def read_accessor(index, dimensions):
                accessor = gltf["accessors"][index]
                view = gltf["bufferViews"][accessor["bufferView"]]
                dtype = np.dtype({5123: "<u2", 5125: "<u4", 5126: "<f4"}[accessor["componentType"]])
                if view.get("buffer") != 0 or view.get("byteStride", dimensions * dtype.itemsize) != dimensions * dtype.itemsize:
                    raise ValueError(f"Unexpected buffer layout for {name}")
                length = accessor["count"] * dimensions * dtype.itemsize
                source.seek(binary_start + view.get("byteOffset", 0) + accessor.get("byteOffset", 0))
                data = source.read(length)
                if len(data) != length:
                    raise ValueError(f"Incomplete source buffer for {name}")
                source_hash.update(data)
                return np.frombuffer(data, dtype=dtype).reshape(-1, dimensions)

            return (
                read_accessor(primitive["attributes"]["POSITION"], 3),
                read_accessor(primitive["attributes"]["NORMAL"], 3),
                read_accessor(primitive["indices"], 1).ravel(),
            )

        for side, references in IDENTIFIERS.items():
            suffix = side[0]
            source_bones = {bone: mesh(f"VH_M_{bone}_{suffix}")[0] for bone in references["bones"]}
            target_bones = {bone: atlas_positions(part_id) for bone, part_id in references["bones"].items()}
            linear, offset, rms = fit_knee(source_bones, target_bones)
            registrations[side.lower()] = {
                "targetBoneIds": references["bones"], "matrix": linear.tolist(), "translationMeters": offset.tolist(),
                "symmetricBoneSurfaceRmsMillimeters": round(rms * 1000, 2),
            }
            structures = (
                ("anterior-cruciate", "anterior cruciate ligament", f"VH_M_anterior_cruciate_ligament_of_knee_joint_{suffix}"),
                ("posterior-cruciate", "posterior cruciate ligament", f"VH_M_posterior_cruciate_ligament_of_knee_joint_{suffix}"),
                ("anterolateral", "anterolateral ligament of knee", f"VH_M_anterolateral_ligament_of_knee_{suffix}"),
                ("fibular-collateral", "fibular collateral ligament", f"VH_M_fibular_collateral_ligament_{suffix}"),
                ("tibial-collateral", "tibial collateral ligament", references["collateral"]),
                ("patellar", "patellar ligament", f"VH_M_patellar_ligament_{suffix}"),
                ("menisci", "knee menisci", f"VH_M_meniscus_{suffix}"),
            )
            for key, label, source_id in structures:
                positions, normals, indices = mesh(source_id)
                positions = (positions @ linear.T + offset).astype("<f4")
                normals = normals @ np.linalg.inv(linear)
                normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
                normals = np.rint(normals.clip(-1, 1) * 32767).astype("<i2")
                identifier = f"HRA-KNEE-{suffix}-{key.upper()}"
                name = f"{side} {label}"
                atlas["parts"].append({
                    "id": identifier, "name": name, "conceptId": identifier, "system": "connective",
                    "chunk": len(atlas["chunks"]), "positions": append(positions), "normals": append(normals),
                    "indices": append(indices.astype("<u4")), "vertexCount": len(positions), "indexCount": len(indices),
                    "bounds": [positions.min(axis=0).tolist(), positions.max(axis=0).tolist()],
                    "provenance": {"source": SOURCE, "sourceId": source_id, "adaptation": "Estimated per-knee similarity fit to BodyParts3D bones"},
                })
                atlas["concepts"].append({"id": identifier, "name": name, "elements": [identifier]})
                atlas["triangles"] += len(indices) // 3

    compressed = gzip.compress(geometry, compresslevel=9, mtime=0)
    atlas["chunks"].append({"url": chunk_url, "bytes": len(geometry), "gzip": f"{chunk_url}.gz", "gzipBytes": len(compressed)})
    atlas["kneeSupplement"] = {"source": SOURCE, "usedAccessorsSha256": source_hash.hexdigest(), "registration": registrations}
    (MODELS / f"{CHUNK_NAME}.bin.gz").write_bytes(compressed)
    manifest_path.write_text(json.dumps(atlas, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
    print(json.dumps(registrations, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    import_knees(parser.parse_args().source)
