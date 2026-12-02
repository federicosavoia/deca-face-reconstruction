"""Read the actual OBJ exports and capture comparable orthographic views."""
from pathlib import Path
import textwrap

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from cpu_renderer import orthographic_view


def font(size):
    for name in ("DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


def read_obj(path):
    vertices, faces = [], []
    with Path(path).open() as stream:
        for line in stream:
            if line.startswith("v "):
                vertices.append([float(n) for n in line.split()[1:4]])
            elif line.startswith("f "):
                faces.append([int(token.split("/")[0]) - 1 for token in line.split()[1:4]])
    v, f = np.asarray(vertices, np.float64), np.asarray(faces, np.int32)
    if (v.ndim != 2 or f.ndim != 2 or len(v) < 3 or len(f) < 1 or not np.isfinite(v).all()
            or f.min() < 0 or f.max() >= len(v) or len(np.unique(f)) < 3):
        raise ValueError(f"{path.name} is not a finite, indexed triangle mesh.")
    return v, f


def mesh_info(directory, role):
    coarse, coarse_faces = read_obj(directory / (role + ".obj"))
    vertices, faces = read_obj(directory / (role + "_detail.obj"))
    if len(vertices) <= len(coarse):
        raise ValueError("The detailed OBJ does not contain a denser surface.")
    with np.load(directory / "geometry_metadata.npz") as stored:
        meta = {k: stored[k] for k in stored.files}
    rotation = cv2.Rodrigues(meta["pose"][:3].astype(float))[0]
    canonical = vertices @ rotation
    bounds = np.stack([canonical.min(0), canonical.max(0)])
    return {"vertices": canonical, "faces": faces, "centre": bounds.mean(0),
            "span": (bounds[1] - bounds[0]).max(), "meta": meta,
            "canonical_landmarks": meta["landmarks_world"] @ rotation,
            "counts": (len(coarse), len(coarse_faces), len(vertices), len(faces))}


def labelled(im, title, caption):
    if not isinstance(im, Image.Image):
        im = Image.fromarray(im)
    out = Image.new("RGB", (im.width, im.height + 86), "#f2f4f6")
    out.paste(im, (0, 0))
    draw = ImageDraw.Draw(out)
    draw.line((28, im.height, im.width - 28, im.height), fill="#a9b5bc", width=1)
    draw.text((28, im.height + 11), title, font=font(23), fill="#15242c")
    draw.text((28, im.height + 49), caption, font=font(15), fill="#455861")
    return out


def render_views(info, role, scale, figures, facing):
    raw_side = None
    for name, angle in (("front", 0), ("side", 90 if facing == "right" else -90)):
        rgb = orthographic_view(info["vertices"], info["faces"], angle, info["centre"], scale)
        title = f"{role.capitalize()} photograph | {name.capitalize()} view"
        caption = f"Source mesh: {role}_detail.obj   /   Orthographic camera   /   Yaw {angle} degrees"
        labelled(rgb, title, caption).save(figures / f"{role}_input_{name}_view.png")
        if name == "side":
            raw_side = Image.fromarray(rgb)
    return raw_side


def transform_xy(xy, matrix):
    return np.column_stack((xy, np.ones(len(xy)))) @ matrix.T[:, :2]


def similarity(a, b):
    """Rotation, translation and uniform scale from two distinct 2-D anchors."""
    source = a[1] - a[0]
    target = b[1] - b[0]
    denom = source @ source
    if denom < 1e-10 or np.linalg.norm(target) < 1:
        raise ValueError("Coincident reference landmarks.")
    real = source @ target / denom
    imag = (source[0]*target[1] - source[1]*target[0]) / denom
    linear = np.array([[real, -imag], [imag, real]])
    mat = np.eye(3)
    mat[:2, :2] = linear
    mat[:2, 2] = b[0] - linear @ a[0]
    return mat


def frontal_comparison(info, record, original_to_work):
    pts = (info["meta"]["landmarks_crop"] + 1.) * 112.
    to_crop = info["meta"]["work_to_crop"] @ original_to_work
    pts = transform_xy(pts, np.linalg.inv(to_crop))
    obs = {k: np.array(v, float) for k, v in record["marks"].items()}
    unit_photo = np.linalg.norm(obs["outer_eye_right"] - obs["outer_eye_left"])
    unit_mesh = np.linalg.norm(pts[45] - pts[36])
    results = {}
    for name, ids in (("nose", (31, 35)), ("mouth", (48, 54))):
        photo = np.linalg.norm(obs[name + "_right"] - obs[name + "_left"]) / unit_photo
        mesh = np.linalg.norm(pts[ids[1]] - pts[ids[0]]) / unit_mesh
        results[name] = (100 * photo, 100 * mesh)
    return results


def profile_check(info, raw_side, scale, reference, photo_path, target, role="frontal"):
    marks = reference["marks"]
    orient = 1 if reference["facing"] == "right" else -1
    lm = info["canonical_landmarks"] - info["centre"]
    pixels = np.column_stack((400 + scale * orient * lm[:, 2], 400 - scale * lm[:, 1]))
    anchors = np.asarray([marks["bridge"], marks["chin"]], dtype=float)
    matrix = similarity(pixels[[27, 8]], anchors)
    placed = transform_xy(pixels, matrix)
    distance = np.linalg.norm(anchors[1] - anchors[0])
    errors = {name: 100 * orient * (placed[idx, 0] - marks[name][0]) / distance
              for name, idx in (("nose_tip", 30), ("upper_lip", 51), ("lower_lip", 57))}
    photo = ImageOps.exif_transpose(Image.open(photo_path)).convert("RGB")
    aligned = raw_side.transform(photo.size, Image.Transform.AFFINE,
                                 np.linalg.inv(matrix)[:2].ravel(), Image.Resampling.BICUBIC,
                                 fillcolor=(242, 244, 246))
    # Fix both panels to exactly the same photo coordinates after the two-point alignment.
    crop = tuple(reference["manual_square"])
    panels = [im.crop(crop).resize((544, 544), Image.Resampling.LANCZOS) for im in (photo, aligned)]
    plate = Image.new("RGB", (1088, 586), "white")
    for j, panel in enumerate(panels):
        plate.paste(panel, (544*j, 0))
    draw = ImageDraw.Draw(plate)
    draw.text((12, 554), "Actual profile photo", fill="#18262c", font=font(18))
    draw.text((556, 554), f"Side view from {role} input only", fill="#18262c", font=font(18))
    plate.save(target)
    return errors


def capture_error(log, output, role):
    tail = Path(log).read_text(encoding="utf-8", errors="replace").strip().splitlines()[-13:]
    lines = [wrapped for line in tail for wrapped in textwrap.wrap(line, width=106) or [""]][-23:]
    im = Image.new("RGB", (1350, 105 + 24*len(lines)), "#172229")
    d = ImageDraw.Draw(im)
    d.text((25, 16), f"{role.capitalize()} input | Actual run log", font=font(24), fill="white")
    for i, line in enumerate(lines):
        d.text((25, 70 + 24*i), line, font=font(17), fill="#dbe7ed")
    im.save(output)


def interactive_viewer(geometries, destination):
    """Write an offline orbit viewer for the exact re-opened meshes."""
    import plotly.graph_objects as go

    fig = go.Figure()
    for i, (role, data) in enumerate(geometries.items()):
        vertices = np.round(data["vertices"] - data["centre"], 7)
        triangles = data["faces"]
        fig.add_trace(go.Mesh3d(x=vertices[:, 0], y=vertices[:, 1], z=vertices[:, 2],
                                i=triangles[:, 0], j=triangles[:, 1], k=triangles[:, 2],
                                name=role.capitalize() + " input", visible=i == 0,
                                color="#cdbca9", flatshading=False, hoverinfo="skip",
                                lighting=dict(ambient=.52, diffuse=.78, specular=.12, roughness=.85)))
    controls = []
    for i, role in enumerate(geometries):
        mask = [j == i for j in range(len(geometries))]
        controls.append(dict(label=role.capitalize() + " input", method="update",
                             args=[{"visible": mask}, {"title.text": role.capitalize() + " input · detailed mesh"}]))
    extent = max(data["span"] for data in geometries.values()) * .56
    axes = dict(visible=False, range=[-extent, extent])
    fig.update_layout(title=next(iter(geometries)).capitalize() + " input · detailed mesh",
                      scene=dict(xaxis=axes, yaxis=axes, zaxis=axes, aspectmode="cube",
                                 dragmode="orbit", camera=dict(up=dict(x=0,y=1,z=0),
                                                              eye=dict(x=0,y=0,z=1.75))),
                      updatemenus=[dict(type="buttons", direction="right", x=0, y=1.03, buttons=controls)],
                      margin=dict(l=5,r=5,b=5,t=95), paper_bgcolor="#f4f4f2", showlegend=False)
    fig.write_html(str(destination), include_plotlyjs="directory", full_html=True,
                   config={"displaylogo": False, "scrollZoom": True})
