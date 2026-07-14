"""Focused MuJoCo XML changes used by dataset rendering."""

from xml.etree import ElementTree


def add_camera_to_xml(xml, name, pos, quat_wxyz, fovy, parent_body=None):
    """Add a fixed camera to a MuJoCo XML document and return its string form."""
    root = ElementTree.fromstring(xml)
    parent = root.find("worldbody") if parent_body is None else root.find(f".//body[@name='{parent_body}']")
    if parent is None:
        location = "worldbody" if parent_body is None else f"body {parent_body!r}"
        raise ValueError(f"cannot add camera: missing {location}")
    if root.find(f".//camera[@name='{name}']") is not None:
        raise ValueError(f"camera {name!r} already exists")
    ElementTree.SubElement(
        parent,
        "camera",
        name=name,
        mode="fixed",
        pos=" ".join(map(str, pos)),
        quat=" ".join(map(str, quat_wxyz)),
        fovy=str(fovy),
    )
    return ElementTree.tostring(root, encoding="unicode")
