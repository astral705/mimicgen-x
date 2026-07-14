from xml.etree import ElementTree

from mimicgen.utils.xml_utils import add_camera_to_xml


def test_add_world_camera_writes_fovy():
    xml = '<mujoco><worldbody /></mujoco>'
    result = add_camera_to_xml(xml, "third_view_0", (1, 2, 3), (1, 0, 0, 0), 45)
    camera = ElementTree.fromstring(result).find(".//camera")
    assert camera.attrib == {
        "name": "third_view_0",
        "mode": "fixed",
        "pos": "1 2 3",
        "quat": "1 0 0 0",
        "fovy": "45",
    }
