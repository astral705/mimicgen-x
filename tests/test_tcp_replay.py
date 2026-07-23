import pytest

from mimicgen.replay.tcp import parse_object_joint_mappings


def test_parse_object_joint_mappings():
    assert parse_object_joint_mappings(["square_nut=SquareNut_joint0"]) == {
        "square_nut": "SquareNut_joint0"
    }


@pytest.mark.parametrize("value", ["square_nut", "=SquareNut_joint0", "square_nut="])
def test_parse_object_joint_mappings_rejects_invalid_values(value):
    with pytest.raises(ValueError, match="object_name=joint_name"):
        parse_object_joint_mappings([value])
