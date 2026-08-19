import numpy as np
import pytest

from mimicgen.env_interfaces import transform as tf


def _pose(pos, rot=None):
    p = np.eye(4)
    p[:3, 3] = pos
    if rot is not None:
        p[:3, :3] = rot
    return p


def _rot_x(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


@pytest.fixture
def enabled(monkeypatch):
    monkeypatch.setenv(tf.ENABLE_ENV_VAR, "1")


def test_disabled_by_default(monkeypatch):
    monkeypatch.delenv(tf.ENABLE_ENV_VAR, raising=False)
    assert not tf.is_enabled()
    # every lookup collapses to identity, including ones with no table entry at all
    assert tf.transform_for_gripper("PandaGripper").is_identity
    assert tf.transform_for_gripper("SomeGripperNobodyMeasuredYet").is_identity


def test_unregistered_gripper_raises_when_enabled(enabled):
    with pytest.raises(KeyError, match="measure_gripper_geometry"):
        tf.transform_for_gripper("SomeGripperNobodyMeasuredYet")


def test_lookup_matches_table(enabled):
    for name, offset in tf.GRIPPER_TCP_OFFSET.items():
        assert tf.transform_for_gripper(name).matrix[2, 3] == pytest.approx(offset)


def test_round_trip_is_exact():
    t = tf.EefTransform.from_approach_offset(0.0126)
    pose = _pose([0.3, -0.1, 1.0], _rot_x(0.7))
    assert np.allclose(t.eef_to_site(t.site_to_eef(pose)), pose)
    assert np.allclose(t.site_to_eef(t.eef_to_site(pose)), pose)


def test_offset_is_along_the_pose_own_z_not_world_z():
    """The offset must ride the tool axis: a gripper pointing down the world -y has to be
    shifted along -y, not along +z."""
    t = tf.EefTransform.from_approach_offset(0.01)
    pose = _pose([0.0, 0.0, 0.0], _rot_x(np.pi / 2))     # local +z now points along world -y
    shifted = t.site_to_eef(pose)
    assert np.allclose(shifted[:3, 3], [0.0, -0.01, 0.0], atol=1e-12)
    # a pure translation must never touch the orientation
    assert np.allclose(shifted[:3, :3], pose[:3, :3])


def test_batched_poses():
    t = tf.EefTransform.from_approach_offset(0.005)
    poses = np.stack([_pose([0, 0, 0]), _pose([1, 2, 3], _rot_x(0.3))])
    out = t.site_to_eef(poses)
    assert out.shape == (2, 4, 4)
    assert np.allclose(out[0], t.site_to_eef(poses[0]))
    assert np.allclose(out[1], t.site_to_eef(poses[1]))


def test_cross_embodiment_composition_is_a_constant_tool_axis_shift():
    """The whole scheme reduces to: the target site trajectory is the unaligned one, shifted by
    (delta_src - delta_tgt) along the target's own tool axis. This is the property every claim
    about the change rests on, so pin it down."""
    d_src, d_tgt = 0.0, 0.00347
    t_src = tf.EefTransform.from_approach_offset(d_src)
    t_tgt = tf.EefTransform.from_approach_offset(d_tgt)

    source_site_pose = _pose([0.4, 0.1, 0.9], _rot_x(1.1))
    rigid = _pose([0.05, -0.2, 0.0], _rot_x(-0.4))       # stands in for T_obj' . T_obj^-1

    aligned_site_target = t_tgt.eef_to_site(rigid.dot(t_src.site_to_eef(source_site_pose)))
    unaligned_site_target = rigid.dot(source_site_pose)

    expected = unaligned_site_target.dot(_pose([0, 0, d_src - d_tgt]))
    assert np.allclose(aligned_site_target, expected)
    # and the orientation target is untouched by alignment
    assert np.allclose(aligned_site_target[:3, :3], unaligned_site_target[:3, :3])


def test_same_embodiment_is_a_no_op():
    t = tf.EefTransform.from_approach_offset(0.0055)
    source_site_pose = _pose([0.4, 0.1, 0.9], _rot_x(1.1))
    rigid = _pose([0.05, -0.2, 0.0], _rot_x(-0.4))
    aligned = t.eef_to_site(rigid.dot(t.site_to_eef(source_site_pose)))
    assert np.allclose(aligned, rigid.dot(source_site_pose))
