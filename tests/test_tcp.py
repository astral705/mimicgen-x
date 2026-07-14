import numpy as np

from mimicgen.render.tcp import project_tcp


def test_project_tcp_returns_fixed_shape_when_behind_camera():
    pixel, in_frame = project_tcp(
        np.array([0.0, 0.0, -1.0]), np.eye(4), np.eye(3), height=10, width=10
    )
    assert pixel.shape == (3,)
    assert np.isnan(pixel[:2]).all()
    assert pixel[2] == -1
    assert in_frame == 0
