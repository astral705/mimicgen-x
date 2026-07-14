"""Small helpers for the project's single robosuite runtime target."""

import robosuite


ROBOSUITE_VERSION = "1.5.2"


def require_robosuite_1_5_2():
    """Fail early when the installed simulator differs from the supported API."""
    if robosuite.__version__ != ROBOSUITE_VERSION:
        raise RuntimeError(
            f"mimicgen-x requires robosuite=={ROBOSUITE_VERSION}, "
            f"found {robosuite.__version__}"
        )


def get_arm_controller(robot, arm="right"):
    """Return a robosuite 1.5.2 composite controller part."""
    require_robosuite_1_5_2()
    return robot.composite_controller.part_controllers[arm]


def get_eef_site_name(robot, arm="right"):
    """Return the MuJoCo reference site used by the arm controller."""
    return get_arm_controller(robot, arm=arm).ref_name
