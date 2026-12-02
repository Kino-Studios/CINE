"""What gazebo_sim.launch.py changes to fly each method; free of ROS imports so CI can test it.

'baseline' is plain ego-planner on the static route, the paper's comparison: no filming arc,
focus-entry waypoints, subject tracking, cinematic B-spline filter or camera-yaw stage.
"""

from dataclasses import dataclass

METHODS = ('cine', 'baseline')
# The baseline's filming window for the scorer; /cinematography/framing_active stays false.
BASELINE_FRAMING_TOPIC = '/cinematography/baseline_framing_active'


@dataclass(frozen=True)
class MethodSwitches:
    generator_parameters: dict
    cinematic_run_arguments: dict
    extra_recorded_topics: tuple[str, ...]
    adapter_parameters: dict


def method_switches(method: str) -> MethodSwitches:
    if method == 'cine':
        return MethodSwitches(
            generator_parameters={},
            cinematic_run_arguments={},
            extra_recorded_topics=(),
            adapter_parameters={},
        )

    if method == 'baseline':
        return MethodSwitches(
            generator_parameters={'baseline_mode': True},
            cinematic_run_arguments={'use_cinematic_bspline': 'false'},
            extra_recorded_topics=(BASELINE_FRAMING_TOPIC,),
            adapter_parameters={'cinematic_yaw': False},
        )

    raise ValueError(f"method '{method}' is not one of {', '.join(METHODS)}")
