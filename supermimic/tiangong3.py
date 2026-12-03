"""Tiangong3 29-DoF robot asset and dynamics configuration.

Effort/velocity limits come from the supplied URDF, except the parallel ankle and
the arm's 25 N*m motors. Armature combines the actuator datasheet with
system identification, which also gives the joints' Coulomb and viscous friction.
Actuator delay and errors of gains, masses, armature and friction are opt-in
randomization (supermimic/dr.py).
"""
import math
import os
import re
import xml.etree.ElementTree as ET

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data')
URDF_PATH = os.path.join(DATA_DIR, 'tiangong3_urdf-V3', 'urdf', 'tiangong3.urdf')
MJCF_PATH = os.path.join(DATA_DIR, 'tiangong3_generated_v3', 'tiangong3.xml')
USD_PATH = os.path.join(DATA_DIR, 'tiangong3_usd_v3', 'tiangong3', 'tiangong3.usda')
USD_DIR = os.path.dirname(os.path.dirname(USD_PATH))
_tree = ET.parse(URDF_PATH).getroot()
JOINT_NAMES = [j.get('name') for j in _tree.findall('joint') if j.get('type') != 'fixed']
TRACKED_BODIES = [
    'pelvis', 'hip_roll_l_link', 'knee_pitch_l_link', 'ankle_roll_l_link',
    'hip_roll_r_link', 'knee_pitch_r_link', 'ankle_roll_r_link', 'waist_pitch_link',
    'shoulder_roll_l_link', 'elbow_pitch_l_link', 'wrist_roll_l_link',
    'shoulder_roll_r_link', 'elbow_pitch_r_link', 'wrist_roll_r_link',
]
TORSO_BODY = 'waist_pitch_link'
DEFAULT_MOTION = os.path.join(DATA_DIR, 'motions')
DEFAULT_JOINT_POS = {
    'hip_pitch_[lr]_joint': -0.25, 'knee_pitch_[lr]_joint': 0.5,
    'ankle_pitch_[lr]_joint': -0.25, 'elbow_pitch_[lr]_joint': -0.3,
    'shoulder_roll_l_joint': 0.3, 'shoulder_roll_r_joint': -0.3,
}
_PD = {
    'hip_pitch': (900.,57.), 'hip_roll': (900.,57.), 'hip_yaw': (660.,42.),
    'knee_pitch': (1020.,72.), 'ankle_pitch': (55.,3.4), 'ankle_roll': (55.,3.4),
    'waist_yaw': (670.,41.), 'waist_roll': (670.,41.), 'waist_pitch': (670.,41.),
    'shoulder_pitch': (100.,7.4), 'shoulder_roll': (100.,7.4), 'shoulder_yaw': (90.,5.9),
    'elbow_pitch': (90.,5.9), 'elbow_yaw': (35.,2.4), 'wrist_pitch': (35.,2.4), 'wrist_roll': (35.,2.4),
}
ANKLE_EFFORT, ANKLE_SCALE_EFFORT = 100., 55.
ARM36_EFFORT, ARM36_VELOCITY = 25., 117 * 2 * math.pi / 60
ARM36_JOINTS = ('elbow_yaw', 'wrist_pitch', 'wrist_roll')
_SHEET_ARMATURE = {
    'hip_pitch': .228591949, 'hip_roll': .228591949, 'hip_yaw': .167733009, 'knee_pitch': .319057142,
    'ankle_pitch': .013878881, 'ankle_roll': .013878881,
    'waist_yaw': .17185777, 'waist_roll': .167733009, 'waist_pitch': .167733009,
    'shoulder_pitch': .029724771, 'shoulder_roll': .029724771, 'shoulder_yaw': .023750443, 'elbow_pitch': .023750443,
    'elbow_yaw': .005788523, 'wrist_pitch': .005788523, 'wrist_roll': .005788523,
}
_IDENTIFIED = {
    'hip_pitch': (.2316, .8633, 1.021), 'hip_roll': (.2744, 1.254, 1.425), 'hip_yaw': (.1329, .5304, .8229),
    'knee_pitch': (.3585, .4794, 2.248), 'ankle_pitch': (.01978, .3208, .3989), 'ankle_roll': (.01622, .3242, .2620),
    'waist_yaw': (.4093, .7213, 1.332), 'waist_roll': (.7720, 2.473, .9304), 'waist_pitch': (1.149e-8, .6205, 1.316),
    'shoulder_pitch': (.01462, .1066, .8078), 'shoulder_roll': (.009143, .03269, 1.550),
    'shoulder_yaw': (.002233, .01707, .6642), 'elbow_pitch': (1.393e-7, 3.693e-5, .4363),
    'elbow_yaw': (.007620, .05393, .2489), 'wrist_pitch': (.002151, .04012, .1998), 'wrist_roll': (.005661, .02872, .1749),
}
_limits = {j.get('name'): j.find('limit') for j in _tree.findall('joint') if j.get('type') != 'fixed'}

DYNAMICS = ('identified', 'wide_dr')
WIDE_DR_ARMATURE_RANGE = (0.002, 0.060)
WIDE_DR_FRICTION_RANGE = (0.001, 0.6)
_dynamics = 'identified'
_datasheet_armature = False
_leg_effort_caps = None
_ankle_effort = None
_ankle_pd = None

def _key(name):
    return re.sub(r'_[lr]_joint$', '', name).removesuffix('_joint')

def _pd(key):
    return _ankle_pd if _ankle_pd is not None and key in ('ankle_pitch', 'ankle_roll') else _PD[key]

def joint_dynamics(name):
    """(armature, viscous friction, Coulomb friction) of the simulated joint.

    With CAD inertias, identified armature is used where it stays within a factor of 2 of the
    datasheet (legs, ankles, elbow yaw, wrist roll); elsewhere the datasheet value is used."""
    use_sheet = _datasheet_armature and not _key(name).startswith("ankle_")
    if _dynamics == 'wide_dr':
        f = sum(WIDE_DR_FRICTION_RANGE) / 2
        return (_SHEET_ARMATURE[_key(name)] if use_sheet else sum(WIDE_DR_ARMATURE_RANGE) / 2), f, f
    sheet = _SHEET_ARMATURE[_key(name)]
    arm, fv, fc = _IDENTIFIED[_key(name)]
    return (sheet if use_sheet else arm if 0.5 <= arm / sheet <= 2.0 else sheet), fv, fc

def motor_params(name, *, apply_leg_caps=True):
    kp, kd = _pd(_key(name))
    key = _key(name)
    lim = _limits[name]
    if _dynamics == 'wide_dr':
        effort = ANKLE_SCALE_EFFORT if key.startswith('ankle') else float(lim.get('effort'))
        vel = float(lim.get('velocity'))
    else:
        effort = ANKLE_EFFORT if key.startswith('ankle') else ARM36_EFFORT if key in ARM36_JOINTS else float(lim.get('effort'))
        vel = ARM36_VELOCITY if key in ARM36_JOINTS else float(lim.get('velocity'))
    if _ankle_effort is not None and key in ('ankle_pitch', 'ankle_roll'):
        effort = _ankle_effort[0 if key == 'ankle_pitch' else 1]
    if apply_leg_caps and _leg_effort_caps is not None:
        keys = ('hip_pitch', 'hip_roll', 'hip_yaw', 'knee_pitch')
        if key in keys:
            effort = min(effort, _leg_effort_caps[keys.index(key)])
    return effort, vel, kp, kd, joint_dynamics(name)[0]

def action_scale(name):
    key = _key(name)
    effort = ANKLE_SCALE_EFFORT if key.startswith('ankle') else float(_limits[name].get('effort'))
    return 0.5 * effort / _pd(key)[0]

def drive_params(name):
    """(effort limit, velocity limit, Kp, Kd) of the simulated joint drive."""
    return motor_params(name)[:4]

def default_joint_pos_list():
    return [next((v for pat,v in DEFAULT_JOINT_POS.items() if re.fullmatch(pat,n)),0.) for n in JOINT_NAMES]

_parent = {j.find('child').get('link'): (j.find('parent').get('link'), j.get('type')) for j in _tree.findall('joint')}
MASS_SEGMENTS = [l.get('name') for l in _tree.findall('link') if l.get('name') not in _parent] + \
    [j.find('child').get('link') for j in _tree.findall('joint') if j.get('type') != 'fixed']

def mass_segment(link):
    while _parent.get(link, (None, None))[1] == 'fixed':
        link = _parent[link][0]
    return MASS_SEGMENTS.index(link)

SELF_COLLISION_PAIRS = ((r'.*', r'.*'),)
FRICTION_RANGE = (0.6, 1.6)

def _actuators():
    acts = {}
    for name in JOINT_NAMES:
        effort, vel, kp, kd, arm = motor_params(name)
        _, fv, fc = joint_dynamics(name)
        acts[name] = ImplicitActuatorCfg(joint_names_expr=[name], effort_limit_sim=effort,
            velocity_limit_sim=vel, stiffness=kp, damping=kd, armature=arm, friction=fc, viscous_friction=fv)
    return acts

def set_dynamics(name, datasheet_armature=False, ankle_effort=None, leg_effort_caps=None, ankle_pd=None):
    """Switch the joint dynamics preset (see DYNAMICS); call before building the task or the simulator."""
    global _dynamics, _datasheet_armature, _ankle_effort, _leg_effort_caps, _ankle_pd
    if ankle_pd is not None:
        if len(ankle_pd) != 2 or not all(math.isfinite(v) and v > 0 for v in ankle_pd):
            raise ValueError("ankle_pd needs a finite positive (Kp, Kd) of the serial ankle joints")
        ankle_pd = tuple(float(v) for v in ankle_pd)
    _ankle_pd = ankle_pd
    if name not in DYNAMICS:
        raise ValueError(f"unknown dynamics {name!r}; choose from {', '.join(DYNAMICS)}")
    if ankle_effort is not None:
        if len(ankle_effort) != 2 or not all(math.isfinite(v) and v > 0 for v in ankle_effort):
            raise ValueError("ankle_effort needs two finite positive torque limits (pitch, roll) [N*m]")
        ankle_effort = tuple(float(v) for v in ankle_effort)
    if leg_effort_caps is not None:
        if len(leg_effort_caps) != 4 or not all(math.isfinite(v) and v > 0 for v in leg_effort_caps):
            raise ValueError("leg_effort_caps needs four finite positive Nm limits: hip pitch/roll/yaw, knee pitch")
        leg_effort_caps = tuple(float(v) for v in leg_effort_caps)
    _leg_effort_caps = leg_effort_caps
    _ankle_effort = ankle_effort
    _dynamics = name
    _datasheet_armature = datasheet_armature
    ROBOT_CFG.actuators = _actuators()

def get_dynamics():
    return _dynamics

acts = _actuators()
ROBOT_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(usd_path=USD_PATH, variants={'Physics':'mujoco'},
        activate_contact_sensors=False,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(disable_gravity=False,linear_damping=0.,angular_damping=0.),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(enabled_self_collisions=False)),
    init_state=ArticulationCfg.InitialStateCfg(pos=(0.,0.,.95),joint_pos=DEFAULT_JOINT_POS,joint_vel={'.*':0.}),
    soft_joint_pos_limit_factor=.9, actuators=acts,
)
