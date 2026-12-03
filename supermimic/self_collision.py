"""Full-body self-contact policy: fixed assemblies and direct neighbours excluded."""
from functools import lru_cache
import xml.etree.ElementTree as ET


@lru_cache(maxsize=None)
def collision_topology(urdf_path):
    root = ET.parse(urdf_path).getroot()
    parents = {j.find('child').get('link'): (j.find('parent').get('link'), j.get('type'))
               for j in root.findall('joint')}
    segments = {}
    for link in root.findall('link'):
        name = segment = link.get('name')
        while segment in parents and parents[segment][1] == 'fixed':
            segment = parents[segment][0]
        segments[name] = segment
    adjacent = {frozenset((segments[child], segments[parent]))
                for child, (parent, _) in parents.items()
                if segments[child] != segments[parent]}
    return segments, adjacent


def self_collision_allowed(a, b, urdf_path):
    segments, adjacent = collision_topology(urdf_path)
    a, b = segments[a], segments[b]
    return a != b and frozenset((a, b)) not in adjacent


def configure_body_self_filters(builder, urdf_path):
    """Keep original shapes for ground; only the new hulls collide with the robot."""
    segments, _ = collision_topology(urdf_path)
    names = [label.rsplit('/', 1)[-1] for label in builder.body_label]
    shapes = [s for s, body in enumerate(builder.shape_body)
              if body >= 0 and names[body] in segments]
    active = set(shapes)
    hulls = {s for s in shapes if builder.shape_label[s].endswith(
        ('/ankle_self_hull', '/body_self_hull'))}
    filters = {(min(s, t), max(s, t)) for s, t in builder.shape_collision_filter_pairs
               if s not in active or t not in active}
    for k, s in enumerate(shapes):
        for t in shapes[k + 1:]:
            if s not in hulls or t not in hulls or not self_collision_allowed(
                    names[builder.shape_body[s]], names[builder.shape_body[t]], urdf_path):
                filters.add((s, t))
    builder.shape_collision_filter_pairs = sorted(filters)
