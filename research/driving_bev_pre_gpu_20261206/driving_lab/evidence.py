"""Preserve raw contact decisions and expose their geometry and measurement support."""
import numpy as np
from scipy.spatial.transform import Rotation, Slerp
from scipy.spatial import ConvexHull
from shapely.geometry import Polygon
from shapely.prepared import prep
from shapely.strtree import STRtree

from .common import RAW, legacy
from .dynamics import box, box_corners


class EvidenceWorld:
    def __init__(self):
        physics, _ = legacy()
        self.physics = physics
        self.world = physics.PhysicalWorld(RAW / 'data/physics')
        self.cloud = np.load(RAW / 'data/physics/measured_world.npz')
        self.obstacle_source_ids = np.flatnonzero(~self.world.ground_mask)
        self.known = prep(self.world.known_corridor)
        self.candidate = prep(self.world.candidate_corridor)
        self.edges = STRtree(self.world.edges)

    def boundary_polygon(self, points_world):
        points = np.asarray(points_world)[:, :2]
        fp = Polygon(points[ConvexHull(points).vertices])
        area = max(fp.area, 1e-12)
        known = 1. if self.known.covers(fp) else fp.intersection(self.world.known_corridor).area/area
        candidate = 1. if self.candidate.covers(fp) else fp.intersection(self.world.candidate_corridor).area/area
        return dict(known_drivable_footprint_ratio=float(np.clip(known, 0., 1.)),
            unknown_road_footprint_ratio=float(np.clip(candidate-known, 0., 1.)),
            outside_lane_corridor_ratio=float(np.clip(1-candidate, 0., 1.)),
            road_edge_contact=len(self.edges.query(fp, predicate='intersects'))>0,
            definition='full 3D proxy box projected into metric XY; actual map edge/corridor geometry')

    def explain(self, T, time_s, objects):
        ego = box(T)
        w = self.world
        contact = w.collision(ego, time_s, objects)
        center = ego['pose'][:3, 3]
        ids = np.asarray(w.obstacle_tree.query_ball_point(center-w.origin, 5.), dtype=int)
        xyz = w.obstacles[ids] + w.origin
        local = (xyz-center) @ ego['pose'][:3, :3]
        dims = np.asarray(ego['dimensions'])
        inside = ((abs(local[:, 0]) < dims[0]/2+1e-8) & (abs(local[:, 1]) < dims[1]/2+1e-8)
                  & (local[:, 2] > -dims[2]/2+.15-1e-8) & (local[:, 2] < dims[2]/2+1e-8))
        indices = ids[inside]
        source_ids = self.obstacle_source_ids[indices]
        support = self.world.votes[source_ids]
        dynamic = []
        for obj in objects:
            if obj['track_id'] in contact['dynamic_contacts']:
                dynamic.append(dict(track_id=obj['track_id'], pose=np.asarray(obj['pose']).tolist(),
                    dimensions=obj['dimensions'], corners_world=box_corners(obj).tolist(),
                    source=obj.get('source', 'unknown')))
        static_xyz = xyz[inside]
        nearest_context = np.argsort(np.linalg.norm(xyz-center, axis=1))[:180]
        return dict(time_s=float(time_s), raw_contact=contact,
            evidence_status='DYNAMIC_OBB_CONTACT' if dynamic else ('STATIC_CONTACT_REQUIRES_REVIEW' if len(indices) else 'NO_RAW_CONTACT'),
            contact_geometry='nominal ego 3D box; measured static surface; dynamic GT-size OBB',
            ego_pose_world=np.asarray(T).tolist(), ego_box_corners_world=box_corners(ego).tolist(),
            static_points_world=static_xyz[:64].tolist(), static_point_ids=source_ids[:64].tolist(),
            source_observation_counts=support[:64].tolist(),
            above_proxy_bottom_m=(local[inside, 2]+dims[2]/2)[:64].tolist(),
            context_points_world=xyz[nearest_context].tolist(), dynamic_objects=dynamic,
            road=w.road(ego, time_s),
            classification='Recorded proxy contacts are retained; review status never erases a collision.')


def interpolate_pose(A, B, q):
    A, B = np.asarray(A), np.asarray(B)
    T = np.eye(4)
    T[:3, 3] = (1-q)*A[:3, 3]+q*B[:3, 3]
    T[:3, :3] = Slerp([0, 1], Rotation.from_matrix(np.stack((A[:3, :3], B[:3, :3]))))([q]).as_matrix()[0]
    return T
