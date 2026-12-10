from PIL import Image
import logging
import os
import numpy as np

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

def load_obj(filename):
    vertices = []
    triangles = []
    with open(filename, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if parts[0] == "v" and len(parts) >= 4:
                vertices.append(np.array([float(parts[1]), float(parts[2]), float(parts[3])], dtype=float))
            elif parts[0] == "f":
                indices = [int(p.split("/")[0]) for p in parts[1:]]
                indices = [i - 1 if i > 0 else len(vertices) + i for i in indices]
                for i in range(1, len(indices) - 1):
                    triangles.append([vertices[indices[0]].copy(), vertices[indices[i]].copy(), vertices[indices[i + 1]].copy()])
    return triangles

def rotate_model(triangles, angle_x=0, angle_y=0, angle_z=0):
    if not triangles:
        return triangles
    all_pts = np.vstack(triangles)
    center = (all_pts.min(axis=0) + all_pts.max(axis=0)) / 2
    ax, ay, az = np.radians([angle_x, angle_y, angle_z])
    Rx = np.array([[1, 0, 0], [0, np.cos(ax), -np.sin(ax)], [0, np.sin(ax), np.cos(ax)]])
    Ry = np.array([[np.cos(ay), 0, np.sin(ay)], [0, 1, 0], [-np.sin(ay), 0, np.cos(ay)]])
    Rz = np.array([[np.cos(az), -np.sin(az), 0], [np.sin(az), np.cos(az), 0], [0, 0, 1]])
    R = Rz @ Ry @ Rx
    return [[R @ (p - center) + center for p in tri] for tri in triangles]

def translate_model(triangles, dx=0, dy=0, dz=0):
    offset = np.array([dx, dy, dz], dtype=float)
    return [[p + offset for p in tri] for tri in triangles]

def fit_model(triangles, target_size):
    if not triangles:
        return triangles
    all_pts = np.vstack(triangles)
    mins = all_pts.min(axis=0)
    maxs = all_pts.max(axis=0)
    size = max((maxs - mins).max(), 1e-6)
    scale = target_size / size
    center = (mins + maxs) / 2
    return [[(p - center) * scale for p in tri] for tri in triangles]

def create_ocean(outer_radius=270, inner_radius=65, sea_level=35, rings=12, segments=180):
    triangles = []
    radii = np.linspace(inner_radius, outer_radius, rings + 1)
    angles = np.linspace(0, 2 * np.pi, segments + 1)
    for ri in range(rings):
        r1 = radii[ri]
        r2 = radii[ri + 1]
        for ai in range(segments):
            a1 = angles[ai]
            a2 = angles[ai + 1]
            p1 = np.array([r1 * np.cos(a1), r1 * np.sin(a1), sea_level])
            p2 = np.array([r2 * np.cos(a1), r2 * np.sin(a1), sea_level])
            p3 = np.array([r2 * np.cos(a2), r2 * np.sin(a2), sea_level])
            p4 = np.array([r1 * np.cos(a2), r1 * np.sin(a2), sea_level])
            triangles.append([p1, p2, p3])
            triangles.append([p1, p3, p4])
    return triangles

def normalize(v):
    length = np.linalg.norm(v)
    if length < 1e-12:
        return v
    return v / length

def make_camera(camera_position, target, world_up=np.array([0.0, 0.0, 1.0])):
    camera_position = np.array(camera_position, dtype=float)
    target = np.array(target, dtype=float)
    world_up = np.array(world_up, dtype=float)
    forward = normalize(target - camera_position)
    right = normalize(np.cross(forward, world_up))
    up = normalize(np.cross(right, forward))
    return camera_position, right, up, forward

def camera_transform(triangles, camera_position, right, up, forward):
    transformed = []
    for tri in triangles:
        new_tri = []
        for p in tri:
            relative = p - camera_position
            cx = np.dot(relative, right)
            cy = np.dot(relative, up)
            cz = np.dot(relative, forward)
            new_tri.append(np.array([cx, cy, cz]))
        transformed.append(new_tri)
    return transformed

def project_perspective(triangles, width, height, focal_length=420, near_plane=5.0):
    projected = []
    valid_indices = []
    for index, tri in enumerate(triangles):
        depths = [p[2] for p in tri]
        if any(d <= near_plane for d in depths):
            continue
        projected_tri = []
        for x, y, depth in tri:
            px = focal_length * x / depth + width / 2
            py = -focal_length * y / depth + height / 2
            projected_tri.append(np.array([px, py, 1.0 / depth]))
        projected.append(projected_tri)
        valid_indices.append(index)
    return projected, valid_indices

def norm2d(P1, P2):
    dx = P2[0] - P1[0]
    dy = P2[1] - P1[1]
    return np.array([-dy, dx])

def is_inner(N12, N23, N31, P1, P2, P3, A):
    d1 = np.dot(N12, A - P1)
    d2 = np.dot(N23, A - P2)
    d3 = np.dot(N31, A - P3)
    return (d1 >= 0 and d2 >= 0 and d3 >= 0) or (d1 <= 0 and d2 <= 0 and d3 <= 0)

def get_z(P1, P2, P3, x, y):
    n = np.cross(P2 - P1, P3 - P1)
    A, B, C = n
    D = -np.dot(n, P1)
    if abs(C) < 1e-12:
        return -np.inf
    return -(A * x + B * y + D) / C

def render_zbuffer(triangles, colors, width, height):
    z_buffer = np.full((height, width), -np.inf)
    image = np.zeros((height, width, 3), dtype=float)
    for tri, color in zip(triangles, colors):
        P1, P2, P3 = tri
        p1, p2, p3 = P1[:2], P2[:2], P3[:2]
        min_x = max(0, int(np.floor(min(p1[0], p2[0], p3[0]))))
        max_x = min(width - 1, int(np.ceil(max(p1[0], p2[0], p3[0]))))
        min_y = max(0, int(np.floor(min(p1[1], p2[1], p3[1]))))
        max_y = min(height - 1, int(np.ceil(max(p1[1], p2[1], p3[1]))))
        if min_x > max_x or min_y > max_y:
            continue
        N12 = norm2d(p1, p2)
        N23 = norm2d(p2, p3)
        N31 = norm2d(p3, p1)
        for y in range(min_y, max_y + 1):
            for x in range(min_x, max_x + 1):
                A = np.array([x + 0.5, y + 0.5])
                if is_inner(N12, N23, N31, p1, p2, p3, A):
                    inv_depth = get_z(P1, P2, P3, A[0], A[1])
                    if inv_depth > z_buffer[y, x]:
                        z_buffer[y, x] = inv_depth
                        image[y, x] = color
    return image

def triangle_normal(tri):
    p1, p2, p3 = tri
    normal = np.cross(p2 - p1, p3 - p1)
    return normalize(normal)

def lambert_color(base_color, normal, light_direction, ambient=0.25, diffuse=0.75):
    normal = normalize(normal)
    light_direction = normalize(light_direction)
    intensity = abs(np.dot(normal, light_direction))
    intensity = ambient + diffuse * intensity
    return np.clip(base_color * intensity, 0, 1)

def make_lit_colors(triangles, base_color, light_direction, ambient=0.25, diffuse=0.75):
    colors = []
    for tri in triangles:
        normal = triangle_normal(tri)
        color = lambert_color(base_color, normal, light_direction, ambient, diffuse)
        colors.append(color)
    return np.array(colors)

def smoothstep(t):
    return t * t * (3.0 - 2.0 * t)

if __name__ == "__main__":
    W, H = 400, 400
    FRAMES = 30
    DURATION = 40
    os.makedirs("frames", exist_ok=True)

    SEA_LEVEL = 120
    OCEAN_RADIUS = 300
    HOLE_RADIUS = 65

    ocean = create_ocean(outer_radius=OCEAN_RADIUS, inner_radius=HOLE_RADIUS, sea_level=SEA_LEVEL, rings=12, segments=180)
    logging.info("Океан создан: %d треугольников", len(ocean))

    vortex = load_obj("vortex_funnel_y.obj")
    logging.info("Воронка: %d треугольников", len(vortex))
    vortex = rotate_model(vortex, angle_x=90, angle_y=0, angle_z=180)
    vortex = fit_model(vortex, target_size=230)

    boat = load_obj("airboat.obj")
    logging.info("Лодка: %d треугольников", len(boat))
    boat = rotate_model(boat, angle_x=90, angle_y=0, angle_z=180)
    BOAT_SIZE = 85
    boat = fit_model(boat, target_size=BOAT_SIZE)
    START_HEIGHT = 190
    boat = translate_model(boat, dx=0, dy=0, dz=START_HEIGHT)

    boat_base_color = np.array([0.92, 0.94, 0.98])
    funnel_base_color = np.array([0.12, 0.40, 0.85])
    ocean_base_color = np.array([0.025, 0.22, 0.48])

    camera_position = np.array([380.0, -560.0, 330.0])
    camera_target = np.array([0.0, 0.0, 25.0])
    camera_position, right, up, forward = make_camera(camera_position, camera_target)
    focal_length = 420

    light_direction = normalize(np.array([-0.5, -0.7, 1.0]))

    funnel_colors = make_lit_colors(vortex, funnel_base_color, light_direction, ambient=0.30, diffuse=0.70)
    ocean_colors = make_lit_colors(ocean, ocean_base_color, light_direction, ambient=0.35, diffuse=0.65)

    gif_frames = []

    for i in range(FRAMES):
        t = i / (FRAMES - 1)
        sink = smoothstep(t)
        z_position = START_HEIGHT - sink * 200.0
        rotation_angle = 360.0 * t
        tilt = 8.0 * sink

        logging.info("Кадр %d/%d | sink=%.2f | z=%.1f", i + 1, FRAMES, sink, z_position)

        animated_boat = rotate_model(boat, angle_x=tilt, angle_y=0, angle_z=rotation_angle)
        animated_boat = translate_model(animated_boat, dz=z_position - START_HEIGHT)

        scene_triangles = animated_boat + vortex + ocean

        boat_colors = make_lit_colors(animated_boat, boat_base_color, light_direction, ambient=0.28, diffuse=0.72)
        scene_colors = np.vstack([boat_colors, funnel_colors, ocean_colors])

        camera_triangles = camera_transform(scene_triangles, camera_position, right, up, forward)
        projected, valid_indices = project_perspective(camera_triangles, W, H, focal_length=focal_length, near_plane=5.0)
        projected_colors = scene_colors[valid_indices]

        img = render_zbuffer(projected, projected_colors, W, H)
        pil_img = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8))
        pil_img.save(f"frames/frame_{i:03d}.png")
        gif_frames.append(pil_img)

    gif_frames[0].save("boat_sinking.gif", save_all=True, append_images=gif_frames[1:], duration=DURATION, loop=0, optimize=False)
    logging.info("GIF сохранён: boat_sinking.gif")