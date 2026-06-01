"""Dual-view (front + side) hologram mesh video — standalone (no overlay).

Two free cameras (front az=0, side az=90) render the SMPL-X gaussians as a cyan
hologram with Fresnel rim glow, per-view camera-space shading, tight follow
framing. Panels are placed side by side. For referee/analysis clarity.

  --frame N : single frame -> PNG (quick check)
"""
import os, argparse, subprocess, time, json
import numpy as np
import cv2
import torch
from gsplat import rasterization


def normalize(v):
    return v / (np.linalg.norm(v) + 1e-9)


def look_at(eye, target, up):
    z = normalize(target - eye)                 # forward (+z toward target)
    x = normalize(np.cross(up, z))              # right
    y = np.cross(z, x)                          # down
    R = np.stack([x, y, z], 0); t = -R @ eye
    M = np.eye(4, dtype=np.float32); M[:3, :3] = R; M[:3, 3] = t
    return M


def orbit_eye(az_deg, el_deg, dist):
    az, el = np.radians(az_deg), np.radians(el_deg)
    return dist * np.array([np.sin(az) * np.cos(el), -np.sin(el), -np.cos(az) * np.cos(el)], np.float32)


def face_vertex_normals(v, f):
    v0, v1, v2 = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    fn = torch.cross(v1 - v0, v2 - v0, dim=1)
    vn = torch.zeros_like(v)
    vn.index_add_(0, f[:, 0], fn); vn.index_add_(0, f[:, 1], fn); vn.index_add_(0, f[:, 2], fn)
    return torch.nn.functional.normalize(vn, dim=1)


def build_subdivision(faces, V, levels):
    """Precompute midpoint-subdivision: per level the unique edge list (new verts
    = edge midpoints) and the final face array. Topology is fixed, so per frame we
    only recompute midpoints. Returns (edge_levels [np (E,2)], final_faces np)."""
    edge_levels = []
    cur = faces.astype(np.int64); n = V
    for _ in range(levels):
        e = cur[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
        e = np.sort(e, axis=1)
        uniq, inv = np.unique(e, axis=0, return_inverse=True)
        edge_levels.append(uniq)
        mid = n + inv.reshape(-1, 3)                  # (F,3) midpoint idx: e(v0v1), e(v1v2), e(v2v0)
        a, b, c = mid[:, 0], mid[:, 1], mid[:, 2]
        v0, v1, v2 = cur[:, 0], cur[:, 1], cur[:, 2]
        cur = np.concatenate([np.stack([v0, a, c], 1), np.stack([a, v1, b], 1),
                              np.stack([c, b, v2], 1), np.stack([a, b, c], 1)], 0)
        n += len(uniq)
    return edge_levels, cur


def normals_to_quats(n):
    nx, ny, nz = n[:, 0], n[:, 1], n[:, 2]
    q = torch.stack([1 + nz, -ny, nx, torch.zeros_like(nz)], dim=1)
    q[nz < -0.9999] = torch.tensor([0.0, 1.0, 0.0, 0.0], device=n.device)
    return torch.nn.functional.normalize(q, dim=1)


def transcode_h264(path):
    tmp = path.replace(".mp4", ".h264.mp4")
    cmd = ["ffmpeg", "-y", "-i", path, "-c:v", "libx264", "-preset", "ultrafast",
           "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-an", tmp]
    try:
        subprocess.run(cmd, capture_output=True, check=True); os.replace(tmp, path)
    except (subprocess.CalledProcessError, FileNotFoundError) as e:
        print(f"[warn] ffmpeg skipped ({e!r})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_dir", default="outputs", help="dir containing verts_mm.npy")
    ap.add_argument("--faces", default=os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "smplx_faces.npy"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--frame", type=int, default=-1)
    ap.add_argument("--pw", type=int, default=512); ap.add_argument("--ph", type=int, default=1024)
    ap.add_argument("--fov", type=float, default=45.0)
    ap.add_argument("--front_az", type=float, default=0.0)
    ap.add_argument("--side_az", type=float, default=90.0)
    ap.add_argument("--elev", type=float, default=10.0)
    ap.add_argument("--margin", type=float, default=1.2)
    ap.add_argument("--subdiv", type=int, default=1, help="mesh subdivision levels (densify surface)")
    ap.add_argument("--tan_scale", type=float, default=0.9); ap.add_argument("--thin", type=float, default=0.2)
    ap.add_argument("--opacity", type=float, default=0.6)
    ap.add_argument("--color", type=float, nargs=3, default=[0.35, 0.75, 0.95])
    ap.add_argument("--rim_color", type=float, nargs=3, default=[0.7, 1.0, 1.0])
    ap.add_argument("--rim_power", type=float, default=2.2); ap.add_argument("--rim_strength", type=float, default=1.0)
    ap.add_argument("--rim_opac", type=float, default=0.45)
    ap.add_argument("--ambient", type=float, default=0.4); ap.add_argument("--diffuse", type=float, default=0.65)
    args = ap.parse_args()

    dev = "cuda"
    verts_mm = np.load(os.path.join(args.in_dir, "verts_mm.npy"))
    faces_np = np.load(args.faces).astype(np.int64)
    with open(os.path.join(args.in_dir, "meta.json"), encoding="utf-8") as f:
        fps = float(json.load(f).get("fps", 60.0))
    T, V, _ = verts_mm.shape

    verts = torch.from_numpy(verts_mm.astype(np.float32) / 1000.0).to(dev)   # m
    verts[:, :, 1] *= -1.0                                                   # y-down -> y-up
    # anchor x,z PER FRAME (NLF monocular depth jitters -> would shake the side
    # view). keep vertical (y) so the real lift motion shows.
    verts[:, :, [0, 2]] -= verts[:, :, [0, 2]].mean(dim=1, keepdim=True)

    # densify surface via midpoint subdivision (smooths surfel texture)
    edge_levels_np, final_faces_np = build_subdivision(faces_np, V, args.subdiv)
    faces = torch.from_numpy(final_faces_np).to(dev)
    edge_levels = [torch.from_numpy(e).to(dev) for e in edge_levels_np]

    def densify(v):
        for e in edge_levels:
            v = torch.cat([v, 0.5 * (v[e[:, 0]] + v[e[:, 1]])], 0)
        return v

    dense0 = densify(verts[0]); Vd = dense0.shape[0]

    # surfel scale from dense incident-edge length (per vertex), avoid huge cdist
    de = faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    elen = (dense0[de[:, 0]] - dense0[de[:, 1]]).norm(dim=1)
    char = torch.zeros(Vd, device=dev); cnt = torch.zeros(Vd, device=dev)
    char.index_add_(0, de[:, 0], elen); char.index_add_(0, de[:, 1], elen)
    cnt.index_add_(0, de[:, 0], torch.ones_like(elen)); cnt.index_add_(0, de[:, 1], torch.ones_like(elen))
    s_tan = ((char / cnt.clamp(min=1)) * args.tan_scale).clamp(min=1e-3)
    scales = torch.stack([s_tan, s_tan, s_tan * args.thin], dim=1)
    base = torch.tensor(args.color, device=dev); rimcol = torch.tensor(args.rim_color, device=dev)
    L = torch.tensor([-0.3, -0.5, -1.0], device=dev); L = L / L.norm()       # camera-space key light
    up = np.array([0.0, -1.0, 0.0], np.float32)        # with this orbit_eye sign -> upright

    n0 = face_vertex_normals(dense0, faces)
    gsign = 1.0 if float((n0 * torch.nn.functional.normalize(dense0 - dense0.mean(0), dim=1)).sum()) >= 0 else -1.0

    # FIXED camera: target at clip-wide vertical center, framing covers full motion
    allv = verts.reshape(-1, 3)
    gxr = float(allv[:, 0].max() - allv[:, 0].min())
    gyr = float(allv[:, 1].max() - allv[:, 1].min())
    target = np.array([0.0, 0.5 * float(allv[:, 1].max() + allv[:, 1].min()), 0.0], np.float32)
    size = max(gxr, gyr)
    print(f"[densify] subdiv={args.subdiv} {V}->{Vd} | FIXED cam, motion bbox {gxr:.2f}x{gyr:.2f}m")
    dist = (0.5 * size) / np.tan(np.radians(args.fov) * 0.5) * args.margin
    f = 0.5 * args.ph / np.tan(np.radians(args.fov) * 0.5)
    K = torch.tensor([[f, 0, args.pw / 2], [0, f, args.ph / 2], [0, 0, 1]], dtype=torch.float32, device=dev)[None]
    views = [("FRONT", args.front_az), ("SIDE", args.side_az)]
    print(f"[dual] size~{size:.2f} dist={dist:.2f} panels {args.pw}x{args.ph} views={[v[0] for v in views]}")

    def render_panel(vt, n_world, quats, az):
        eye = orbit_eye(az, args.elev, dist)
        vm = torch.from_numpy(look_at(eye + target, target, up)).to(dev)   # fixed target
        R = vm[:3, :3]
        n_cam = n_world @ R.T
        lit = (args.ambient + args.diffuse * (n_cam @ L).clamp(0, 1)).clamp(0, 1)
        fres = (1 - n_cam[:, 2].abs()).clamp(0, 1).pow(args.rim_power)
        colors = (base[None] * lit[:, None] + rimcol[None] * (fres * args.rim_strength)[:, None]).clamp(0, 1)
        opac = (args.opacity + fres * args.rim_opac).clamp(0, 1)
        with torch.no_grad():
            C, _, _ = rasterization(vt, quats, scales, opac, colors, vm[None], K, args.pw, args.ph,
                                    near_plane=0.01, far_plane=1e7, render_mode="RGB")
        img = (C[0].clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
        return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

    def render_frame(t):
        vt = densify(verts[t])
        n_world = face_vertex_normals(vt, faces) * gsign
        quats = normals_to_quats(n_world)
        panels = []
        for label, az in views:
            p = render_panel(vt, n_world, quats, az)
            cv2.putText(p, label, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (180, 220, 235), 1, cv2.LINE_AA)
            panels.append(p)
        div = np.full((args.ph, 2, 3), 40, np.uint8)
        return np.hstack([panels[0], div, panels[1]])

    if args.frame >= 0:
        out = args.out or os.path.join(args.in_dir, f"_dual_{args.frame}.png")
        cv2.imwrite(out, render_frame(args.frame)); print("wrote", out); print("DUAL_OK")
        return

    ow = args.pw * 2 + 2
    out_path = args.out or os.path.join(args.in_dir, "dual_view.mp4")
    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (ow, args.ph))
    t0 = time.time()
    for t in range(T):
        writer.write(render_frame(t))
        if t == 0 or (t + 1) % 100 == 0 or t == T - 1:
            print(f"  [{t+1}/{T}]", flush=True)
    writer.release()
    print(f"[render] {time.time()-t0:.1f}s -> {out_path}")
    transcode_h264(out_path)
    print("DUAL_VIDEO_OK")


if __name__ == "__main__":
    main()
