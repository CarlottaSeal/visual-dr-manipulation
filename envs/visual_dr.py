"""Visual domain randomization: lighting, material, camera, postfx, scene.

The stock table and cube are instanceable USDs, so their materials can't be changed per env.
Instead, visual-only prims are layered on top (table cover, cube skin, backdrop, distractors,
a lamp per env) and those are what gets randomized. Everything is resampled on episode reset.
"""

from dataclasses import dataclass, replace

import torch

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg, VisualMaterialCfg
from isaaclab.managers import EventTermCfg, ManagerTermBase
from isaaclab.utils import configclass

from .franka_lift_vision import CAM_APERTURE, CAM_FOCAL, CAM_POS, CAM_TARGET, IMG_SIZE, FrankaLiftVisionEnvCfg

GROUPS = ("lighting", "material", "camera", "postfx", "scene")
CUBE_SKIN = 0.0615  # local size; the cube prim is scaled by 0.8 -> ~4.9 cm, just over the DexCube visual
LAMP_NOMINAL = 3e5
LAMP_POS = (0.8, 0.5, 1.2)
DOME_NOMINAL = 250.0
PARKED = (0.3, 0.0, -0.5)  # under the table
NOMINAL_MAT = {"cover": ((0.45, 0.42, 0.38), 0.7), "skin": ((0.8, 0.1, 0.1), 0.4), "backdrop": ((0.7, 0.7, 0.7), 0.9)}
POSTFX_NOMINAL = {"brightness": 1.0, "contrast": 1.0, "saturation": 1.0, "gamma": 1.0, "noise": 0.0, "blur": 0.0}


def _mat(color, roughness=0.5):
    return sim_utils.PreviewSurfaceCfg(diffuse_color=color, roughness=roughness)


# no cuboids, so the cube stays the only cube on the table. cone and capsule only appear at test time.
DISTRACTORS = (
    (sim_utils.SphereCfg(radius=0.022, visual_material=_mat((0.2, 0.5, 0.2))), 0.022),
    (sim_utils.CylinderCfg(radius=0.018, height=0.05, visual_material=_mat((0.2, 0.5, 0.2))), 0.025),
    (sim_utils.SphereCfg(radius=0.03, visual_material=_mat((0.2, 0.5, 0.2))), 0.03),
    (sim_utils.ConeCfg(radius=0.025, height=0.06, visual_material=_mat((0.2, 0.5, 0.2))), 0.03),
    (sim_utils.CapsuleCfg(radius=0.015, height=0.04, axis="X", visual_material=_mat((0.2, 0.5, 0.2))), 0.015),
)


def add_dr_assets(scene):
    """Visual-only prims and their runtime-writable materials. Nominal look = source domain."""
    ns = "{ENV_REGEX_NS}"
    scene.cover = AssetBaseCfg(
        prim_path=f"{ns}/Cover",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.35, 0.0, 0.0)),
        spawn=sim_utils.CuboidCfg(size=(1.4, 0.9, 0.002), visual_material=_mat(*NOMINAL_MAT["cover"])),
    )
    scene.skin = AssetBaseCfg(
        prim_path=f"{ns}/Object/Skin",
        spawn=sim_utils.CuboidCfg(size=(CUBE_SKIN,) * 3, visual_material=_mat(*NOMINAL_MAT["skin"])),
    )
    scene.backdrop = AssetBaseCfg(
        prim_path=f"{ns}/Backdrop",
        init_state=AssetBaseCfg.InitialStateCfg(pos=(-0.6, 0.0, 0.3)),
        spawn=sim_utils.CuboidCfg(size=(0.02, 3.0, 2.6), visual_material=_mat(*NOMINAL_MAT["backdrop"])),
    )
    for i, (shape, _) in enumerate(DISTRACTORS):
        setattr(scene, f"distractor{i}", AssetBaseCfg(
            prim_path=f"{ns}/Distractor{i}", init_state=AssetBaseCfg.InitialStateCfg(pos=PARKED), spawn=shape
        ))
    scene.lamp = AssetBaseCfg(
        prim_path=f"{ns}/Lamp",
        init_state=AssetBaseCfg.InitialStateCfg(pos=LAMP_POS),
        spawn=sim_utils.SphereLightCfg(radius=0.05, intensity=LAMP_NOMINAL, enable_color_temperature=True),
    )
    for name in ("cover", "skin", "backdrop", *[f"distractor{i}" for i in range(len(DISTRACTORS))]):
        setattr(scene, f"{name}_mat", VisualMaterialCfg(
            prim_path=f"{ns}/{getattr(scene, name).prim_path.split('/', 1)[1]}/geometry/material",
            spawn=None,
            channels=("color", "roughness"),
        ))


@dataclass
class Ranges:
    """Per-factor sampling ranges; None keeps the nominal value.

    A range is (lo, hi) or a list of (lo, hi) intervals, one picked at random per sample.
    Colors are (hue, sat, val) ranges. Camera offsets are magnitudes with a random sign per axis.
    """

    # lighting
    lamp_intensity: object = None  # multiplier on LAMP_NOMINAL
    lamp_temp: object = None  # K
    lamp_xy: object = None  # horizontal distance from above the table center (m)
    lamp_z: object = None
    dome: object = None  # multiplier on DOME_NOMINAL; one global value, the dome is shared by all envs
    # material
    cube_hsv: object = None
    cover_hsv: object = None
    roughness: object = None
    # camera
    cam_eye: object = None  # m
    cam_target: object = None
    cam_focal: object = None  # mm
    cam_shift: tuple = None  # fixed (x, y, z) m added to eye and target: the mount moved
    cam_aim: tuple = None  # fixed (x, y, z) m added to the target only: the mount rotated
    # postfx
    brightness: object = None
    contrast: object = None
    saturation: object = None
    gamma: object = None
    noise: object = None  # std on 0-1 scale
    blur: object = None  # gaussian sigma, px
    # scene
    backdrop_hsv: object = None
    distractor_hsv: object = None
    distractors: object = None  # (min, max) count
    distractor_ids: tuple = (0, 1, 2)


# training hues skip cyan-blue; that band is held out for testing
HUE_TRAIN = [(0.0, 0.45), (0.65, 1.0)]
HUE_TEST = (0.47, 0.63)

TRAIN = {
    "lighting": dict(lamp_intensity=(0.25, 1.75), lamp_temp=(3500.0, 8000.0), lamp_xy=(0.0, 0.6), lamp_z=(0.8, 1.6)),
    "material": dict(cube_hsv=(HUE_TRAIN, (0.3, 1.0), (0.2, 1.0)), cover_hsv=(HUE_TRAIN, (0.0, 0.7), (0.1, 0.9)),
                     roughness=(0.2, 0.9)),
    "camera": dict(cam_eye=(0.0, 0.08), cam_target=(0.0, 0.04), cam_focal=(25.0, 31.0)),
    "postfx": dict(brightness=(0.7, 1.3), contrast=(0.7, 1.3), saturation=(0.6, 1.4), gamma=(0.8, 1.25),
                   noise=(0.0, 0.03), blur=(0.0, 1.0)),
    "scene": dict(backdrop_hsv=(HUE_TRAIN, (0.0, 0.8), (0.05, 0.95)), distractor_hsv=(HUE_TRAIN, (0.3, 1.0), (0.2, 1.0)),
                  distractors=(0, 3), distractor_ids=(0, 1, 2)),
}
# after the evening diagnosis: warmer lamps and a dimmable room fill
TRAIN["lighting_v2"] = dict(TRAIN["lighting"], lamp_temp=(2000.0, 8000.0), dome=(0.1, 1.0))
# second pass: v2 covers the warm-and-dim corner but rarely samples it (<2%); half the draws now land there
TRAIN["lighting_v3"] = dict(TRAIN["lighting_v2"], lamp_temp=[(2000.0, 3000.0), (2000.0, 8000.0)],
                            dome=[(0.1, 0.3), (0.1, 1.0)])

# held out: every value lies outside the training range above
TEST = {
    "lighting": dict(lamp_intensity=[(0.1, 0.2), (1.9, 2.5)], lamp_temp=[(2200.0, 3200.0), (9000.0, 10000.0)],
                     lamp_xy=(0.65, 0.9), lamp_z=(0.6, 0.75)),
    "material": dict(cube_hsv=(HUE_TEST, (0.3, 1.0), (0.2, 1.0)), cover_hsv=(HUE_TEST, (0.0, 0.7), (0.1, 0.9)),
                     roughness=(0.0, 0.15)),
    "camera": dict(cam_eye=(0.09, 0.13), cam_target=(0.045, 0.07), cam_focal=[(22.0, 24.0), (32.0, 34.0)]),
    "postfx": dict(brightness=[(0.5, 0.65), (1.35, 1.5)], contrast=[(0.5, 0.65), (1.35, 1.5)],
                   saturation=[(0.3, 0.5), (1.5, 1.8)], gamma=[(0.65, 0.75), (1.3, 1.45)],
                   noise=(0.035, 0.05), blur=(1.1, 1.5)),
    "scene": dict(backdrop_hsv=(HUE_TEST, (0.0, 0.8), (0.05, 0.95)), distractor_hsv=(HUE_TEST, (0.3, 1.0), (0.2, 1.0)),
                  distractors=(3, 3), distractor_ids=(2, 3, 4)),
}


def ranges(groups, table=TRAIN):
    r = {}
    for g in groups:
        r.update(table[g])
    return Ranges(**r)


# eval domains: source, one held-out shift per group, and all groups together (in / out of training range)
DOMAINS = {
    "source": Ranges(),
    **{f"shift_{g}": ranges([g], TEST) for g in GROUPS},
    "target_a": ranges(GROUPS, TRAIN),
    "target_b": ranges(GROUPS, TEST),
}

# deployment scenarios, not part of any training table. Morning: daylight-white lamp high over the
# table. Evening: the room fill drops and the only key light is a dim warm lamp low off to the side.
DEPLOY = {
    "morning": Ranges(lamp_intensity=(1.0, 1.3), lamp_temp=(5500.0, 6500.0), lamp_xy=(0.1, 0.3), lamp_z=(1.2, 1.5)),
    "evening": Ranges(lamp_intensity=(0.3, 0.5), lamp_temp=(2200.0, 2600.0), lamp_xy=(0.8, 0.9), lamp_z=(0.45, 0.55),
                      dome=(0.15, 0.25)),
}
ALL_DOMAINS = {**DOMAINS, **DEPLOY}


def domain(spec):
    """'evening', 'evening:dome+lamp_temp' (only those factors of evening), 'evening-dome' (evening, dome nominal)."""
    if ":" in spec:
        name, keep = spec.split(":")
        return Ranges(**{k: getattr(ALL_DOMAINS[name], k) for k in keep.split("+")})
    if "-" in spec:
        name, drop = spec.split("-")
        return replace(ALL_DOMAINS[name], **{k: None for k in drop.split("+")})
    return ALL_DOMAINS[spec]


def hsv_to_rgb(h, s, v):
    k = (torch.tensor([5.0, 3.0, 1.0], device=h.device) + h[:, None] * 6) % 6
    return v[:, None] - v[:, None] * s[:, None] * (torch.minimum(k, 4 - k).clamp(0, 1))


class VisualDR(ManagerTermBase):
    """Reset event that resamples every enabled factor for the resetting envs.

    Image-space parameters are stored per env in ``env.postfx`` and applied with ``postfx_rgb``.
    ``self.r`` can be swapped at runtime to change domain.
    """

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        import carb
        from pxr import Sdf, UsdLux

        self.Sdf = Sdf
        self.r: Ranges = cfg.params["ranges"]
        self.n = n = env.num_envs
        dev = env.device
        stage = env.sim.stage
        prim = lambda i, name: stage.GetPrimAtPath(f"/World/envs/env_{i}/{name}")
        self.lamps = [UsdLux.SphereLight(prim(i, "Lamp")) for i in range(n)]
        self.lamp_xf = [prim(i, "Lamp").GetAttribute("xformOp:translate") for i in range(n)]
        self.dome = UsdLux.DomeLight(stage.GetPrimAtPath("/World/light"))
        self.dist_xf = [[prim(i, f"Distractor{k}").GetAttribute("xformOp:translate") for k in range(len(DISTRACTORS))]
                        for i in range(n)]
        # RTX adds a uniform ambient term by default, which flattens the lamp randomization
        carb.settings.get_settings().set("/rtx/sceneDb/ambientLightIntensity", 0.0)
        sc = env.scene
        self.origins = sc.env_origins.to(dev)
        self.mats = {k: sc[f"{k}_mat"] for k in ("cover", "skin", "backdrop")}
        self.dmats = [sc[f"distractor{k}_mat"] for k in range(len(DISTRACTORS))]
        self.cam = sc["camera"]
        env.postfx = {k: torch.full((n,), v, device=dev) for k, v in POSTFX_NOMINAL.items()}

    def _u(self, rng, n, dim=None):
        if isinstance(rng, list):
            pick = torch.randint(len(rng), (n,), device=self.device)
            out = torch.stack([self._u(iv, n, dim) for iv in rng])
            return out[pick, torch.arange(n, device=self.device)]
        lo, hi = (torch.as_tensor(v, dtype=torch.float32, device=self.device) for v in rng)
        return lo + (hi - lo) * torch.rand((n,) if dim is None else (n, dim), device=self.device)

    def _rgb(self, hsv, n):
        return hsv_to_rgb(*(self._u(c, n) for c in hsv))

    def _signed(self, rng, n):
        return self._u(rng, n, 3) * (torch.randint(0, 2, (n, 3), device=self.device) * 2 - 1)

    def __call__(self, env, env_ids, ranges):
        r = self.r
        if env_ids is None or isinstance(env_ids, slice):
            env_ids = torch.arange(self.n, device=self.device)
        n = len(env_ids)
        ids = env_ids.tolist()

        # every factor is written on every reset, nominal when not randomized, so switching
        # self.r between domains never leaves values from the previous one behind
        dev = self.device
        nom = lambda v: torch.tensor(v, device=dev).expand(n, -1)
        for key, hsv in (("cover", r.cover_hsv), ("skin", r.cube_hsv), ("backdrop", r.backdrop_hsv)):
            color, rough = NOMINAL_MAT[key]
            ch = {"color": (self._rgb(hsv, n) if hsv is not None else nom(color))[None]}
            if key != "backdrop":
                ch["roughness"] = (self._u(r.roughness, n) if r.roughness is not None
                                   else torch.full((n,), rough, device=dev))[None]
            self.mats[key].write_channels([self.mats[key]], ch, env_ids)

        self._place_distractors(env, env_ids, ids, n)

        inten = (self._u(r.lamp_intensity, n) * LAMP_NOMINAL).tolist() if r.lamp_intensity else [LAMP_NOMINAL] * n
        temp = self._u(r.lamp_temp, n).tolist() if r.lamp_temp else [6500.0] * n
        if r.lamp_xy is not None or r.lamp_z is not None:
            rad = self._u(r.lamp_xy or (0.0, 0.0), n)
            ang = torch.rand(n, device=dev) * 2 * torch.pi
            pos = torch.stack([0.5 + rad * ang.cos(), rad * ang.sin(), self._u(r.lamp_z or (1.2, 1.2), n)], 1).tolist()
        else:
            pos = [LAMP_POS] * n
        dome = DOME_NOMINAL * (self._u(r.dome, 1).item() if r.dome is not None else 1.0)
        with self.Sdf.ChangeBlock():
            self.dome.GetIntensityAttr().Set(dome)
            for j, i in enumerate(ids):
                self.lamps[i].GetIntensityAttr().Set(inten[j])
                self.lamps[i].GetColorTemperatureAttr().Set(temp[j])
                self.lamp_xf[i].Set(tuple(pos[j]))

        o = self.origins[env_ids]
        eye = torch.tensor(CAM_POS, device=dev) + (self._signed(r.cam_eye, n) if r.cam_eye is not None else 0)
        tgt = torch.tensor(CAM_TARGET, device=dev) + (self._signed(r.cam_target, n) if r.cam_target is not None else 0)
        if r.cam_shift is not None:
            eye = eye + torch.tensor(r.cam_shift, device=dev)
            tgt = tgt + torch.tensor(r.cam_shift, device=dev)
        if r.cam_aim is not None:
            tgt = tgt + torch.tensor(r.cam_aim, device=dev)
        self.cam.set_world_poses_from_view(eye + o, tgt + o, env_ids=env_ids)
        K = self.cam.data.intrinsic_matrices.torch[env_ids].clone()
        f = self._u(r.cam_focal, n) if r.cam_focal is not None else CAM_FOCAL
        K[:, 0, 0] = K[:, 1, 1] = f * IMG_SIZE / CAM_APERTURE
        self.cam.set_intrinsic_matrices(K, env_ids=env_ids)

        for k, v in env.postfx.items():
            v[env_ids] = self._u(getattr(r, k), n) if getattr(r, k) is not None else POSTFX_NOMINAL[k]

    def _place_distractors(self, env, env_ids, ids, n):
        r = self.r
        cube = (env.scene["object"].data.root_pos_w.torch[env_ids] - self.origins[env_ids])[:, :2]
        lo, hi = r.distractors or (0, 0)
        count = torch.randint(lo, hi + 1, (n,)).tolist()
        # 12 candidate spots per env, keep the ones clear of the cube and of each other
        xy = torch.stack([self._u((0.3, 0.75), n * 12), self._u((-0.35, 0.35), n * 12)], 1).view(n, 12, 2)
        clear = ((xy - cube[:, None]).norm(dim=2) > 0.09).tolist()
        xy = xy.tolist()
        allowed = list(r.distractor_ids)
        with self.Sdf.ChangeBlock():
            for j, i in enumerate(ids):
                chosen = [allowed[k] for k in torch.randperm(len(allowed))[: count[j]].tolist()]
                spots = []
                for c, p in zip(clear[j], xy[j]):
                    if c and all((p[0] - q[0]) ** 2 + (p[1] - q[1]) ** 2 > 0.06**2 for q in spots):
                        spots.append(p)
                for k in range(len(DISTRACTORS)):
                    if k in chosen and chosen.index(k) < len(spots):
                        p = spots[chosen.index(k)]
                        self.dist_xf[i][k].Set((p[0], p[1], DISTRACTORS[k][1]))
                    else:
                        self.dist_xf[i][k].Set(PARKED)
        if r.distractor_hsv is not None:
            for m in self.dmats:
                m.write_channels([m], {"color": self._rgb(r.distractor_hsv, n)[None]}, env_ids)


def postfx_rgb(img, p, env_ids=slice(None)):
    """img: (N,H,W,3) uint8 -> uint8 with per-env brightness/contrast/saturation/gamma/blur/noise."""
    x = img.float() / 255.0
    b = lambda v: v[env_ids].view(-1, 1, 1, 1)
    x = x.permute(0, 3, 1, 2)
    sig = p["blur"][env_ids]
    if bool((sig > 0.05).any()):
        k = torch.arange(-2, 3, device=x.device, dtype=torch.float32)
        w = torch.exp(-k[None] ** 2 / (2 * sig.clamp(min=1e-3)[:, None] ** 2))
        w = w / w.sum(1, keepdim=True)
        n = x.shape[0]
        xp = torch.nn.functional.pad(x.reshape(1, n * 3, *x.shape[2:]), (2, 2, 2, 2), mode="replicate")
        wk = w.repeat_interleave(3, 0)
        xp = torch.nn.functional.conv2d(xp, wk[:, None, None, :], groups=n * 3)
        x = torch.nn.functional.conv2d(xp, wk[:, None, :, None], groups=n * 3).view_as(x)
    x = x * b(p["brightness"])
    mean = x.mean(dim=(1, 2, 3), keepdim=True)
    x = (x - mean) * b(p["contrast"]) + mean
    gray = (0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3])
    x = (x - gray) * b(p["saturation"]) + gray
    x = x.clamp(0, 1) ** b(p["gamma"])
    x = x + torch.randn_like(x) * b(p["noise"])
    return (x.clamp(0, 1) * 255).round().to(torch.uint8).permute(0, 2, 3, 1)


@configclass
class FrankaLiftDREnvCfg(FrankaLiftVisionEnvCfg):
    """Vision env with the DR prims. ``dr_ranges`` = Ranges() renders the nominal source domain."""

    dr_ranges: Ranges = Ranges()

    def __post_init__(self):
        super().__post_init__()
        add_dr_assets(self.scene)
        # the shared dome now only fills in; the per-env lamp does the key lighting
        self.scene.light.spawn.intensity = DOME_NOMINAL
        self.events.visual_dr = EventTermCfg(func=VisualDR, mode="reset", params={"ranges": self.dr_ranges})
