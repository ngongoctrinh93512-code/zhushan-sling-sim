"""Restore the local, private simulator data while preserving the checked out source."""
from pathlib import Path
import hashlib
import tarfile
import shutil

ROOT = Path(__file__).resolve().parent
BUNDLES = {
    "pilot.tgz": "b626ccab78694e15bac772d47ed1e5922d72706c61d66150ba39d76c2fb512f7",
    "support.tgz": "b4a70bfef413aef7c3a04efe44bceebfe869d5afd5d57c5641807b293d48e118",
}
ASSET_DIRS = ("assets/uav/", "zhushan_env/assets/", "zhushan_env/scenes_20/",
              "outputs/universal_region_scenes/", "outputs/ai_pad_road_hist/")
ASSET_NAMES = {"zhushan_env/datasets/real_10hz_scenes20_index.parquet",
               "zhushan_env/deploy_real_flight/aerolift_v22_final_ensemble.npz",
               "zhushan_env/deploy_real_flight/neurobem_conformal_cvar_params.npz",
               "v5_irl/v5_results.json", "zhushan_env/manifest_20sites.json"}

def prepare():
    for file, expected in BUNDLES.items():
        path = ROOT / "local" / file
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"Unexpected archive digest for {file}")
        with tarfile.open(path, "r:gz") as bundle:
            for member in bundle:
                if not member.isfile() or not (member.name.startswith(ASSET_DIRS) or member.name in ASSET_NAMES):
                    continue
                target = (ROOT / member.name).resolve()
                if ROOT not in target.parents:
                    raise ValueError(member.name)
                target.parent.mkdir(parents=True, exist_ok=True)
                with bundle.extractfile(member) as source, target.open("wb") as dest:
                    shutil.copyfileobj(source, dest)
                if target.name == "texture.png":
                    shutil.copyfile(target, target.with_name("s2_texture.png"))
                if target.name == "scene_meta.json":
                    text = target.read_text(encoding="utf-8")
                    target.write_text(text.replace("/data/bamboo_mujoco_sim/", ROOT.as_posix()+"/"), encoding="utf-8")

if __name__ == "__main__":
    prepare()
