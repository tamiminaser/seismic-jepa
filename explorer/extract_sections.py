"""Export actual vertical displacement at y=1536 m. Uses raw, signed 3D FD arrays."""
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
ENGINE = ROOT / "engine" if (ROOT / "engine").is_dir() else ROOT
sys.path.insert(0, str(ENGINE / "multiscale"))
from cases_multi import TEST, shot
from paths_e import OUT, Forecaster, model, inputs, forecast
from prior import energy, load_fd


def main():
    net, operator = Forecaster(), model("jepa", 17)
    sections = []
    with np.load(OUT / "observations.npz", allow_pickle=False) as archive:
        for key in TEST:
            fd = load_fd(key, "vol")
            state = inputs(net, shot(key), operator.depth)
            u, gather = forecast(net, state, operator, n=100)
            assert fd.shape == u.shape == (100, 39, 48, 48, 3)
            # Verify the scored full three-component output before extracting a plane.
            stats = energy(fd, u)
            ref = archive[key + "_jepa_17_vol"]
            for row in (0, 1, 2):
                if np.linalg.norm(stats[row] - ref[row]) > 1e-4*np.linalg.norm(ref[row]):
                    raise ValueError(f"Archived norm mismatch {key} row {row}")
            block = np.stack((fd[:, :, 24, :, 2], u[:, :, 24, :, 2]))
            for a,b in [(gather, archive[key+"_jepa_17_gather"]),
                        (block[0,89], archive[key+"_section"]),
                        (block[1,89], archive[key+"_jepa_17_section"])]:
                if np.linalg.norm(a-b) > 1e-4*np.linalg.norm(b):
                    raise ValueError(f"Archived sample mismatch {key}")
            sections.append(block.astype(np.float32))
            print(key, "verified", block.shape, flush=True)
    np.savez_compressed(HERE / "sections.npz", uz=np.array(sections), shots=np.array(TEST),
                        paths=["FD", "JEPA"], y_m=1536, seed=17,
                        time_s=(np.arange(100)-19)*.04, x_m=64*np.arange(48),
                        z_m=64*np.arange(1, 40))


if __name__ == "__main__":
    main()
