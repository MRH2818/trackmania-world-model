"""End-to-end synthetic verification of the Trackmania -> DIAMOND pipeline."""

from __future__ import annotations

from pathlib import Path
import struct
import tempfile

import h5py
import numpy as np
import torch

from src.actions import NUM_ACTIONS, TrackmaniaAction
from src.build_diamond_dataset import build_diamond_dataset, diamond_episode_path
from src.diamond_patch.trackmania_keymap import (
    PhysicsControlState,
    decode_trackmania_action,
    encode_trackmania_keys,
)
from src.policies import parse_tmi_input_script
from src.telemetry import (
    NUM_STATE_FEATURES,
    SIM_HAS_DYNA,
    SIM_HAS_SCENE_MOBIL,
    SIM_HAS_SIMULATION_WHEELS,
    STATE_NAMES,
    TelemetryState,
    parse_sim_state_bytes,
)
from src.tmi_collector import CollectorConfig, run_collection
from src.verify_dataset import verify_diamond_dataset


def test_end_to_end_mock_pipeline() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        raw_dir = root / "raw_hdf5"
        diamond_dir = root / "diamond_out"
        replays_dir = root / "replays_txt"
        replays_dir.mkdir()

        # Sample TMInterface input script
        sample_replay = replays_dir / "sample.txt"
        sample_replay.write_text(
            "0-2000 press up\n400-900 press left\n1000 press right\n1500 rel right\n",
            encoding="utf-8",
        )
        events = parse_tmi_input_script(sample_replay)
        assert len(events) == 3, f"Expected 3 parsed events, got {len(events)}"

        cfg = CollectorConfig(
            track_name="A01-Race",
            output_dir=raw_dir,
            frame_height=150,
            frame_width=280,
            step_period_ms=60,
            episode_length=40,
            num_episodes=5,
            tmi_backend="mock",
            replay_inputs_dir=replays_dir,
        )
        saved = run_collection(cfg, worker_id=0, start_episode=0, seed=123)
        assert len(saved) == 5

        # Verify ground-truth telemetry was logged into raw HDF5 alongside frames/actions
        with h5py.File(saved[0], "r") as f:
            assert f.attrs["state_names"] == ",".join(STATE_NAMES)
            st0 = f["frame_0_state"][:]
            assert st0.shape == (NUM_STATE_FEATURES,)
            assert st0.dtype == np.float32
            assert np.all(np.isfinite(st0))

        summary = build_diamond_dataset(
            input_dir=raw_dir,
            out_dir=diamond_dir,
            test_fraction=0.2,
            seed=123,
            link_mode="copy",
        )
        assert summary["total_episodes"] == 5
        assert summary["train_episodes"] == 4
        assert summary["test_episodes"] == 1
        assert summary["train_steps"] == 160
        assert summary["test_steps"] == 40

        # Check DIAMOND low_res episode path & tensor contract
        ep0_path = diamond_episode_path(diamond_dir / "low_res" / "train", 0)
        ep0 = torch.load(ep0_path, weights_only=False)
        assert ep0["obs"].shape == (40, 3, 30, 56)
        assert ep0["obs"].dtype == torch.uint8
        assert ep0["act"].shape == (40, NUM_ACTIONS)
        assert NUM_ACTIONS == 6
        assert "original_file_id" in ep0["info"]

        contact_sheet = root / "contact_sheet.png"
        report = verify_diamond_dataset(diamond_dir, contact_sheet_out=contact_sheet)
        assert report["full_res_episodes"] == 5
        assert report["total_frames"] == 200
        assert "physics_stats" in report
        assert report["telemetry_stats"] is not None
        assert report["telemetry_stats"]["episodes_with_telemetry"] == 5
        assert report["telemetry_stats"]["num_features"] == NUM_STATE_FEATURES
        assert contact_sheet.is_file()

        # Verify keymap helper + live physics controls
        phys = PhysicsControlState()
        phys.handle_key("[")  # gravity -> 0.9
        phys.handle_key("=")  # speed   -> 1.1
        vec = encode_trackmania_keys(
            ["w", "d"],
            torch.device("cpu"),
            gravity_scale=phys.gravity_scale,
            speed_scale=phys.speed_scale,
        )
        assert vec.shape == (6,)
        assert decode_trackmania_action(vec) == ["gas", "right", "g=0.90", "v=1.10"]
        act = TrackmaniaAction.from_vector(vec.numpy())
        assert act.gas and act.right and not act.left and not act.brake
        assert abs(act.gravity_scale - 0.9) < 1e-4 and abs(act.speed_scale - 1.1) < 1e-4

        print("ALL PIPELINE CHECKS PASSED!")


def test_parse_sim_state_bytes() -> None:
    """Verify binary SimStateData offset parsing matches TMInterface struct layout."""
    buf = bytearray(3816 + 4 * 764)
    flags = SIM_HAS_DYNA | SIM_HAS_SCENE_MOBIL | SIM_HAS_SIMULATION_WHEELS
    struct.pack_into("<I", buf, 8, flags)
    # Dyna current_state @ 672
    struct.pack_into("<4f", buf, 672, 0.0, 0.0, 0.0, 1.0)            # identity quat
    struct.pack_into("<3f", buf, 672 + 52, 100.0, 12.5, -45.0)       # position
    struct.pack_into("<3f", buf, 672 + 64, 3.0, 4.0, 0.0)            # linear velocity -> speed = 5.0
    struct.pack_into("<3f", buf, 672 + 88, 0.1, -0.2, 0.3)           # angular velocity
    # SceneVehicleCar @ 1648
    struct.pack_into("<f", buf, 1648 + 1436 + 28, 7250.0)            # actual_rpm
    struct.pack_into("<i", buf, 1648 + 1436 + 44, 3)                 # gear
    struct.pack_into("<I", buf, 1648 + 1500, 1)                      # has_any_lateral_contact
    struct.pack_into("<I", buf, 1648 + 1576, 1)                      # is_sliding
    # SimulationWheels @ 3816 (stride 764, ground contact @ +292): 2 wheels touching
    struct.pack_into("<I", buf, 3816 + 0 * 764 + 292, 1)
    struct.pack_into("<I", buf, 3816 + 2 * 764 + 292, 1)

    st = parse_sim_state_bytes(bytes(buf), race_time_ms=12340)
    assert abs(st.pos_x - 100.0) < 1e-4 and abs(st.pos_y - 12.5) < 1e-4 and abs(st.pos_z + 45.0) < 1e-4
    assert abs(st.speed - 5.0) < 1e-4
    assert abs(st.rpm - 7250.0) < 1e-3 and st.gear == 3.0
    assert st.has_lateral_contact == 1.0 and st.is_sliding == 1.0
    assert st.wheel_ground_contacts == 2.0 and st.airborne == 0.0
    assert abs(st.race_time_s - 12.34) < 1e-4

    # Round-trip vector conversion
    vec = st.to_vector()
    assert vec.shape == (NUM_STATE_FEATURES,) and vec.dtype == np.float32
    st2 = TelemetryState.from_vector(vec)
    assert abs(st2.speed - 5.0) < 1e-4 and st2.wheel_ground_contacts == 2.0


def test_modal_gpu_presets_and_non_destructive_build() -> None:
    """Verify Modal GPU presets are valid and build_diamond_dataset never modifies raw HDF5s."""
    import ast

    modal_src = Path(__file__).resolve().parents[1] / "modal_app" / "train_diamond.py"
    tree = ast.parse(modal_src.read_text(encoding="utf-8"))
    gpu_presets = None
    for node in tree.body:
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id == "GPU_PRESETS":
            gpu_presets = ast.literal_eval(node.value)
            break
    assert isinstance(gpu_presets, dict), "GPU_PRESETS dict not found in modal_app/train_diamond.py"
    assert "H100:2" in gpu_presets
    assert "L40S:4" in gpu_presets
    assert "L4" in gpu_presets
    for name, cfg in gpu_presets.items():
        assert cfg["gpu"] == name
        assert cfg["batch_size_denoiser"] > 0
        assert cfg["batch_size_upsampler"] > 0
        assert cfg["grad_acc_steps"] > 0

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        raw_dir = root / "raw_hdf5"
        diamond_dir = root / "diamond_out"
        cfg = CollectorConfig(
            track_name="A01-Race",
            output_dir=raw_dir,
            frame_height=150,
            frame_width=280,
            step_period_ms=60,
            episode_length=10,
            num_episodes=2,
            tmi_backend="mock",
        )
        saved = run_collection(cfg, worker_id=0, start_episode=0, seed=7)
        before_sizes = {p.name: p.stat().st_size for p in saved}

        try:
            summary = build_diamond_dataset(
                input_dir=raw_dir,
                out_dir=diamond_dir,
                test_fraction=0.5,
                seed=7,
                link_mode="symlink",
            )
        except OSError:
            # Windows without Developer Mode may disallow symlinks; hardlink still keeps raw untouched
            summary = build_diamond_dataset(
                input_dir=raw_dir,
                out_dir=diamond_dir,
                test_fraction=0.5,
                seed=7,
                link_mode="hardlink",
            )

        assert summary["total_episodes"] == 2
        after_sizes = {p.name: p.stat().st_size for p in saved}
        assert before_sizes == after_sizes


def test_local_metric_logger_jsonl_and_images() -> None:
    """Verify TensorBoard/JSONL logger writes scalars and sample PNGs cleanly without W&B."""
    import json
    from types import SimpleNamespace
    from src.diamond_patch.local_logger import LocalMetricLogger

    with tempfile.TemporaryDirectory() as tmp:
        log_dir = Path(tmp) / "run_0"
        logger = LocalMetricLogger(log_dir=log_dir, stdout_interval_sec=0.0)
        fake_img = SimpleNamespace(image=np.zeros((30, 56, 3), dtype=np.uint8))
        logger.log(
            {
                "denoiser/loss": torch.tensor(0.1234),
                "upsampler/loss": 0.0567,
                "samples/recon": fake_img,
            },
            step=42,
        )
        logger.close()

        jsonl = log_dir / "metrics.jsonl"
        assert jsonl.is_file()
        rec = json.loads(jsonl.read_text(encoding="utf-8").strip())
        assert rec["step"] == 42
        assert abs(rec["metrics"]["denoiser/loss"] - 0.1234) < 1e-4
        assert abs(rec["metrics"]["upsampler/loss"] - 0.0567) < 1e-4

        pngs = list((log_dir / "samples").glob("*.png"))
        assert len(pngs) == 1


if __name__ == "__main__":
    test_parse_sim_state_bytes()
    test_end_to_end_mock_pipeline()
    test_modal_gpu_presets_and_non_destructive_build()
    test_local_metric_logger_jsonl_and_images()
