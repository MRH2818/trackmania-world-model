"""End-to-end synthetic verification of the Trackmania -> DIAMOND pipeline."""

from __future__ import annotations

from pathlib import Path
import tempfile

import torch

from src.actions import TrackmaniaAction
from src.build_diamond_dataset import build_diamond_dataset, diamond_episode_path
from src.diamond_patch.trackmania_keymap import decode_trackmania_action, encode_trackmania_keys
from src.policies import parse_tmi_input_script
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
        assert ep0["act"].shape == (40, 4)
        assert "original_file_id" in ep0["info"]

        contact_sheet = root / "contact_sheet.png"
        report = verify_diamond_dataset(diamond_dir, contact_sheet_out=contact_sheet)
        assert report["full_res_episodes"] == 5
        assert report["total_frames"] == 200
        assert contact_sheet.is_file()

        # Verify keymap helper
        vec = encode_trackmania_keys(["w", "d"], torch.device("cpu"))
        assert decode_trackmania_action(vec) == ["gas", "right"]
        act = TrackmaniaAction.from_vector(vec.numpy())
        assert act.gas and act.right and not act.left and not act.brake

        print("ALL PIPELINE CHECKS PASSED!")


if __name__ == "__main__":
    test_end_to_end_mock_pipeline()
