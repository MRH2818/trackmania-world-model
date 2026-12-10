"""Standard-library HTTPS client for the Modal `control_api` FastAPI endpoint."""

from __future__ import annotations

import argparse
import base64
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Tuple
import urllib.error
import urllib.request

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_dotenv(dotenv_path: Path) -> None:
    """Load KEY=VALUE pairs from `.env` without overwriting existing environment variables."""
    if not dotenv_path.is_file():
        return
    for raw_line in dotenv_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if len(val) >= 2 and ((val[0] == val[-1] == '"') or (val[0] == val[-1] == "'")):
            val = val[1:-1]
        if key and key not in os.environ:
            os.environ[key] = val


def _resolve_auth(args: argparse.Namespace) -> Tuple[str, str]:
    _load_dotenv(REPO_ROOT / ".env")
    url = (getattr(args, "url", None) or os.environ.get("MODAL_CONTROL_URL", "")).strip()
    token = (getattr(args, "token", None) or os.environ.get("MODAL_CONTROL_TOKEN", "")).strip()
    missing: List[str] = []
    if not url:
        missing.append("MODAL_CONTROL_URL (or --url)")
    if not token:
        missing.append("MODAL_CONTROL_TOKEN (or --token)")
    if missing:
        raise SystemExit(
            f"Missing required Modal control endpoint config: {', '.join(missing)}.\n"
            f"Set them in {REPO_ROOT / '.env'} or environment variables."
        )
    return url, token


def _post_json(
    url: str,
    token: str,
    payload: Dict[str, Any],
    timeout: float = 120.0,
) -> Tuple[int, Dict[str, Any]]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        method="POST",
        headers={
            "Content-Type": "application/json",
            "Accept": "application/json",
            "Authorization": f"Bearer {token}",
            "User-Agent": "tm-modal-control-cli/1.0",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            try:
                body = json.loads(raw)
            except json.JSONDecodeError:
                body = {"ok": False, "error": "Non-JSON response", "raw": raw}
            return resp.status, body
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", errors="replace")
        try:
            body = json.loads(raw)
        except json.JSONDecodeError:
            body = {"ok": False, "error": f"HTTP {exc.code}: {exc.reason}", "raw": raw}
        return exc.code, body
    except urllib.error.URLError as exc:
        raise SystemExit(f"HTTPS request failed for {url}: {exc.reason}") from exc


def _print_remote_error(status_code: int, body: Dict[str, Any]) -> None:
    print(f"Remote call failed (HTTP {status_code}): {body.get('error', 'unknown error')}", file=sys.stderr)
    tb = body.get("traceback")
    if tb:
        print("\n--- Remote Traceback ---\n" + str(tb), file=sys.stderr)
    elif "raw" in body:
        print("\n--- Raw Response ---\n" + str(body["raw"]), file=sys.stderr)


def _save_eval_artifacts(res: Dict[str, Any], run_name: str, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    records = res.get("records") or []
    out_jsonl = out_dir / f"eval_curve_{run_name}.jsonl"
    if records:
        out_jsonl.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
        print(f"\nSaved evaluation curve data to {out_jsonl}:")
        for r in records:
            m = r.get("metrics", {})
            print(
                f"  Epoch {int(r.get('step', 0)):3d}: "
                f"denoiser/val_loss={m.get('denoiser/val_loss', float('nan')):.5f}, "
                f"upsampler/val_loss={m.get('upsampler/val_loss', float('nan')):.5f}"
            )

    if res.get("rollout_psnr") is not None:
        ckpt_info = f" ({res['latest_ckpt']})" if res.get("latest_ckpt") else ""
        print(f"24-step autoregressive rollout mean PSNR{ckpt_info}: {float(res['rollout_psnr']):.2f} dB")

    demo_png_b64 = res.get("demo_png_b64") or ""
    if demo_png_b64:
        out_demo_png = out_dir / f"demo_rollout_{run_name}.png"
        out_demo_png.write_bytes(base64.b64decode(demo_png_b64))
        print(f"Saved rollout contact sheet: {out_demo_png}")

    demo_mp4_b64 = res.get("demo_mp4_b64") or ""
    if demo_mp4_b64:
        out_demo_mp4 = out_dir / f"demo_rollout_{run_name}.mp4"
        out_demo_mp4.write_bytes(base64.b64decode(demo_mp4_b64))
        print(f"Saved rollout video:         {out_demo_mp4}")

    if records:
        out_png = out_dir / f"loss_curve_{run_name}.png"
        plot_script = REPO_ROOT / "scripts" / "plot_loss.py"
        try:
            subprocess.run(
                [
                    sys.executable,
                    str(plot_script),
                    "--input",
                    str(out_jsonl),
                    "--out",
                    str(out_png),
                    "--run-name",
                    run_name,
                    "--smooth",
                    "1",
                ],
                check=True,
            )
        except Exception as exc:
            print(
                f"Run locally to render PNG: {sys.executable} {plot_script} "
                f"--input {out_jsonl} --out {out_png} --run-name {run_name} --smooth 1 ({exc})"
            )


def _poll_until_done(
    url: str,
    token: str,
    call_id: str,
    poll_interval: float,
    max_wait: float,
) -> Dict[str, Any]:
    deadline = time.monotonic() + max_wait
    attempt = 0
    while True:
        attempt += 1
        code, body = _post_json(url, token, {"action": "poll", "call_id": call_id}, timeout=60.0)
        if code >= 400 or not body.get("ok"):
            _print_remote_error(code, body)
            raise SystemExit(1)

        status = body.get("status")
        if status == "completed":
            return body
        if time.monotonic() >= deadline:
            raise SystemExit(f"Timed out after {max_wait:.0f}s waiting for call_id={call_id}")
        print(f"[poll #{attempt}] call_id={call_id} still running; sleeping {poll_interval:.0f}s...", flush=True)
        time.sleep(poll_interval)


def _cmd_status(args: argparse.Namespace, url: str, token: str) -> int:
    code, body = _post_json(
        url,
        token,
        {
            "action": "status",
            "run_name": args.run_name,
            "dataset_name": args.dataset_name,
            "raw_dir": args.raw_dir,
        },
        timeout=60.0,
    )
    if code >= 400 or not body.get("ok"):
        _print_remote_error(code, body)
        return 1
    print(json.dumps(body, indent=2))
    return 0


def _cmd_eval_curve(args: argparse.Namespace, url: str, token: str) -> int:
    payload: Dict[str, Any] = {
        "action": "eval-curve",
        "run_name": args.run_name,
        "dataset_name": args.dataset_name,
        "preset": args.preset,
        "num_batches": args.num_batches,
        "async": not args.sync,
    }
    if args.script is not None:
        payload["script_override"] = Path(args.script).read_text(encoding="utf-8")

    req_timeout = float(args.max_wait) if args.sync else 60.0
    code, body = _post_json(url, token, payload, timeout=req_timeout)
    if code >= 400 or not body.get("ok"):
        _print_remote_error(code, body)
        return 1

    if body.get("status") == "running":
        call_id = str(body["call_id"])
        print(f"Spawned remote eval-curve job: call_id={call_id}", flush=True)
        poll_body = _poll_until_done(
            url=url,
            token=token,
            call_id=call_id,
            poll_interval=float(args.poll_interval),
            max_wait=float(args.max_wait),
        )
        res = poll_body.get("result") or {}
    else:
        res = body

    _save_eval_artifacts(res, run_name=args.run_name, out_dir=Path(args.out_dir))
    return 0


def _cmd_poll(args: argparse.Namespace, url: str, token: str) -> int:
    if args.wait:
        body = _poll_until_done(
            url=url,
            token=token,
            call_id=args.call_id,
            poll_interval=float(args.poll_interval),
            max_wait=float(args.max_wait),
        )
    else:
        code, body = _post_json(url, token, {"action": "poll", "call_id": args.call_id}, timeout=60.0)
        if code >= 400 or not body.get("ok"):
            _print_remote_error(code, body)
            return 1

    if body.get("status") != "completed":
        print(json.dumps(body, indent=2))
        return 0

    res = body.get("result")
    if isinstance(res, dict) and any(k in res for k in ("records", "demo_png_b64", "demo_mp4_b64")):
        _save_eval_artifacts(res, run_name=args.run_name, out_dir=Path(args.out_dir))
    else:
        print(json.dumps(body, indent=2))
    return 0


def _cmd_fetch_artifacts(args: argparse.Namespace, url: str, token: str) -> int:
    code, body = _post_json(
        url,
        token,
        {"action": "fetch-artifacts", "run_name": args.run_name},
        timeout=120.0,
    )
    if code >= 400 or not body.get("ok"):
        _print_remote_error(code, body)
        return 1
    if body.get("missing"):
        print(f"Warning: missing remote artifacts on volume: {body['missing']}", file=sys.stderr)
    _save_eval_artifacts(body, run_name=args.run_name, out_dir=Path(args.out_dir))
    return 0


def _cmd_train(args: argparse.Namespace, url: str, token: str) -> int:
    payload: Dict[str, Any] = {
        "action": "train",
        "gpu": args.gpu,
        "run_name": args.run_name,
        "dataset_name": args.dataset_name,
        "preset": args.preset,
        "epochs": args.epochs,
        "batch_size_denoiser": args.batch_size_denoiser,
        "batch_size_upsampler": args.batch_size_upsampler,
        "grad_acc_steps": args.grad_acc_steps,
        "num_workers": args.num_workers,
        "compile_wm": args.compile_wm,
        "resume": not args.no_resume,
        "extra_args": args.extra_args,
    }
    code, body = _post_json(url, token, payload, timeout=60.0)
    if code >= 400 or not body.get("ok"):
        _print_remote_error(code, body)
        return 1
    print(json.dumps(body, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    auth_sub = argparse.ArgumentParser(add_help=False)
    auth_sub.add_argument("--url", default=argparse.SUPPRESS, help="Deployed Modal control_api URL (or MODAL_CONTROL_URL)")
    auth_sub.add_argument("--token", default=argparse.SUPPRESS, help="Bearer token (or MODAL_CONTROL_TOKEN)")

    parser = argparse.ArgumentParser(description="Call Modal DIAMOND control_api over standard HTTPS.")
    parser.add_argument("--url", default=None, help="Deployed Modal control_api URL (or MODAL_CONTROL_URL)")
    parser.add_argument("--token", default=None, help="Bearer token (or MODAL_CONTROL_TOKEN)")
    sub = parser.add_subparsers(dest="command", required=True)

    p_status = sub.add_parser("status", parents=[auth_sub], help="Inspect Modal volume counts, checkpoints, and metrics.")
    p_status.add_argument("--run-name", default="a01_proto")
    p_status.add_argument("--dataset-name", default="diamond_trackmania")
    p_status.add_argument("--raw-dir", default="raw_hdf5")

    p_eval = sub.add_parser("eval-curve", parents=[auth_sub], help="Run remote eval-curve and download artifacts.")
    p_eval.add_argument("--run-name", default="a01_proto")
    p_eval.add_argument("--dataset-name", default="diamond_trackmania")
    p_eval.add_argument("--preset", default="proto")
    p_eval.add_argument("--num-batches", type=int, default=32)
    p_eval.add_argument("--script", type=Path, default=None, help="Optional local runner script to send as script_override")
    p_eval.add_argument("--out-dir", type=Path, default=Path("."))
    p_eval.add_argument("--sync", action="store_true", help="Wait synchronously on a single HTTP POST instead of spawn+poll")
    p_eval.add_argument("--poll-interval", type=float, default=10.0)
    p_eval.add_argument("--max-wait", type=float, default=1800.0)

    p_poll = sub.add_parser("poll", parents=[auth_sub], help="Poll a spawned Modal FunctionCall ID.")
    p_poll.add_argument("--call-id", required=True)
    p_poll.add_argument("--run-name", default="a01_proto")
    p_poll.add_argument("--out-dir", type=Path, default=Path("."))
    p_poll.add_argument("--wait", action="store_true")
    p_poll.add_argument("--poll-interval", type=float, default=10.0)
    p_poll.add_argument("--max-wait", type=float, default=1800.0)

    p_fetch = sub.add_parser("fetch-artifacts", parents=[auth_sub], help="Download existing eval artifacts from Modal volume.")
    p_fetch.add_argument("--run-name", default="a01_proto")
    p_fetch.add_argument("--out-dir", type=Path, default=Path("."))

    p_train = sub.add_parser("train", parents=[auth_sub], help="Spawn remote train_diamond job.")
    p_train.add_argument("--gpu", default="H100:2")
    p_train.add_argument("--run-name", default="a01_proto")
    p_train.add_argument("--dataset-name", default="diamond_trackmania")
    p_train.add_argument("--preset", default="proto")
    p_train.add_argument("--epochs", type=int, default=300)
    p_train.add_argument("--batch-size-denoiser", type=int, default=0)
    p_train.add_argument("--batch-size-upsampler", type=int, default=0)
    p_train.add_argument("--grad-acc-steps", type=int, default=0)
    p_train.add_argument("--num-workers", type=int, default=0)
    p_train.add_argument("--compile-wm", action="store_true")
    p_train.add_argument("--no-resume", action="store_true")
    p_train.add_argument("--extra-args", default="")

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    url, token = _resolve_auth(args)

    handlers = {
        "status": _cmd_status,
        "eval-curve": _cmd_eval_curve,
        "poll": _cmd_poll,
        "fetch-artifacts": _cmd_fetch_artifacts,
        "train": _cmd_train,
    }
    return handlers[args.command](args, url, token)


if __name__ == "__main__":
    raise SystemExit(main())
