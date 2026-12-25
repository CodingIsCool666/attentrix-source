"""Run the standalone ATTENTRIX product on localhost."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from collections.abc import Mapping, MutableMapping

from tavc.signalroom.product import (
    ATTENTRIX_PRODUCTION_COMPUTE_PROFILE,
    ATTENTRIX_PRODUCTION_POLICY_ID,
    COMPUTE_PROFILE_ENV,
    LEGACY_COMPUTE_PROFILE_ENV,
    LEGACY_POLICY_ENV,
    LEGACY_PRODUCT_MODE_ENV,
    POLICY_ENV,
    PRODUCT_MODE_ENV,
    PRODUCTION_MODE,
)
from tavc.utils.windows_power import configure_inference_power


def resolve_effective_policy(
    cli_policy: str | None,
    environ: Mapping[str, str] | None = None,
) -> str | None:
    environment = os.environ if environ is None else environ
    value = cli_policy or environment.get(
        POLICY_ENV,
        environment.get(LEGACY_POLICY_ENV),
    )
    return str(value).strip().lower() if value else None


def configure_mode_environment(
    mode: str,
    cli_policy: str | None,
    environ: MutableMapping[str, str] | None = None,
) -> None:
    """Apply explicit research settings or the frozen public product contract."""

    environment = os.environ if environ is None else environ
    environment[PRODUCT_MODE_ENV] = mode
    environment[LEGACY_PRODUCT_MODE_ENV] = mode
    if mode == PRODUCTION_MODE:
        environment[POLICY_ENV] = ATTENTRIX_PRODUCTION_POLICY_ID
        environment[COMPUTE_PROFILE_ENV] = ATTENTRIX_PRODUCTION_COMPUTE_PROFILE
        environment[LEGACY_POLICY_ENV] = ATTENTRIX_PRODUCTION_POLICY_ID
        environment[
            LEGACY_COMPUTE_PROFILE_ENV
        ] = ATTENTRIX_PRODUCTION_COMPUTE_PROFILE
    elif cli_policy:
        environment[POLICY_ENV] = cli_policy
        environment[LEGACY_POLICY_ENV] = cli_policy


def main() -> int:
    parser = argparse.ArgumentParser(description="Run ATTENTRIX locally.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", default=8010, type=int)
    parser.add_argument(
        "--mode",
        choices=("production", "research"),
        default=os.environ.get(
            PRODUCT_MODE_ENV,
            os.environ.get(LEGACY_PRODUCT_MODE_ENV, "production"),
        ),
        help=(
            "Run the public privacy-first product or the local research build. "
            "Production is the default."
        ),
    )
    parser.add_argument(
        "--policy",
        choices=(
            "live_v20",
            "gallery_person_relative_v1",
            "gallery_confusion_specialist_v1",
        ),
        help=(
            "Select an explicit presenter policy. The validated person-relative "
            "gallery policy is the default; the confusion specialist remains an "
            "evaluation candidate and live_v20 is the rollback."
        ),
    )
    parser.add_argument("--check-assets", action="store_true", help="Verify the exact inference runtime and exit.")
    parser.add_argument(
        "--no-download-assets",
        action="store_true",
        help="Do not download missing public detector models before startup.",
    )
    parser.add_argument("--force-assets", action="store_true", help="Replace invalid public detector files.")
    args = parser.parse_args()

    if args.mode == "production" and args.host not in {"127.0.0.1", "localhost", "::1"}:
        parser.error("Production mode is localhost-only.")
    if args.mode == "production" and args.policy is not None:
        parser.error("Policy overrides are available only with --mode research.")

    configure_mode_environment(args.mode, args.policy)
    power_policy = configure_inference_power()
    if not power_policy["applied"] and power_policy["status"] != "not_applicable":
        logging.warning(
            "ATTENTRIX could not disable Windows inference throttling: %s",
            power_policy["detail"],
        )
    from tavc.signalroom.runtime_assets import ensure_runtime_assets, runtime_asset_status

    try:
        runtime = ensure_runtime_assets(
            download_missing=not args.no_download_assets,
            force=args.force_assets,
        )
    except Exception as exc:
        print(str(exc), file=sys.stderr)
        print(json.dumps(runtime_asset_status(), indent=2, sort_keys=True), file=sys.stderr)
        return 2
    effective_policy = resolve_effective_policy(args.policy)
    if effective_policy == "gallery_confusion_specialist_v1":
        try:
            from tavc.signalroom.confusion_specialist import (
                DEFAULT_CONFUSION_SPECIALIST_PATH,
                load_confusion_specialist,
            )

            specialist = load_confusion_specialist()
            runtime = {
                **runtime,
                "policy_asset": {
                    "model_id": specialist.model_id,
                    "path": str(DEFAULT_CONFUSION_SPECIALIST_PATH),
                    "ready": True,
                    "threshold": specialist.threshold,
                },
            }
        except Exception as exc:
            print(
                f"ATTENTRIX confusion specialist validation failed: {exc}",
                file=sys.stderr,
            )
            return 2
    if args.check_assets:
        print(json.dumps(runtime, indent=2, sort_keys=True))
        return 0

    import uvicorn

    uvicorn.run("tavc.signalroom.server:app", host=args.host, port=args.port, reload=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
